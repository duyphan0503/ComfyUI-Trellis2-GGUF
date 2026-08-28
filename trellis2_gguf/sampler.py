"""Flow matching sampler for Trellis2 rectified flow DiT models.

Implements FlowEulerGuidanceIntervalSampler — an Euler ODE solver with
classifier-free guidance that is only applied within a configurable
timestep interval.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional, Tuple

import torch

logger = logging.getLogger("Trellis2.Sampler")


class FlowEulerGuidanceIntervalSampler:
    """Euler ODE solver for rectified flow models with interval-based CFG.

    The timestep goes from ``1.0`` (pure noise) to ``0.0`` (clean data).
    Classifier-free guidance is only applied when ``t`` falls within
    ``guidance_interval``.

    From Trellis2 pipeline.json::

        sigma_min: 1e-5
        steps: 12
        guidance_strength: 7.5
        guidance_rescale: 0.7
        guidance_interval: [0.6, 1.0]
        rescale_t: 5.0
    """

    def __init__(self, sigma_min: float = 1e-5):
        self.sigma_min = sigma_min

    @torch.no_grad()
    def sample(
        self,
        model_fn: Callable,
        noise: torch.Tensor,
        condition: Any,
        uncondition: Any = None,
        steps: int = 12,
        guidance_strength: float = 7.5,
        guidance_rescale: float = 0.7,
        guidance_interval: Tuple[float, float] = (0.6, 1.0),
        rescale_t: float = 5.0,
        seed: Optional[int] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        allow_numerical_recovery: bool = False,
    ) -> torch.Tensor:
        """Run the sampling loop.

        Args:
            model_fn: ``(x_t, t_rescaled, condition) -> velocity``
                where ``t_rescaled`` is a 1-D tensor of shape ``(B,)``
            noise: Starting noise tensor ``x_1`` with shape matching the
                model's expected input.
            condition: Conditioning input (image features, etc.)
            uncondition: Unconditional input for CFG. If ``None``, guidance
                is disabled regardless of other settings.
            steps: Number of Euler steps.
            guidance_strength: CFG scale factor.
            guidance_rescale: Rescale guided velocity to match conditional
                velocity's standard deviation (0 = no rescale, 1 = full).
            guidance_interval: ``(t_min, t_max)`` — guidance is only
                applied when the current ``t`` is in this range.
            rescale_t: Warp factor ``r*t / (1 + (r-1)*t)`` for the flow schedule.
            seed: Optional random seed for reproducibility.
            progress_callback: ``(step, total)`` called after each step.

        Returns:
            Denoised sample ``x_0``.
        """
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        device = noise.device
        dtype = noise.dtype
        B = noise.shape[0]

        # Exact TRELLIS.2 schedule: warp a linear 1→0 schedule with rescale_t.
        # sigma_min belongs to the velocity/x0 conversion, not the endpoint.
        t_schedule = torch.linspace(1.0, 0.0, steps + 1, device=device)
        t_schedule = rescale_t * t_schedule / (1.0 + (rescale_t - 1.0) * t_schedule)

        x_t = noise.clone()
        use_guidance = uncondition is not None and guidance_strength > 1.0
        self.last_numerical_recovery = False

        def stabilize_velocity(value: torch.Tensor, label: str, step: int) -> torch.Tensor:
            invalid = ~torch.isfinite(value)
            if invalid.any():
                invalid_count = int(invalid.sum().item())
                if not allow_numerical_recovery:
                    raise FloatingPointError(
                        f"Step {step}/{steps}: {label} contains {invalid_count} NaN/Inf values. "
                        "Production inference stopped because numerical fidelity was lost."
                    )
                self.last_numerical_recovery = True
                logger.warning(
                    "Step %d/%d: %s has %d NaN/Inf values; stabilizing model output",
                    step, steps, label, invalid_count,
                )
                value = torch.nan_to_num(value, nan=0.0, posinf=100.0, neginf=-100.0)
            return value

        for i in range(steps):
            t_cur = t_schedule[i]
            t_next = t_schedule[i + 1]
            # The denoiser was trained with timestep indices in [0, 1000].
            t_model = (1000.0 * t_cur).expand(B).to(device=device, dtype=torch.float32)

            # Check if we should apply guidance at this timestep
            in_guidance_interval = (
                use_guidance
                and guidance_interval[0] <= t_cur.item() <= guidance_interval[1]
            )

            if in_guidance_interval:
                # Conditional velocity
                v_cond = model_fn(x_t, t_model, condition)
                # Unconditional velocity
                v_uncond = model_fn(x_t, t_model, uncondition)
                v_cond = stabilize_velocity(v_cond, "conditional velocity", i + 1)
                v_uncond = stabilize_velocity(v_uncond, "unconditional velocity", i + 1)
                # CFG combination used by the reference implementation.
                v = guidance_strength * v_cond + (1.0 - guidance_strength) * v_uncond

                # Reference CFG rescale operates on predicted x0 per sample,
                # not on one global velocity standard deviation.
                if guidance_rescale > 0:
                    sigma_t = self.sigma_min + (1.0 - self.sigma_min) * t_cur
                    x0_cond = (1.0 - self.sigma_min) * x_t - sigma_t * v_cond
                    x0_cfg = (1.0 - self.sigma_min) * x_t - sigma_t * v
                    reduce_dims = tuple(range(1, x_t.ndim))
                    std_cond = x0_cond.std(dim=reduce_dims, keepdim=True)
                    std_cfg = x0_cfg.std(dim=reduce_dims, keepdim=True)
                    x0_rescaled = x0_cfg * (std_cond / std_cfg)
                    x0 = guidance_rescale * x0_rescaled + (1.0 - guidance_rescale) * x0_cfg
                    v = ((1.0 - self.sigma_min) * x_t - x0) / sigma_t
            else:
                # No guidance — just conditional
                v = model_fn(x_t, t_model, condition)
                v = stabilize_velocity(v, "velocity", i + 1)

            # Reference Euler update.
            x_t = x_t - (t_cur - t_next) * v

            # NaN/Inf guard: bf16 overflow in DiT can produce inf/nan velocity
            if not torch.isfinite(x_t).all():
                nan_count = (~torch.isfinite(x_t)).sum().item()
                if not allow_numerical_recovery:
                    raise FloatingPointError(
                        f"Step {i + 1}/{steps}: sample contains {nan_count} NaN/Inf values. "
                        "Production inference stopped because numerical fidelity was lost."
                    )
                self.last_numerical_recovery = True
                logger.warning("Step %d/%d: recovering %d NaN/Inf sample values in debug mode",
                               i + 1, steps, nan_count)
                x_t = torch.nan_to_num(x_t, nan=0.0, posinf=3.0, neginf=-3.0)

            if progress_callback is not None:
                progress_callback(i + 1, steps)

            logger.debug(
                "Step %d/%d  t=%.4f  |v|=%.4f  |x|=%.4f",
                i + 1, steps, t_cur.item(),
                v.abs().mean().item(), x_t.abs().mean().item(),
            )

        return x_t


def create_sampler_from_config(config: Dict[str, Any]) -> FlowEulerGuidanceIntervalSampler:
    """Create a sampler instance from pipeline.json config section.

    Example config::

        {
            "name": "FlowEulerGuidanceIntervalSampler",
            "args": {"sigma_min": 1e-5},
            "params": {
                "steps": 12,
                "guidance_strength": 7.5,
                ...
            }
        }
    """
    args = config.get("args", {})
    return FlowEulerGuidanceIntervalSampler(**args)


def get_default_sampler_params(stage: str) -> Dict[str, Any]:
    """Return default sampling parameters for each pipeline stage."""
    defaults = {
        "sparse_structure": {
            "steps": 12,
            "guidance_strength": 7.5,
            "guidance_rescale": 0.7,
            "guidance_interval": (0.6, 1.0),
            "rescale_t": 5.0,
        },
        "shape": {
            "steps": 12,
            "guidance_strength": 7.5,
            "guidance_rescale": 0.5,
            "guidance_interval": (0.6, 1.0),
            "rescale_t": 3.0,
        },
        "texture": {
            "steps": 12,
            "guidance_strength": 1.0,
            "guidance_rescale": 0.0,
            "guidance_interval": (0.6, 0.9),
            "rescale_t": 3.0,
        },
    }
    if stage not in defaults:
        logger.warning("Unknown stage %r — using 'shape' defaults", stage)
        return defaults["shape"]
    return defaults[stage]
