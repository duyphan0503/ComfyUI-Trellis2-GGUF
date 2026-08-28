"""Trellis2-GGUF: Image-to-3D pipeline using GGUF-quantized models."""

import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from . import gguf_loader
from . import ops
from . import memory_manager
from . import sampler
from . import transformer
from . import slat
from . import mesh_utils
from . import vision_encoder
from .preflight import validate_bundle

__all__ = ["validate_bundle"]
