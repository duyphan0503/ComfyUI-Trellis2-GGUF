import os
import sys
import importlib.util
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

_CURRENT_DIR = Path(__file__).resolve().parent

# Ensure current custom node directory is at the front of sys.path for internal imports
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

try:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except (ImportError, ValueError):
    nodes_path = _CURRENT_DIR / "nodes.py"
    spec = importlib.util.spec_from_file_location("trellis2_custom_nodes", str(nodes_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["trellis2_custom_nodes"] = mod
    spec.loader.exec_module(mod)
    NODE_CLASS_MAPPINGS = mod.NODE_CLASS_MAPPINGS
    NODE_DISPLAY_NAME_MAPPINGS = mod.NODE_DISPLAY_NAME_MAPPINGS

# Web extension directory for custom frontend widgets / 3D viewer if needed
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
