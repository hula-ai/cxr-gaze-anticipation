"""Machine-specific roots, set by environment variables."""
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))      # reflacx_gaze/1.0.0, reflacx-png, egd-cxr/...
MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", "models"))  # microsoft__rad-dino, UCSD-VA-health__RadBERT-RoBERTa-4m, ...
TOOLS_ROOT = Path(os.environ.get("TOOLS_ROOT", "tools"))   # RadGazeIntent (official code), pydicom
