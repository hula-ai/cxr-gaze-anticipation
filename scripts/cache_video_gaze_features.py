"""Frozen DINOv2-S backbone used by the logistic and backbone-progression baselines."""
from pathlib import Path

from release_paths import MODEL_ROOT

ROOT = Path(__file__).resolve().parents[1]
BACKBONES = {"small": (ROOT / "configs/dinov2_small_source_v1.json", MODEL_ROOT / "dinov2-small-ed25f3a")}
