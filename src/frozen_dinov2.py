"""Frozen, checksum-locked DINOv2 spatial features on the true video viewport.

Input is original uint8 RGB viewport imagery, not a gaze-conditioned crop or a
previously letterboxed tensor. Output grid cells live in unpadded viewport
coordinates. Resampling does not create a high-resolution feature measurement;
it only expresses the patch descriptors on the common 32 x 32 gaze grid.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
from torch.nn import functional as F


IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
PATCH_SIZE = 14
# Pinned checkpoints this loader admits: model id -> (hidden size, layers).
ARCHITECTURES = {"facebook/dinov2-small": (384, 12), "facebook/dinov2-large": (1024, 24)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preprocessing_spec(short_side: int = 224, grid_size: int = 32) -> dict:
    if not isinstance(short_side, int) or short_side < PATCH_SIZE:
        raise ValueError("short_side must be an integer >= patch size 14")
    if not isinstance(grid_size, int) or grid_size < 1:
        raise ValueError("grid_size must be a positive integer")
    return dict(version=1, input="uint8_unpadded_RGB_viewport", short_side=short_side,
                aspect_ratio="preserve_round_nearest_integer", resize="PIL_bicubic",
                center_crop=False, padding="symmetric_to_patch_multiple_normalized_zero",
                patch_size=PATCH_SIZE, mean=list(IMAGE_MEAN), std=list(IMAGE_STD),
                grid_size=grid_size, feature_layer="final_layernorm_patch_tokens_excluding_CLS",
                resampling="grid_sample_bilinear_align_corners_false_border",
                coordinate_space="unpadded_viewport_normalized", output_dtype="float32")


def preprocessing_hash(short_side: int = 224, grid_size: int = 32) -> str:
    payload = json.dumps(preprocessing_spec(short_side, grid_size), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def prepare_viewports(frames: Sequence[np.ndarray], short_side: int = 224) -> tuple[Tensor, dict]:
    """Return normalized [B,3,paddedH,paddedW] and a single shared transform."""
    preprocessing_spec(short_side)
    if len(frames) == 0:
        raise ValueError("At least one viewport frame is required")
    shape = frames[0].shape
    if len(shape) != 3 or shape[-1] != 3 or min(shape[:2]) < 1:
        raise ValueError("Expected H x W x 3 RGB viewport arrays")
    source_h, source_w = shape[:2]
    ratio = short_side / min(source_h, source_w)
    content_h, content_w = max(1, round(source_h * ratio)), max(1, round(source_w * ratio))
    canvas_h = math.ceil(content_h / PATCH_SIZE) * PATCH_SIZE
    canvas_w = math.ceil(content_w / PATCH_SIZE) * PATCH_SIZE
    top, left = (canvas_h - content_h) // 2, (canvas_w - content_w) // 2
    mean, std = torch.tensor(IMAGE_MEAN)[:, None, None], torch.tensor(IMAGE_STD)[:, None, None]
    images = []
    for frame in frames:
        if frame.shape != shape or frame.dtype != np.uint8:
            raise ValueError("Each batch must contain equally shaped uint8 RGB viewport frames")
        resized = np.array(Image.fromarray(frame).resize((content_w, content_h), Image.Resampling.BICUBIC))
        normalized = (torch.from_numpy(resized).permute(2, 0, 1).float() / 255. - mean) / std
        canvas = torch.zeros(3, canvas_h, canvas_w, dtype=torch.float32)
        canvas[:, top:top + content_h, left:left + content_w] = normalized
        images.append(canvas)
    transform = dict(source_size_hw=[source_h, source_w], content_size_hw=[content_h, content_w],
                     canvas_size_hw=[canvas_h, canvas_w], pad_top_left=[top, left],
                     patch_grid_hw=[canvas_h // PATCH_SIZE, canvas_w // PATCH_SIZE],
                     patch_size=PATCH_SIZE, coordinate_space="unpadded_viewport_normalized")
    return torch.stack(images), transform


def viewport_sampling_grid(transform: dict, grid_size: int = 32, *, device=None,
                           dtype=torch.float32) -> Tensor:
    """Cell centers in padded-canvas coordinates for align_corners=False."""
    if grid_size < 1:
        raise ValueError("grid_size must be positive")
    content_h, content_w = transform["content_size_hw"]
    canvas_h, canvas_w = transform["canvas_size_hw"]
    top, left = transform["pad_top_left"]
    if not (0 <= top < top + content_h <= canvas_h and 0 <= left < left + content_w <= canvas_w):
        raise ValueError("Viewport falls outside patch canvas")
    centers = (torch.arange(grid_size, device=device, dtype=dtype) + .5) / grid_size
    y = 2 * (top + centers * content_h) / canvas_h - 1
    x = 2 * (left + centers * content_w) / canvas_w - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


def resample_patch_features(patches: Tensor, transform: dict, grid_size: int = 32) -> Tensor:
    """Resample patch centers onto an entirely unpadded viewport grid."""
    if patches.ndim != 4 or list(patches.shape[-2:]) != transform["patch_grid_hw"]:
        raise ValueError("Patch feature grid disagrees with preprocessing transform")
    dtype = torch.float64 if patches.dtype == torch.float64 else torch.float32
    grid = viewport_sampling_grid(transform, grid_size, device=patches.device, dtype=dtype)
    return F.grid_sample(patches.to(dtype), grid[None].expand(len(patches), -1, -1, -1),
                         mode="bilinear", padding_mode="border", align_corners=False)


class FrozenDinoV2(nn.Module):
    """Pinned local DINOv2 ViT-S/14 or ViT-L/14 backend. Calling train() never unfreezes it."""
    def __init__(self, backbone: nn.Module, provenance: dict):
        super().__init__()
        self.backbone = backbone.eval().requires_grad_(False)
        self.provenance = dict(provenance)
        self.eval()

    @classmethod
    def from_pretrained(cls, source_manifest_path: Path, model_dir: Path,
                        device: str | torch.device = "cpu") -> "FrozenDinoV2":
        """Strict local safetensors loading: no network, pickle, or remote code."""
        import transformers
        from transformers import Dinov2Config, Dinov2Model
        from safetensors.torch import load_file

        source_manifest_path, model_dir = Path(source_manifest_path), Path(model_dir)
        source = json.loads(source_manifest_path.read_text())
        if source.get("version") != 1 or source.get("model_id") not in ARCHITECTURES:
            raise ValueError("Unsupported DINOv2 source manifest")
        revision = source["revision"]
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("DINOv2 revision must be an exact commit, not a moving branch")
        if transformers.__version__ != source["backend"]["version"]:
            raise ValueError("Transformers version changed; audit/update source manifest before re-caching")
        backend_path = Path(inspect.getfile(Dinov2Model))
        if _sha256(backend_path) != source["backend"]["modeling_dinov2_sha256"]:
            raise ValueError("DINOv2 runtime source checksum differs from pinned backend")
        for filename, digest in source["files_sha256"].items():
            if Path(filename).name != filename or _sha256(model_dir / filename) != digest:
                raise ValueError(f"DINOv2 dependency checksum mismatch: {filename}")
        if source["files_sha256"]["model.safetensors"] != source["published_checkpoint_sha256"]:
            raise ValueError("Pinned checkpoint digest differs from published LFS digest")
        if (model_dir / "model.safetensors").stat().st_size != source["published_checkpoint_size_bytes"]:
            raise ValueError("Checkpoint size differs from pinned release")
        config = Dinov2Config.from_json_file(str(model_dir / "config.json"))
        hidden, layers = ARCHITECTURES[source["model_id"]]
        if config.hidden_size != hidden or config.patch_size != PATCH_SIZE or config.num_hidden_layers != layers:
            raise ValueError(f"Expected the {source['model_id']} architecture")
        backbone = Dinov2Model(config)
        # Missing or unexpected parameters are fatal, not random initialization.
        backbone.load_state_dict(load_file(str(model_dir / "model.safetensors"), device="cpu"), strict=True)
        provenance = dict(model_id=source["model_id"], revision=revision,
                          checkpoint_sha256=source["published_checkpoint_sha256"],
                          source_manifest_sha256=_sha256(source_manifest_path),
                          backend_version=transformers.__version__,
                          backend_source_sha256=_sha256(backend_path), torch_version=torch.__version__,
                          license=source["license"], strict_checkpoint_load=True)
        return cls(backbone.to(device=device, dtype=torch.float32), provenance)

    def train(self, mode: bool = True):
        super().train(False)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def encode(self, viewport_frames: Sequence[np.ndarray], short_side: int = 224,
               grid_size: int = 32) -> dict:
        """Extract [B,hidden,grid,grid] features without gaze or temporal filtering."""
        spec = preprocessing_spec(short_side, grid_size)
        pixels, transform = prepare_viewports(viewport_frames, short_side)
        parameter = next(self.backbone.parameters())
        tokens = self.backbone(pixel_values=pixels.to(parameter.device), return_dict=True).last_hidden_state
        patch_h, patch_w = transform["patch_grid_hw"]
        hidden = self.backbone.config.hidden_size
        if tuple(tokens.shape) != (len(viewport_frames), 1 + patch_h * patch_w, hidden):
            raise ValueError("Unexpected DINOv2 patch-token shape; refuse register/CLS mismatch")
        patches = tokens[:, 1:].transpose(1, 2).reshape(len(viewport_frames), hidden, patch_h, patch_w)
        features = resample_patch_features(patches.float(), transform, grid_size)
        if not bool(torch.isfinite(features).all()):
            raise ValueError("DINOv2 returned nonfinite features")
        return dict(features=features.detach(),
                    spatial_support=torch.ones((grid_size, grid_size), dtype=torch.bool, device=features.device),
                    transform=transform, preprocessing=spec,
                    preprocessing_sha256=preprocessing_hash(short_side, grid_size),
                    provenance=dict(self.provenance))
