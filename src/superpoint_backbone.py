"""
Exportable SuperPoint backbone for ONNX.

Exports only the CNN encoder + detector/descriptor heads (pre-NMS).
NMS and keypoint decoding run in Python after ONNX Runtime inference,
avoiding bitwise_xor / nonzero ops that block torch.jit.trace.

Architecture follows the original MagicLeap SuperPoint paper.
Weights are loaded from the LightGlue pretrained checkpoint.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


class SuperPointBackbone(nn.Module):
    """
    Pure-CNN SuperPoint backbone -- fully traceable and ONNX-exportable.

    Input : [B, 1, H, W]  float32, range [0, 1]
    Output: semi [B, 65, H/8, W/8]  -- detector logits (65 = 8x8 cells + dustbin)
            desc [B, 256, H/8, W/8] -- dense L2-normalised descriptors
    """

    def __init__(self) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = 64, 64, 128, 128, 256

        # Shared encoder
        self.conv1a = nn.Conv2d(1,  c1, 3, 1, 1)
        self.conv1b = nn.Conv2d(c1, c1, 3, 1, 1)
        self.conv2a = nn.Conv2d(c1, c2, 3, 1, 1)
        self.conv2b = nn.Conv2d(c2, c2, 3, 1, 1)
        self.conv3a = nn.Conv2d(c2, c3, 3, 1, 1)
        self.conv3b = nn.Conv2d(c3, c3, 3, 1, 1)
        self.conv4a = nn.Conv2d(c3, c4, 3, 1, 1)
        self.conv4b = nn.Conv2d(c4, c4, 3, 1, 1)

        # Detector head
        self.convPa = nn.Conv2d(c4, c5, 3, 1, 1)
        self.convPb = nn.Conv2d(c5, 65,  1, 1, 0)

        # Descriptor head
        self.convDa = nn.Conv2d(c4, c5,  3, 1, 1)
        self.convDb = nn.Conv2d(c5, 256, 1, 1, 0)

        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Encoder
        x = F.relu(self.conv1a(x))
        x = F.relu(self.conv1b(x))
        x = self.pool(x)
        x = F.relu(self.conv2a(x))
        x = F.relu(self.conv2b(x))
        x = self.pool(x)
        x = F.relu(self.conv3a(x))
        x = F.relu(self.conv3b(x))
        x = self.pool(x)
        x = F.relu(self.conv4a(x))
        x = F.relu(self.conv4b(x))

        # Detector head
        semi = F.relu(self.convPa(x))
        semi = self.convPb(semi)          # [B, 65, Hc, Wc]

        # Descriptor head
        desc = F.relu(self.convDa(x))
        desc = self.convDb(desc)          # [B, 256, Hc, Wc]
        desc = F.normalize(desc, dim=1)

        return semi, desc


# -- Weight loading -----------------------------------------------------------

_SP_WEIGHT_MAP = {
    # backbone
    "encoder.0.weight":  "conv1a.weight", "encoder.0.bias":  "conv1a.bias",
    "encoder.2.weight":  "conv1b.weight", "encoder.2.bias":  "conv1b.bias",
    "encoder.5.weight":  "conv2a.weight", "encoder.5.bias":  "conv2a.bias",
    "encoder.7.weight":  "conv2b.weight", "encoder.7.bias":  "conv2b.bias",
    "encoder.10.weight": "conv3a.weight", "encoder.10.bias": "conv3a.bias",
    "encoder.12.weight": "conv3b.weight", "encoder.12.bias": "conv3b.bias",
    "encoder.15.weight": "conv4a.weight", "encoder.15.bias": "conv4a.bias",
    "encoder.17.weight": "conv4b.weight", "encoder.17.bias": "conv4b.bias",
    # detector head
    "detector.0.weight": "convPa.weight", "detector.0.bias": "convPa.bias",
    "detector.2.weight": "convPb.weight", "detector.2.bias": "convPb.bias",
    # descriptor head
    "descriptor.0.weight": "convDa.weight", "descriptor.0.bias": "convDa.bias",
    "descriptor.2.weight": "convDb.weight", "descriptor.2.bias": "convDb.bias",
}


def load_from_lightglue_checkpoint(backbone: SuperPointBackbone) -> SuperPointBackbone:
    """
    Load weights directly from the LightGlue SuperPoint checkpoint.
    The checkpoint keys match the backbone's layer names exactly.
    """
    cache = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "superpoint_v1.pth"
    if not cache.exists():
        print("  [INFO] Downloading SuperPoint checkpoint ...")
        import torch as _torch
        _torch.hub.download_url_to_file(
            "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth",
            str(cache),
        )

    ckpt = torch.load(str(cache), map_location="cpu", weights_only=True)
    result = backbone.load_state_dict(ckpt, strict=True)
    print(f"  Loaded pretrained SuperPoint weights from checkpoint.")
    return backbone


# -- NMS keypoint decoding (runs in Python after ONNX inference) --------------

def decode_keypoints(
    semi: np.ndarray,        # [1, 65, Hc, Wc]
    desc_map: np.ndarray,    # [1, 256, Hc, Wc]
    max_keypoints: int = 2048,
    keypoint_threshold: float = 0.005,
    nms_radius: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Decode the backbone outputs into keypoints, scores, descriptors.

    Returns:
        keypoints   (N, 2)   float32  -- pixel coordinates (x, y)
        scores      (N,)     float32
        descriptors (N, 256) float32  -- L2-normalised
    """
    B, _, Hc, Wc = semi.shape
    H, W = Hc * 8, Wc * 8

    # Softmax over 65-channel detector map, remove dustbin
    e = np.exp(semi[0] - semi[0].max(axis=0, keepdims=True))
    scores_map = e[:-1] / e.sum(axis=0, keepdims=True)  # (64, Hc, Wc)

    # Reshape to pixel grid (8x8 sub-pixel layout)
    scores_map = scores_map.reshape(8, 8, Hc, Wc)
    scores_map = scores_map.transpose(2, 0, 3, 1).reshape(H, W)  # (H, W)

    # Threshold
    mask = scores_map >= keypoint_threshold

    # Simple NMS: for each candidate, check it's the local max in nms_radius
    ys, xs = np.where(mask)
    if len(xs) == 0:
        empty = np.zeros((0, 2), dtype=np.float32)
        return empty, np.zeros(0, np.float32), np.zeros((0, 256), np.float32)

    kpt_scores = scores_map[ys, xs]

    # Sort by score descending
    order = np.argsort(-kpt_scores)
    xs, ys, kpt_scores = xs[order], ys[order], kpt_scores[order]

    # Greedy NMS
    keep = np.ones(len(xs), dtype=bool)
    for i in range(len(xs)):
        if not keep[i]:
            continue
        dist = (xs[i+1:] - xs[i]) ** 2 + (ys[i+1:] - ys[i]) ** 2
        keep[i+1:][dist < nms_radius ** 2] = False

    xs = xs[keep][:max_keypoints]
    ys = ys[keep][:max_keypoints]
    kpt_scores = kpt_scores[keep][:max_keypoints]

    keypoints = np.stack([xs, ys], axis=1).astype(np.float32)

    # Sample descriptors at keypoint locations using bilinear interpolation
    desc_map_np = desc_map[0]  # (256, Hc, Wc)
    # Normalise coordinates to [-1, 1] for grid_sample equivalent
    grid_x = (keypoints[:, 0] / (W - 1)) * 2 - 1
    grid_y = (keypoints[:, 1] / (H - 1)) * 2 - 1

    # Bilinear sampling from descriptor map
    fx = (keypoints[:, 0] / 8.0)
    fy = (keypoints[:, 1] / 8.0)
    fx0 = np.clip(np.floor(fx).astype(int), 0, Wc - 1)
    fx1 = np.clip(fx0 + 1, 0, Wc - 1)
    fy0 = np.clip(np.floor(fy).astype(int), 0, Hc - 1)
    fy1 = np.clip(fy0 + 1, 0, Hc - 1)
    wx = (fx - fx0).reshape(-1, 1)
    wy = (fy - fy0).reshape(-1, 1)

    d = (
        desc_map_np[:, fy0, fx0].T * (1 - wx) * (1 - wy)
        + desc_map_np[:, fy0, fx1].T * wx * (1 - wy)
        + desc_map_np[:, fy1, fx0].T * (1 - wx) * wy
        + desc_map_np[:, fy1, fx1].T * wx * wy
    )
    # L2 normalise
    norms = np.linalg.norm(d, axis=1, keepdims=True) + 1e-8
    d = (d / norms).astype(np.float32)

    return keypoints, kpt_scores.astype(np.float32), d
