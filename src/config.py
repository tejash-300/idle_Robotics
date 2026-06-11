"""
Centralised configuration -- all tuneable constants and paths live here.
"""
from __future__ import annotations

import torch
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    # -- Feature extraction ---------------------------------------------------
    max_keypoints: int = 512          # 512 = best speed/accuracy balance
    keypoint_threshold: float = 0.005
    nms_radius: int = 4
    image_resize: tuple = (640, 480)  # (W, H) -- resize before extraction

    # -- Matching -------------------------------------------------------------
    depth_confidence: float = 0.95   # LightGlue early-exit (aggressive)
    width_confidence: float = 0.99   # LightGlue keypoint pruning (aggressive)

    # -- RANSAC / Homography --------------------------------------------------
    ransac_thresh: float = 4.0       # reprojection threshold in pixels
    ransac_conf: float = 0.999
    ransac_max_iter: int = 10_000
    min_inlier_ratio: float = 0.60   # Task 1 pass criterion

    # -- Alignment quality ----------------------------------------------------
    corner_error_thresh: float = 5.0  # Task 2 pass criterion (pixels)

    # -- ONNX -----------------------------------------------------------------
    onnx_opset: int = 11
    onnx_input_h: int = 480
    onnx_input_w: int = 640

    # -- Profiling ------------------------------------------------------------
    profile_warmup: int = 3
    profile_runs: int = 10
    latency_target_ms: float = 50.0

    # -- Pipeline -------------------------------------------------------------
    n_pairs: int = 5

    # -- Paths ----------------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: ROOT / "data")
    summer_dir: Path = field(default_factory=lambda: ROOT / "data" / "summer")
    winter_dir: Path = field(default_factory=lambda: ROOT / "data" / "winter")
    output_dir: Path = field(default_factory=lambda: ROOT / "output")
    matches_dir: Path = field(default_factory=lambda: ROOT / "output" / "matches")
    warped_dir: Path = field(default_factory=lambda: ROOT / "output" / "warped")
    latency_dir: Path = field(default_factory=lambda: ROOT / "output" / "latency")
    onnx_dir: Path = field(default_factory=lambda: ROOT / "output" / "onnx")

    # -- ONNX model paths -----------------------------------------------------
    onnx_model: Path = field(
        default_factory=lambda: ROOT / "output" / "onnx" / "superpoint_dynamic.onnx"
    )

    # -- Device ---------------------------------------------------------------
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )

    def __post_init__(self) -> None:
        for attr in ("matches_dir", "warped_dir", "latency_dir", "onnx_dir"):
            getattr(self, attr).mkdir(parents=True, exist_ok=True)


DEFAULT_CONFIG = Config()
