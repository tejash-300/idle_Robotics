"""
Shared dataclasses -- pure data containers, no business logic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class ImageFeatures:
    keypoints: np.ndarray          # (N, 2) float32 -- pixel coordinates
    scores: np.ndarray             # (N,)   float32 -- detector confidence
    descriptors: np.ndarray        # (N, 256) float32 -- L2-normalised
    image_size: tuple[int, int]    # (H, W)

    @property
    def num_keypoints(self) -> int:
        return len(self.keypoints)


@dataclass
class MatchResult:
    mkpts0: np.ndarray             # (M, 2) inlier keypoints in image 0
    mkpts1: np.ndarray             # (M, 2) inlier keypoints in image 1
    mconf: np.ndarray              # (M,)   match confidence scores
    inlier_mask: np.ndarray        # (M,)   bool -- True = RANSAC inlier
    H: np.ndarray                  # (3, 3) homography matrix
    inlier_ratio: float
    num_raw: int                   # matches before RANSAC
    num_inliers: int               # matches after RANSAC
    valid: bool = True             # False when < 4 matches or RANSAC fails

    @classmethod
    def invalid(cls, num_raw: int = 0) -> "MatchResult":
        empty = np.zeros((0, 2), dtype=np.float32)
        return cls(
            mkpts0=empty, mkpts1=empty,
            mconf=np.zeros(0, dtype=np.float32),
            inlier_mask=np.zeros(0, dtype=bool),
            H=np.eye(3, dtype=np.float64),
            inlier_ratio=0.0, num_raw=num_raw,
            num_inliers=0, valid=False,
        )


@dataclass
class HomographyResult:
    H: np.ndarray                  # (3, 3)
    warped: np.ndarray             # warped summer image, (H, W, 3)
    corner_error: float            # mean 4-corner reprojection error in px
    inlier_ratio: float
    valid: bool                    # True when corner_error < threshold

    @classmethod
    def invalid(cls) -> "HomographyResult":
        return cls(
            H=np.eye(3, dtype=np.float64),
            warped=np.zeros((480, 640, 3), dtype=np.uint8),
            corner_error=float("inf"),
            inlier_ratio=0.0,
            valid=False,
        )


@dataclass
class ProfileRecord:
    stage: str
    times_ms: list[float] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return float(np.mean(self.times_ms)) if self.times_ms else 0.0

    @property
    def std(self) -> float:
        return float(np.std(self.times_ms)) if self.times_ms else 0.0

    @property
    def minimum(self) -> float:
        return float(np.min(self.times_ms)) if self.times_ms else 0.0

    @property
    def maximum(self) -> float:
        return float(np.max(self.times_ms)) if self.times_ms else 0.0


@dataclass
class PairResult:
    pair_id: int
    summer_path: Path
    winter_path: Path
    summer_img: np.ndarray
    winter_img: np.ndarray
    match_result: MatchResult
    homo_result: HomographyResult
