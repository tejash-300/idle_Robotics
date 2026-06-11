"""
Feature matching -- LightGlue graph-neural-network matcher.

LightGlue is a learned matcher that handles extreme appearance changes
(seasonal, lighting, weather) far better than ratio-test NN matchers.

Public interface:
    matcher.match(feat0, feat1) -> (mkpts0, mkpts1, mconf)
"""
from __future__ import annotations

import numpy as np
import torch

from .config import Config, DEFAULT_CONFIG
from .types import ImageFeatures


class LightGlueMatcher:
    """
    Wraps the LightGlue matcher for SuperPoint descriptors.
    Handles the dict-format conversion internally so callers only
    see plain numpy arrays.
    """

    def __init__(self, config: Config = DEFAULT_CONFIG) -> None:
        from lightglue import LightGlue
        self.cfg = config
        self.device = torch.device(config.device)
        self.model = (
            LightGlue(
                features="superpoint",
                depth_confidence=config.depth_confidence,
                width_confidence=config.width_confidence,
            )
            .eval()
            .to(self.device)
        )

    # -- Internal helpers ------------------------------------------------------

    def _to_lg_dict(self, feat: ImageFeatures) -> dict[str, torch.Tensor]:
        """Convert ImageFeatures to the dict format LightGlue expects."""
        H, W = feat.image_size
        return {
            "keypoints": torch.from_numpy(feat.keypoints)
                              .float()
                              .unsqueeze(0)
                              .to(self.device),          # [1, N, 2]
            "keypoint_scores": torch.from_numpy(feat.scores)
                                    .float()
                                    .unsqueeze(0)
                                    .to(self.device),    # [1, N]
            "descriptors": torch.from_numpy(feat.descriptors)
                                .float()
                                .unsqueeze(0)
                                .to(self.device),        # [1, N, 256]
            "image_size": torch.tensor([[H, W]], device=self.device),  # [1, 2]
        }

    # -- Public interface ------------------------------------------------------

    def match(
        self,
        feat0: ImageFeatures,
        feat1: ImageFeatures,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Match two sets of features.

        Returns:
            mkpts0 -- (M, 2) float32, matched keypoints in image 0
            mkpts1 -- (M, 2) float32, matched keypoints in image 1
            mconf  -- (M,)   float32, match confidence in [0, 1]
        """
        d0 = self._to_lg_dict(feat0)
        d1 = self._to_lg_dict(feat1)

        with torch.no_grad():
            result = self.model({"image0": d0, "image1": d1})

        # LightGlue (v0.1+) returns matches/scores as lists (one tensor per batch item)
        raw_matches = result["matches"]
        raw_scores  = result["scores"]
        matches = (raw_matches[0] if isinstance(raw_matches, list) else raw_matches.squeeze(0)).cpu()
        scores  = (raw_scores[0]  if isinstance(raw_scores,  list) else raw_scores.squeeze(0)).cpu()

        if matches.shape[0] == 0:
            empty = np.zeros((0, 2), dtype=np.float32)
            return empty, empty, np.zeros(0, dtype=np.float32)

        kp0 = feat0.keypoints[matches[:, 0].numpy()]      # (M, 2)
        kp1 = feat1.keypoints[matches[:, 1].numpy()]      # (M, 2)
        conf = scores.numpy().astype(np.float32)           # (M,)

        return kp0, kp1, conf
