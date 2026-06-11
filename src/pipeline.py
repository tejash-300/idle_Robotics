"""
TemporalMatchingPipeline -- orchestrates the full cross-season matching flow.

Stage order per image pair:
  1. load_pair()           data loading
  2. extract x2            SuperPoint feature extraction  (ONNX if available)
  3. match()               LightGlue matching
  4. filter_with_ransac()  RANSAC outlier rejection
  5. warp_image()          Homography + warp

Backend selection (automatic):
  - If output/onnx/superpoint_dynamic.onnx exists  -> OnnxSuperPointExtractor
  - Otherwise                                       -> SuperPointExtractor (PyTorch)
"""
from __future__ import annotations

import warnings
from pathlib import Path

import cv2
import numpy as np

from .config import Config, DEFAULT_CONFIG
from .homography import filter_with_ransac, warp_image
from .matcher import LightGlueMatcher
from .profiler import StageProfiler
from .types import HomographyResult, MatchResult, PairResult


def _build_extractor(config: Config):
    """Auto-select ONNX extractor when the model file exists, else PyTorch."""
    if config.onnx_model.exists():
        from .extractor import OnnxSuperPointExtractor
        return OnnxSuperPointExtractor(str(config.onnx_model), config)
    from .extractor import SuperPointExtractor
    return SuperPointExtractor(config)


class TemporalMatchingPipeline:
    """
    End-to-end cross-season image matching pipeline.

    Args:
        config    -- runtime configuration
        extractor -- optional extractor override; auto-selected if None
    """

    def __init__(self, config: Config = DEFAULT_CONFIG, extractor=None) -> None:
        self.cfg = config
        self.extractor = extractor or _build_extractor(config)
        self.matcher = LightGlueMatcher(config)

        backend = type(self.extractor).__name__
        print(f"  Extractor : {backend}")
        print(f"  Matcher   : LightGlue (depth={config.depth_confidence}, "
              f"width={config.width_confidence})")
        print(f"  Device    : {config.device.upper()}")
        print(f"  Keypoints : {config.max_keypoints}")
        print(f"  Img size  : {config.image_resize[0]}x{config.image_resize[1]}")

    # -- Data loading ---------------------------------------------------------

    def load_pair(self, summer_path: Path, winter_path: Path):
        for p in (summer_path, winter_path):
            if not p.exists():
                raise FileNotFoundError(f"Image not found: {p}")
        s = cv2.imread(str(summer_path))
        w = cv2.imread(str(winter_path))
        if s is None:
            raise ValueError(f"Cannot decode: {summer_path}")
        if w is None:
            raise ValueError(f"Cannot decode: {winter_path}")
        return s, w

    # -- Core pipeline --------------------------------------------------------

    def _extract_and_match(self, s_img, w_img):
        feat0 = self.extractor.extract(s_img)
        feat1 = self.extractor.extract(w_img)
        mkpts0, mkpts1, mconf = self.matcher.match(feat0, feat1)
        return feat0, feat1, mkpts0, mkpts1, mconf

    def run_pair(self, summer_path: Path, winter_path: Path,
                 pair_id: int = 0) -> PairResult:
        s_img, w_img = self.load_pair(summer_path, winter_path)
        try:
            _, _, mkpts0, mkpts1, mconf = self._extract_and_match(s_img, w_img)
            match_result = filter_with_ransac(mkpts0, mkpts1, mconf, self.cfg)
            homo_result = warp_image(s_img, w_img, match_result, self.cfg)
        except Exception as exc:
            warnings.warn(f"Pair {pair_id} failed: {exc}", RuntimeWarning, stacklevel=2)
            match_result = MatchResult.invalid()
            homo_result = HomographyResult.invalid()

        return PairResult(
            pair_id=pair_id,
            summer_path=summer_path,
            winter_path=winter_path,
            summer_img=s_img,
            winter_img=w_img,
            match_result=match_result,
            homo_result=homo_result,
        )

    def run_pair_profiled(self, summer_path: Path, winter_path: Path,
                          profiler: StageProfiler, pair_id: int = 0,
                          is_warmup: bool = False) -> PairResult:
        with profiler.time("data_loading"):
            s_img, w_img = self.load_pair(summer_path, winter_path)
        try:
            with profiler.time("feature_extraction"):
                _, _, mkpts0, mkpts1, mconf = self._extract_and_match(s_img, w_img)
            with profiler.time("matrix_estimation"):
                match_result = filter_with_ransac(mkpts0, mkpts1, mconf, self.cfg)
                homo_result = warp_image(s_img, w_img, match_result, self.cfg)
        except Exception as exc:
            warnings.warn(f"Pair {pair_id} failed: {exc}", RuntimeWarning, stacklevel=2)
            for stage in ("feature_extraction", "matrix_estimation"):
                if stage not in profiler._current:
                    profiler._current[stage] = 0.0
            match_result = MatchResult.invalid()
            homo_result = HomographyResult.invalid()

        profiler.end_run(is_warmup=is_warmup)

        return PairResult(
            pair_id=pair_id,
            summer_path=summer_path,
            winter_path=winter_path,
            summer_img=s_img,
            winter_img=w_img,
            match_result=match_result,
            homo_result=homo_result,
        )


# -- Pair list helpers --------------------------------------------------------

def load_pair_list(pair_list_path: Path) -> list[tuple[Path, Path]]:
    if not pair_list_path.exists():
        raise FileNotFoundError(
            f"Pair list not found: {pair_list_path}\n"
            "Run  python scripts/setup_data.py  first."
        )
    pairs = []
    with open(pair_list_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 2:
                warnings.warn(f"Skipping malformed line: {line!r}", RuntimeWarning)
                continue
            pairs.append((Path(parts[0].strip()), Path(parts[1].strip())))
    if not pairs:
        raise ValueError(f"No valid pairs found in {pair_list_path}")
    return pairs
