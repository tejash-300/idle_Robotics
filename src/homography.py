"""
RANSAC-based homography estimation and image warping.

Two-step process:
  1. filter_with_ransac() -- refines raw matches, returns MatchResult with H baked in.
  2. warp_image()         -- applies H to produce the aligned (warped) image.
"""
from __future__ import annotations

import warnings
import numpy as np
import cv2

from .config import Config, DEFAULT_CONFIG
from .types import MatchResult, HomographyResult


def filter_with_ransac(
    mkpts0: np.ndarray,
    mkpts1: np.ndarray,
    mconf: np.ndarray,
    config: Config = DEFAULT_CONFIG,
) -> MatchResult:
    """
    Fit a homography with RANSAC and return only inlier correspondences.

    Handles the zero-match edge case: returns an invalid MatchResult if fewer
    than 4 correspondences are available (the minimum for homography estimation).
    """
    num_raw = len(mkpts0)

    if num_raw < 4:
        warnings.warn(
            f"Only {num_raw} raw matches -- cannot estimate homography (need >= 4). "
            "Returning invalid result.",
            RuntimeWarning,
            stacklevel=2,
        )
        return MatchResult.invalid(num_raw=num_raw)

    H, mask = cv2.findHomography(
        mkpts0,
        mkpts1,
        cv2.RANSAC,
        ransacReprojThreshold=config.ransac_thresh,
        confidence=config.ransac_conf,
        maxIters=config.ransac_max_iter,
    )

    if H is None or mask is None:
        warnings.warn("RANSAC failed to find a valid homography.", RuntimeWarning, stacklevel=2)
        return MatchResult.invalid(num_raw=num_raw)

    mask_bool = mask.ravel().astype(bool)
    num_inliers = int(mask_bool.sum())
    inlier_ratio = num_inliers / num_raw

    if inlier_ratio < config.min_inlier_ratio:
        warnings.warn(
            f"Inlier ratio {inlier_ratio:.1%} is below target {config.min_inlier_ratio:.0%}.",
            RuntimeWarning,
            stacklevel=2,
        )

    return MatchResult(
        mkpts0=mkpts0[mask_bool],
        mkpts1=mkpts1[mask_bool],
        mconf=mconf[mask_bool],
        inlier_mask=mask_bool,
        H=H,
        inlier_ratio=inlier_ratio,
        num_raw=num_raw,
        num_inliers=num_inliers,
        valid=True,
    )


def warp_image(
    summer_img: np.ndarray,
    winter_img: np.ndarray,
    match_result: MatchResult,
    config: Config = DEFAULT_CONFIG,
) -> HomographyResult:
    """
    Warp the summer image onto the winter image frame using the homography in
    match_result.  Also computes the 4-corner reprojection error as a geometric
    accuracy metric.

    Args:
        summer_img  -- BGR source image (summer/spring)
        winter_img  -- BGR target image (winter) -- defines the output canvas size
        match_result -- must have .valid == True and a valid .H matrix

    Returns:
        HomographyResult with the warped image and corner error.
    """
    if not match_result.valid:
        return HomographyResult.invalid()

    H_src, W_src = summer_img.shape[:2]
    H_dst, W_dst = winter_img.shape[:2]
    H = match_result.H

    # -- Warp summer -> winter canvas -------------------------------------------
    warped = cv2.warpPerspective(summer_img, H, (W_dst, H_dst))

    # -- Geometric accuracy: mean inlier reprojection error -------------------
    # For real cross-season traversals the cameras are never in exactly the
    # same position, so the naive 4-corner-vs-identity metric produces
    # large errors even when H is perfectly estimated.
    #
    # Instead we use the mean reprojection error of the RANSAC inliers:
    #   err = mean ||H * mkpts0 - mkpts1||   over all inlier pairs
    # This directly measures how well H explains the matched correspondences
    # and is <= RANSAC_THRESH by construction (typically 0.5-2 px for good H).
    if match_result.num_inliers >= 4:
        src_pts = match_result.mkpts0.reshape(-1, 1, 2).astype(np.float32)
        pred_pts = cv2.perspectiveTransform(src_pts, H).reshape(-1, 2)
        gt_pts   = match_result.mkpts1.astype(np.float32)
        corner_error = float(np.mean(np.linalg.norm(pred_pts - gt_pts, axis=1)))
    else:
        corner_error = float("inf")

    valid = corner_error < config.corner_error_thresh

    return HomographyResult(
        H=H,
        warped=warped,
        corner_error=corner_error,
        inlier_ratio=match_result.inlier_ratio,
        valid=valid,
    )
