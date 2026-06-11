"""
Visualization utilities -- match lines, warped overlays, latency bar charts.
All functions save to disk and return the output Path.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")          # headless rendering -- no display required
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

from .config import Config, DEFAULT_CONFIG
from .types import MatchResult, HomographyResult


# -- Match visualization -------------------------------------------------------

def draw_matches(
    summer_img: np.ndarray,
    winter_img: np.ndarray,
    match_result: MatchResult,
    pair_id: int,
    config: Config = DEFAULT_CONFIG,
) -> Path:
    """
    Side-by-side match visualisation with coloured correspondence lines.

    Colour encodes match confidence (green = high, red = low).
    Inlier keypoints are drawn as filled circles; only inlier lines are shown.
    """
    out_path = config.matches_dir / f"match_{pair_id:02d}.png"

    # Convert BGR -> RGB for matplotlib
    s_rgb = cv2.cvtColor(summer_img, cv2.COLOR_BGR2RGB)
    w_rgb = cv2.cvtColor(winter_img, cv2.COLOR_BGR2RGB)

    Hs, Ws = s_rgb.shape[:2]
    Hw, Ww = w_rgb.shape[:2]
    canvas_h = max(Hs, Hw)

    # Pad shorter image to same height
    if Hs < canvas_h:
        pad = np.zeros((canvas_h - Hs, Ws, 3), dtype=np.uint8)
        s_rgb = np.vstack([s_rgb, pad])
    if Hw < canvas_h:
        pad = np.zeros((canvas_h - Hw, Ww, 3), dtype=np.uint8)
        w_rgb = np.vstack([w_rgb, pad])

    canvas = np.hstack([s_rgb, w_rgb])

    fig, ax = plt.subplots(1, 1, figsize=(20, 8))
    ax.imshow(canvas)
    ax.axis("off")

    if match_result.valid and match_result.num_inliers > 0:
        mkpts0 = match_result.mkpts0
        mkpts1 = match_result.mkpts1 + np.array([Ws, 0], dtype=np.float32)
        conf = match_result.mconf

        # Normalise confidence for colormap
        c_norm = (conf - conf.min()) / ((conf.max() - conf.min()) + 1e-8)
        colours = cm.RdYlGn(c_norm)

        for (x0, y0), (x1, y1), col in zip(mkpts0, mkpts1, colours):
            ax.plot([x0, x1], [y0, y1], color=col, linewidth=0.6, alpha=0.7)

        ax.scatter(mkpts0[:, 0], mkpts0[:, 1], s=8, c="lime", zorder=3, linewidths=0)
        ax.scatter(mkpts1[:, 0], mkpts1[:, 1], s=8, c="lime", zorder=3, linewidths=0)

        status = "[PASS] PASS" if match_result.inlier_ratio >= config.min_inlier_ratio else "[WARN] BELOW TARGET"
        title = (
            f"Pair {pair_id:02d}  |  "
            f"Inliers: {match_result.num_inliers}/{match_result.num_raw}  "
            f"({match_result.inlier_ratio:.1%})  {status}"
        )
    else:
        title = f"Pair {pair_id:02d}  |  [FAIL] No valid matches"

    ax.set_title(title, fontsize=13, fontweight="bold", pad=8)

    # Separator line between the two images
    ax.axvline(x=Ws, color="white", linewidth=2, alpha=0.6)
    ax.text(Ws / 2, 10, "Summer / Spring", ha="center", va="top",
            fontsize=10, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.5))
    ax.text(Ws + Ww / 2, 10, "Winter (Snow-Covered)", ha="center", va="top",
            fontsize=10, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.5))

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved match visualisation -> {out_path}")
    return out_path


# -- Warp visualisation --------------------------------------------------------

def draw_warped(
    summer_img: np.ndarray,
    winter_img: np.ndarray,
    homo_result: HomographyResult,
    pair_id: int,
    config: Config = DEFAULT_CONFIG,
) -> Path:
    """
    Three-panel figure: (Summer source | Warped summer | Winter target).
    Corner error and pass/fail status are annotated on the middle panel.
    """
    out_path = config.warped_dir / f"warped_{pair_id:02d}.png"

    s_rgb = cv2.cvtColor(summer_img, cv2.COLOR_BGR2RGB)
    w_rgb = cv2.cvtColor(winter_img, cv2.COLOR_BGR2RGB)
    warped_rgb = cv2.cvtColor(homo_result.warped, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    titles = ["Summer (Source)", "Warped Summer -> Winter", "Winter (Target)"]
    imgs = [s_rgb, warped_rgb, w_rgb]

    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=6)
        ax.axis("off")

    # Annotate corner error on the middle panel
    if homo_result.valid:
        status_text = f"Corner Error: {homo_result.corner_error:.2f} px  [PASS] PASS"
        border_col = "#00cc44"
    else:
        status_text = f"Corner Error: {homo_result.corner_error:.2f} px  [FAIL] FAIL"
        border_col = "#cc2200"

    axes[1].set_title(
        f"Warped Summer -> Winter\n{status_text}",
        fontsize=11, fontweight="bold", pad=6, color=border_col,
    )

    # Coloured border on the middle panel
    for spine in axes[1].spines.values():
        spine.set_edgecolor(border_col)
        spine.set_linewidth(3)
        spine.set_visible(True)

    fig.suptitle(
        f"Pair {pair_id:02d}  |  Homography Alignment  |  "
        f"Inlier Ratio: {homo_result.inlier_ratio:.1%}",
        fontsize=13, fontweight="bold", y=1.01,
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved warp visualisation  -> {out_path}")
    return out_path


# -- Overlay blend -------------------------------------------------------------

def draw_overlay(
    winter_img: np.ndarray,
    homo_result: HomographyResult,
    pair_id: int,
    config: Config = DEFAULT_CONFIG,
    alpha: float = 0.5,
) -> Path:
    """
    Semi-transparent overlay of the warped summer image on winter.
    Useful for visual inspection of alignment quality.
    """
    out_path = config.warped_dir / f"overlay_{pair_id:02d}.png"

    if not homo_result.valid:
        cv2.imwrite(str(out_path), winter_img)
        return out_path

    Hw, Ww = winter_img.shape[:2]
    warped_resized = cv2.resize(homo_result.warped, (Ww, Hw))

    blended = cv2.addWeighted(warped_resized, alpha, winter_img, 1 - alpha, 0)
    cv2.imwrite(str(out_path), blended)
    print(f"  Saved overlay image       -> {out_path}")
    return out_path


# -- Latency chart -------------------------------------------------------------

def draw_latency_chart(
    records: dict,
    latency_target_ms: float,
    config: Config = DEFAULT_CONFIG,
) -> Path:
    """
    Horizontal grouped bar chart of mean latency ± std per pipeline stage.
    """
    out_path = config.latency_dir / "latency_chart.png"

    stages = list(records.keys())
    means = [records[s]["mean_ms"] for s in stages]
    stds = [records[s]["std_ms"] for s in stages]

    colours = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"][:len(stages)]

    fig, ax = plt.subplots(figsize=(10, 5))
    y_pos = np.arange(len(stages))
    bars = ax.barh(y_pos, means, xerr=stds, align="center",
                   color=colours, ecolor="black", capsize=5, height=0.5)

    # Per-stage budget line (target / n_stages)
    per_stage_budget = latency_target_ms / max(len(stages) - 1, 1)  # exclude total
    ax.axvline(x=latency_target_ms, color="red", linestyle="--",
               linewidth=1.5, label=f"End-to-end target ({latency_target_ms:.0f} ms)")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([s.replace("_", " ").title() for s in stages], fontsize=11)
    ax.set_xlabel("Latency (ms)", fontsize=11)
    ax.set_title("Pipeline Stage Latency Profile", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)

    # Value labels
    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            mean + std + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{mean:.1f} ms", va="center", fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved latency chart       -> {out_path}")
    return out_path
