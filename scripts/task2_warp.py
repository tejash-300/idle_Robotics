"""
Task 2 -- Geometric Transformation Estimation (Homography)
===========================================================
Computes the 3x3 perspective homography H from Task 1 inliers,
warps the summer image onto the winter frame, and exports 5
three-panel alignment visualisations.

Usage:
    python scripts/task2_warp.py
    python scripts/task2_warp.py --pairs-file data/pair_list.txt
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config
from src.pipeline import TemporalMatchingPipeline, load_pair_list
from src.visualizer import draw_warped, draw_overlay


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 2: Homography estimation & warping")
    parser.add_argument("--pairs-file", type=Path,
                        default=ROOT / "data" / "pair_list.txt")
    parser.add_argument("--n-pairs", type=int, default=5)
    args = parser.parse_args()

    cfg = Config(n_pairs=args.n_pairs)

    print(f"\n{'='*60}")
    print("  Task 2: Geometric Transformation Estimation")
    print(f"{'='*60}")
    pipeline = TemporalMatchingPipeline(cfg)
    print(f"  Corner error target: < {cfg.corner_error_thresh} px\n")

    try:
        pairs = load_pair_list(args.pairs_file)[:args.n_pairs]
    except FileNotFoundError as e:
        print(f"[ERROR] {e}\n  -> Run  python scripts/setup_data.py  first.")
        sys.exit(1)

    results = []
    for i, (s, w) in enumerate(pairs):
        print(f"  Pair {i:02d}: {s.name} <-> {w.name}")
        r = pipeline.run_pair(s, w, pair_id=i)
        hr, mr = r.homo_result, r.match_result
        if mr.valid:
            status = "[PASS]" if hr.valid else "[FAIL] above threshold"
            print(f"    Inlier ratio  : {mr.inlier_ratio:.1%}")
            print(f"    Corner error  : {hr.corner_error:.2f} px  {status}")
            print(f"    H translation : dx={hr.H[0,2]:+.2f} px  dy={hr.H[1,2]:+.2f} px")
        else:
            print("    [FAIL] matching failed")
        draw_warped(r.summer_img, r.winter_img, hr, pair_id=i, config=cfg)
        draw_overlay(r.winter_img, hr, pair_id=i, config=cfg)
        results.append(r)

    n_pass = sum(1 for r in results if r.homo_result.valid)
    valid = [r for r in results if r.homo_result.valid]
    mean_err = (sum(r.homo_result.corner_error for r in valid)
                / max(1, len(valid)))

    print(f"\n{'='*60}")
    print(f"  Task 2 Summary  |  {n_pass}/{len(results)} PASS  "
          f"|  Mean error: {mean_err:.2f} px")
    print(f"  Output: {cfg.warped_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
