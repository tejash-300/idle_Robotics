"""
Task 1 -- Robust Feature Extraction & Matching
================================================
Extracts SuperPoint keypoints from each cross-season pair,
matches them with LightGlue, filters outliers with RANSAC,
and exports 5 side-by-side match visualisations.

Usage:
    python scripts/task1_match.py
    python scripts/task1_match.py --pairs-file data/pair_list.txt --n-pairs 5
"""
from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config
from src.pipeline import TemporalMatchingPipeline, load_pair_list
from src.visualizer import draw_matches


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 1: Cross-season feature matching")
    parser.add_argument("--pairs-file", type=Path,
                        default=ROOT / "data" / "pair_list.txt")
    parser.add_argument("--n-pairs", type=int, default=5)
    args = parser.parse_args()

    cfg = Config(n_pairs=args.n_pairs)

    print(f"\n{'='*60}")
    print("  Task 1: Robust Feature Extraction & Matching")
    print(f"{'='*60}")
    pipeline = TemporalMatchingPipeline(cfg)
    print(f"  Min inlier ratio : {cfg.min_inlier_ratio:.0%}\n")

    try:
        pairs = load_pair_list(args.pairs_file)[:args.n_pairs]
    except FileNotFoundError as e:
        print(f"[ERROR] {e}\n  -> Run  python scripts/setup_data.py  first.")
        sys.exit(1)

    results = []
    for i, (s, w) in enumerate(pairs):
        print(f"  Pair {i:02d}: {s.name} <-> {w.name}")
        r = pipeline.run_pair(s, w, pair_id=i)
        mr = r.match_result
        if mr.valid:
            ok = mr.inlier_ratio >= cfg.min_inlier_ratio
            print(f"    Matches (raw/inliers): {mr.num_raw} / {mr.num_inliers}"
                  f"  |  Inlier ratio: {mr.inlier_ratio:.1%}"
                  f"  |  {'[PASS]' if ok else '[WARN] BELOW TARGET'}")
        else:
            print("    [FAIL] < 4 correspondences -- no valid homography")
        draw_matches(r.summer_img, r.winter_img, mr, pair_id=i, config=cfg)
        results.append(r)

    n_pass = sum(1 for r in results
                 if r.match_result.valid
                 and r.match_result.inlier_ratio >= cfg.min_inlier_ratio)
    valid = [r for r in results if r.match_result.valid]
    mean_ratio = (sum(r.match_result.inlier_ratio for r in valid)
                  / max(1, len(valid)))

    print(f"\n{'='*60}")
    print(f"  Task 1 Summary  |  {n_pass}/{len(results)} PASS  "
          f"|  Mean inlier ratio: {mean_ratio:.1%}")
    print(f"  Output: {cfg.matches_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
