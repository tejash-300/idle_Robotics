"""
Task 3 -- Pipeline Optimization & Real-Time Profiling
======================================================
Profiles the full pipeline across three stages:
  1. Data Loading         -- cv2.imread for both images
  2. Feature Extraction   -- SuperPoint (ONNX) + LightGlue matching
  3. Matrix Estimation    -- RANSAC + cv2.warpPerspective

Two backends are compared:
  torch  -- PyTorch inference (baseline)
  onnx   -- ONNX Runtime (optimized, default when model exists)

Usage:
    python scripts/task3_benchmark.py               # auto-selects best backend
    python scripts/task3_benchmark.py --backend torch
    python scripts/task3_benchmark.py --backend onnx
    python scripts/task3_benchmark.py --warmup 5 --runs 20
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config
from src.pipeline import TemporalMatchingPipeline, load_pair_list
from src.profiler import StageProfiler
from src.visualizer import draw_latency_chart


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Task 3: Latency profiling and ONNX optimization benchmarking")
    parser.add_argument("--pairs-file", type=Path,
                        default=ROOT / "data" / "pair_list.txt")
    parser.add_argument("--backend", choices=["auto", "torch", "onnx"], default="auto")
    parser.add_argument("--onnx-path", type=Path,
                        default=ROOT / "output" / "onnx" / "superpoint_dynamic.onnx")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--n-pairs", type=int, default=5)
    args = parser.parse_args()

    cfg = Config(n_pairs=args.n_pairs,
                 profile_warmup=args.warmup,
                 profile_runs=args.runs)

    # Resolve backend
    backend = args.backend
    if backend == "auto":
        backend = "onnx" if args.onnx_path.exists() else "torch"

    extractor = None
    if backend == "onnx":
        if not args.onnx_path.exists():
            print(f"[ERROR] ONNX model not found: {args.onnx_path}")
            print("  -> Run  python scripts/export_onnx.py  first.")
            sys.exit(1)
        from src.extractor import OnnxSuperPointExtractor
        extractor = OnnxSuperPointExtractor(str(args.onnx_path), cfg)
    elif backend == "torch":
        from src.extractor import SuperPointExtractor
        extractor = SuperPointExtractor(cfg)

    print(f"\n{'='*60}")
    print("  Task 3: Pipeline Optimization & Real-Time Profiling")
    print(f"{'='*60}")
    pipeline = TemporalMatchingPipeline(cfg, extractor=extractor)
    print(f"  Backend  : {backend.upper()}")
    print(f"  Warmup   : {args.warmup}  |  Runs: {args.runs}")
    print(f"  Target   : < {cfg.latency_target_ms:.0f} ms\n")

    try:
        pairs = load_pair_list(args.pairs_file)[:args.n_pairs]
    except FileNotFoundError as e:
        print(f"[ERROR] {e}\n  -> Run  python scripts/setup_data.py  first.")
        sys.exit(1)

    profiler = StageProfiler(warmup=args.warmup, runs=args.runs)
    total_iters = args.warmup + args.runs
    n_pairs = len(pairs)

    print(f"  Running {args.warmup} warmup + {args.runs} profiling iterations...")
    for i in range(total_iters):
        s_path, w_path = pairs[i % n_pairs]
        is_warmup = i < args.warmup
        pipeline.run_pair_profiled(
            s_path, w_path, profiler=profiler,
            pair_id=i % n_pairs, is_warmup=is_warmup)
        if (i + 1) % 5 == 0 or i == total_iters - 1:
            phase = "warmup" if is_warmup else f"run {i - args.warmup + 1}/{args.runs}"
            print(f"    [{phase}] iter {i+1}/{total_iters}")

    records = profiler.to_dict()
    total_mean = records.get("total_pipeline", {}).get("mean_ms", 0)
    status = "[PASS]" if total_mean < cfg.latency_target_ms else \
             f"[CPU] GPU needed for <{cfg.latency_target_ms:.0f}ms"

    print(f"\n{'='*60}")
    print("  Latency Report")
    print(f"{'='*60}")
    print(profiler.to_markdown_table(cfg.latency_target_ms))
    print(f"\n  End-to-end: {total_mean:.1f} ms  {status}")

    # Save outputs
    json_out = cfg.latency_dir / f"latency_{backend}.json"
    profiler.save_json(json_out)
    draw_latency_chart(records, cfg.latency_target_ms, cfg)

    print(f"\n{'='*60}")
    print(f"  JSON   : {json_out}")
    print(f"  Chart  : {cfg.latency_dir}/latency_chart.png")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
