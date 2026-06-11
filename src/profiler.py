"""
Latency profiler -- measures wall-clock time for each pipeline stage.

Usage pattern:
    profiler = StageProfiler(warmup=5, runs=20)

    for i in range(profiler.total_runs):
        with profiler.time("data_loading"):
            img0, img1 = pipeline.load_pair(...)
        with profiler.time("feature_extraction"):
            f0, f1 = ...
        with profiler.time("matrix_estimation"):
            result = ...
        profiler.end_run(warmup=(i < profiler.warmup))

    records = profiler.records
    print(profiler.to_markdown_table())
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

import numpy as np

from .types import ProfileRecord


class StageProfiler:
    STAGES = ["data_loading", "feature_extraction", "matrix_estimation"]

    def __init__(self, warmup: int = 5, runs: int = 20) -> None:
        self.warmup = warmup
        self.runs = runs
        self.total_runs = warmup + runs
        self._current_warmup = True
        self._run_index = 0
        self._current: dict[str, float] = {}
        self.records: dict[str, ProfileRecord] = {
            s: ProfileRecord(stage=s) for s in self.STAGES
        }

    @contextmanager
    def time(self, stage: str) -> Generator[None, None, None]:
        """Context manager that records elapsed ms for `stage`."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            self._current[stage] = elapsed_ms

    def end_run(self, is_warmup: bool = False) -> None:
        """
        Commit the timings recorded in the current run.
        Warmup timings are discarded.
        """
        if not is_warmup:
            for stage, elapsed in self._current.items():
                if stage in self.records:
                    self.records[stage].times_ms.append(elapsed)
        self._current = {}
        self._run_index += 1

    # -- Reporting -------------------------------------------------------------

    def total_per_run(self) -> ProfileRecord:
        """Synthesise a 'total' record by summing across stages per run."""
        rec = ProfileRecord(stage="total_pipeline")
        if not self.records[self.STAGES[0]].times_ms:
            return rec
        n = len(self.records[self.STAGES[0]].times_ms)
        for i in range(n):
            total = sum(
                self.records[s].times_ms[i]
                for s in self.STAGES
                if i < len(self.records[s].times_ms)
            )
            rec.times_ms.append(total)
        return rec

    def to_markdown_table(self, latency_target_ms: float = 50.0) -> str:
        lines = [
            "| Stage | Mean (ms) | Std (ms) | Min (ms) | Max (ms) |",
            "|-------|-----------|----------|----------|----------|",
        ]
        for stage, rec in self.records.items():
            lines.append(
                f"| {stage.replace('_', ' ').title()} "
                f"| {rec.mean:7.2f} "
                f"| {rec.std:7.2f} "
                f"| {rec.minimum:7.2f} "
                f"| {rec.maximum:7.2f} |"
            )
        total = self.total_per_run()
        status = "[PASS] PASS" if total.mean < latency_target_ms else "[FAIL] FAIL"
        lines.append(
            f"| **Total Pipeline** "
            f"| **{total.mean:7.2f}** "
            f"| {total.std:7.2f} "
            f"| {total.minimum:7.2f} "
            f"| {total.maximum:7.2f} | {status} (target < {latency_target_ms:.0f} ms) |"
        )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        out = {}
        for stage, rec in self.records.items():
            out[stage] = {
                "mean_ms": rec.mean,
                "std_ms": rec.std,
                "min_ms": rec.minimum,
                "max_ms": rec.maximum,
                "runs": len(rec.times_ms),
                "all_ms": rec.times_ms,
            }
        total = self.total_per_run()
        out["total_pipeline"] = {
            "mean_ms": total.mean,
            "std_ms": total.std,
            "min_ms": total.minimum,
            "max_ms": total.maximum,
            "runs": len(total.times_ms),
        }
        return out

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"Latency JSON saved -> {path}")
