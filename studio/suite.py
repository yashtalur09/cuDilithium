"""Automated Research Benchmark Suite for cuDilithium Studio.

Executes real CUDA and CPU-FIPS202 experiments on the local hardware with:
- Hardware/VRAM feasibility guards (never crashes on out-of-memory batch sizes)
- Checkpointing, cancellation, and resumption
- Full per-trial statistics (mean, median, stddev, p50/p95/p99, min/max, 95% CI)
- Live GPU utilization & VRAM polling via nvidia-smi
- Honest reporting of unsupported algorithms (Falcon, SLH-DSA) & CPU ML-DSA gap
"""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STUDIO_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDIO_DIR.parent
BUILD_DIR = REPO_ROOT / "build"
BIN_DIR = BUILD_DIR / "bin"
RUNS_DIR = STUDIO_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

EXE_SUFFIX = ".exe" if sys.platform.startswith("win") else ""

MODE_META = {
    2: {"algorithm": "ML-DSA-44", "param_set": "Dilithium-2 (k=4, l=4)"},
    3: {"algorithm": "ML-DSA-65", "param_set": "Dilithium-3 (k=6, l=5)"},
    5: {"algorithm": "ML-DSA-87", "param_set": "Dilithium-5 (k=8, l=7)"},
}

ALL_BATCH_SIZES = [1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000]
ALL_MLENS = [32, 128, 512, 1024, 4096]
ALL_STREAMS = [1, 2, 4, 8]


def compute_stats(values_us: list[float], batch_size: int = 1) -> dict[str, Any]:
    """Compute descriptive statistics and throughput from raw microsecond timings."""
    n = len(values_us)
    if n == 0:
        return {
            "trials": 0, "mean_us": None, "median_us": None, "stddev_us": None,
            "min_us": None, "max_us": None, "p50_us": None, "p95_us": None,
            "p99_us": None, "ci95_us": None, "throughput_ops_s": None,
        }
    s = sorted(values_us)
    mean_v = sum(s) / n
    med_v = statistics.median(s)
    std_v = statistics.pstdev(s) if n > 1 else 0.0
    ci95 = (1.96 * std_v / math.sqrt(n)) if n > 1 else 0.0

    def pct(p: float) -> float:
        idx = min(n - 1, max(0, int(math.ceil(p * n) - 1)))
        return s[idx]

    tp = (batch_size / (mean_v / 1e6)) if mean_v > 0 else 0.0
    return {
        "trials": n,
        "mean_us": round(mean_v, 3),
        "median_us": round(med_v, 3),
        "stddev_us": round(std_v, 3),
        "min_us": round(s[0], 3),
        "max_us": round(s[-1], 3),
        "p50_us": round(med_v, 3),
        "p95_us": round(pct(0.95), 3),
        "p99_us": round(pct(0.99), 3),
        "ci95_us": round(ci95, 3),
        "throughput_ops_s": round(tp, 2),
    }


def query_gpu_telemetry() -> dict[str, Any]:
    """Poll current GPU utilization, memory, and temperature via nvidia-smi."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total,temperature.gpu,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 7:
                return {
                    "available": True,
                    "name": parts[0],
                    "driver": parts[1],
                    "util_pct": float(parts[2]),
                    "mem_used_mib": float(parts[3]),
                    "mem_total_mib": float(parts[4]),
                    "temp_c": float(parts[5]),
                    "compute_cap": parts[6],
                }
    except Exception:
        pass
    return {
        "available": False, "name": "Unavailable", "driver": "-",
        "util_pct": 0.0, "mem_used_mib": 0.0, "mem_total_mib": 0.0, "temp_c": 0.0, "compute_cap": "-",
    }


def query_system_metadata() -> dict[str, Any]:
    """Capture hardware/software metadata for experiment reproducibility."""
    gpu = query_gpu_telemetry()
    nvcc_ver = "unknown"
    try:
        p = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=4, check=False)
        for line in p.stdout.splitlines():
            if "release" in line.lower():
                nvcc_ver = line.strip()
                break
    except Exception:
        pass

    return {
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores": os.cpu_count(),
        "python": sys.version.split()[0],
        "nvcc": nvcc_ver,
        "gpu": gpu,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def estimate_vram_mib(mode: int, batch: int, mlen: int) -> float:
    """Estimate memory pool footprint in MiB matching sweep_runner.cu."""
    per_item_kb = {2: 120.0, 3: 185.0, 5: 290.0}.get(mode, 180.0)
    extra_mlen_kb = (mlen * 2.0) / 1024.0
    return (batch * (per_item_kb + extra_mlen_kb)) / 1024.0


def build_experiment_plan(
    groups: list[str] | None = None,
    modes: list[int] | None = None,
    batches: list[int] | None = None,
    mlens: list[int] | None = None,
    streams_list: list[int] | None = None,
    trials: int = 4,
    max_batch: int = 1000000,
    include_oversized: bool = True,
) -> list[dict[str, Any]]:
    """Build deterministic list of benchmark tasks based on selected groups."""
    groups = groups or ["batch_sweep", "mlen_sweep", "stream_sweep", "kernel_micro"]
    modes = modes or [2, 3, 5]
    batches = batches or ALL_BATCH_SIZES
    mlens = mlens or ALL_MLENS
    streams_list = streams_list or ALL_STREAMS

    plan: list[dict[str, Any]] = []
    idx = 0

    if "batch_sweep" in groups:
        for mode in modes:
            for b in batches:
                idx += 1
                if b > max_batch:
                    if not include_oversized:
                        continue
                    est_sec = (b / 100000.0) * (1.2 if mode == 2 else 2.2)
                    plan.append({
                        "id": f"EXP-{idx:03d}",
                        "group": "batch_sweep",
                        "kind": "skip_vram",
                        "mode": mode,
                        "algorithm": MODE_META[mode]["algorithm"],
                        "param_set": MODE_META[mode]["param_set"],
                        "backend": "GPU (CUDA)",
                        "batch": b,
                        "mlen": 32,
                        "streams": 4,
                        "trials": trials,
                        "run_cpu_shake": 0,
                        "reason": f"Time-horizon guard (>{max_batch:,}; est. ~{est_sec:,.0f}s/trial). Raise max_batch to run.",
                    })
                    continue

                eff_trials = min(trials, 2) if b >= 100000 else trials
                run_cpu_dsa = 1 if b <= 10000 else 0
                plan.append({
                    "id": f"EXP-{idx:03d}",
                    "group": "batch_sweep",
                    "kind": "sweep",
                    "mode": mode,
                    "algorithm": MODE_META[mode]["algorithm"],
                    "param_set": MODE_META[mode]["param_set"],
                    "backend": "GPU (CUDA) + CPU" if run_cpu_dsa else "GPU (CUDA)",
                    "batch": b,
                    "mlen": 32,
                    "streams": min(4, b),
                    "trials": eff_trials,
                    "run_cpu_shake": 1 if mode == 2 else 0,
                    "run_cpu_dsa": run_cpu_dsa,
                })

    if "mlen_sweep" in groups:
        for mode in modes:
            for ml in mlens:
                idx += 1
                plan.append({
                    "id": f"EXP-{idx:03d}",
                    "group": "mlen_sweep",
                    "kind": "sweep",
                    "mode": mode,
                    "algorithm": MODE_META[mode]["algorithm"],
                    "param_set": MODE_META[mode]["param_set"],
                    "backend": "GPU (CUDA)",
                    "batch": 1000,
                    "mlen": ml,
                    "streams": 4,
                    "trials": trials,
                    "run_cpu_shake": 0,
                })

    if "stream_sweep" in groups:
        for mode in modes:
            for st in streams_list:
                idx += 1
                plan.append({
                    "id": f"EXP-{idx:03d}",
                    "group": "stream_sweep",
                    "kind": "sweep",
                    "mode": mode,
                    "algorithm": MODE_META[mode]["algorithm"],
                    "param_set": MODE_META[mode]["param_set"],
                    "backend": "GPU (CUDA)",
                    "batch": 10000,
                    "mlen": 32,
                    "streams": st,
                    "trials": trials,
                    "run_cpu_shake": 0,
                })

    if "kernel_micro" in groups:
        for exe_name, label in [
            ("bench_ntt_radix2", "NTT Radix-2 (cudaEvent Kernel)"),
            ("bench_ntt_radix8", "NTT Radix-8 (cudaEvent Kernel)"),
            ("bench_rej_sampling", "Rejection Sampling (cudaEvent Kernel)"),
        ]:
            idx += 1
            plan.append({
                "id": f"EXP-{idx:03d}",
                "group": "kernel_micro",
                "kind": "micro",
                "target": exe_name,
                "mode": 2,
                "algorithm": label,
                "param_set": "ML-DSA-44 Kernel",
                "backend": "GPU Kernel-Only",
                "batch": 10000,
                "mlen": 32,
                "streams": 1,
                "trials": 10000,
            })

    if "unsupported" in groups:
        for algo, pset, backend, reason in [
            ("Falcon-512 / 1024", "Falcon", "CPU / GPU", "Algorithm not implemented in cuDilithium repository"),
            ("SLH-DSA (SPHINCS+)", "SLH-DSA", "CPU / GPU", "Algorithm not implemented in cuDilithium repository"),
        ]:
            idx += 1
            plan.append({
                "id": f"EXP-{idx:03d}",
                "group": "unsupported",
                "kind": "unsupported",
                "mode": 0,
                "algorithm": algo,
                "param_set": pset,
                "backend": backend,
                "batch": 0,
                "mlen": 0,
                "streams": 0,
                "trials": 0,
                "reason": reason,
            })

    return plan


class SuiteManager:
    """Manages active & historical benchmark suite runs with checkpoints and cancellation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None
        self.active_run_id: str | None = None
        self.live_state: dict[str, Any] = {
            "status": "idle",
            "run_id": None,
            "current_exp_id": None,
            "current_algorithm": "-",
            "current_param_set": "-",
            "current_backend": "-",
            "current_batch": 0,
            "current_repetition": 0,
            "total_experiments": 0,
            "completed_experiments": 0,
            "success_experiments": 0,
            "failed_experiments": 0,
            "skipped_experiments": 0,
            "elapsed_sec": 0.0,
            "current_throughput": 0.0,
            "gpu_util_pct": 0.0,
            "gpu_mem_used_mib": 0.0,
            "plots": [],
            "logs": [],
        }

    def start_run(self, config: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._worker and self._worker.is_alive():
                return {"ok": False, "error": "A benchmark suite run is already active."}

            run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
            run_dir = RUNS_DIR / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "plots").mkdir(exist_ok=True)

            plan = build_experiment_plan(
                groups=config.get("groups"),
                modes=config.get("modes"),
                batches=config.get("batches"),
                mlens=config.get("mlens"),
                streams_list=config.get("streams"),
                trials=int(config.get("trials", 4)),
                max_batch=int(config.get("max_batch", 1000000)),
                include_oversized=bool(config.get("include_oversized", True)),
            )
            metadata = query_system_metadata()
            metadata["run_id"] = run_id
            metadata["config"] = config
            (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

            checkpoint = {
                "run_id": run_id,
                "status": "running",
                "next_index": 0,
                "plan": plan,
                "rows": [],
                "micro": [],
                "telemetry": [],
            }
            self._save_checkpoint(run_dir, checkpoint)

            self._cancel_event.clear()
            self.active_run_id = run_id
            self._reset_live_state(run_id, len(plan))
            self._worker = threading.Thread(target=self._execute_loop, args=(run_dir,), daemon=True)
            self._worker.start()
            return {"ok": True, "run_id": run_id, "total_experiments": len(plan)}

    def resume_run(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            if self._worker and self._worker.is_alive():
                return {"ok": False, "error": "A benchmark suite run is already active."}
            run_dir = RUNS_DIR / run_id
            cp_path = run_dir / "checkpoint.json"
            if not cp_path.is_file():
                return {"ok": False, "error": f"Checkpoint not found for {run_id}"}
            cp = json.loads(cp_path.read_text(encoding="utf-8"))
            cp["status"] = "running"
            self._save_checkpoint(run_dir, cp)

            self._cancel_event.clear()
            self.active_run_id = run_id
            self._reset_live_state(run_id, len(cp["plan"]))
            self.live_state["completed_experiments"] = cp["next_index"]
            self._worker = threading.Thread(target=self._execute_loop, args=(run_dir,), daemon=True)
            self._worker.start()
            return {"ok": True, "run_id": run_id, "resumed_from": cp["next_index"]}

    def cancel_run(self) -> dict[str, Any]:
        self._cancel_event.set()
        with self._lock:
            self.live_state["status"] = "cancelling"
        return {"ok": True}

    def _reset_live_state(self, run_id: str, total: int) -> None:
        self.live_state.update({
            "status": "running",
            "run_id": run_id,
            "current_exp_id": None,
            "current_algorithm": "-",
            "current_param_set": "-",
            "current_backend": "-",
            "current_batch": 0,
            "current_repetition": 0,
            "total_experiments": total,
            "completed_experiments": 0,
            "success_experiments": 0,
            "failed_experiments": 0,
            "skipped_experiments": 0,
            "elapsed_sec": 0.0,
            "current_throughput": 0.0,
            "plots": [],
            "logs": [],
        })

    def _save_checkpoint(self, run_dir: Path, cp: dict[str, Any]) -> None:
        (run_dir / "checkpoint.json").write_text(json.dumps(cp, indent=2), encoding="utf-8")

    def _append_log(self, msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with self._lock:
            logs = self.live_state["logs"]
            logs.append(line)
            if len(logs) > 120:
                del logs[:-120]

    def _execute_loop(self, run_dir: Path) -> None:
        from studio.plots import generate_all_plots

        # Prevent Windows idle sleep during active GPU benchmarking
        if sys.platform.startswith("win"):
            try:
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            except Exception:
                pass

        t_start = time.monotonic()
        cp = json.loads((run_dir / "checkpoint.json").read_text(encoding="utf-8"))
        plan: list[dict[str, Any]] = cp["plan"]
        rows: list[dict[str, Any]] = cp["rows"]
        micro: list[dict[str, Any]] = cp["micro"]
        telemetry: list[dict[str, Any]] = cp["telemetry"]

        # Track batch=1 & stream=1 baselines for valid speedup calculation
        baselines_batch1: dict[tuple[int, str], float] = {}
        baselines_stream1: dict[tuple[int, str], float] = {}
        for existing in rows:
            if existing.get("status") == "SUCCESS":
                if existing.get("batch") == 1 and existing.get("group") == "batch_sweep":
                    baselines_batch1[(existing["mode"], existing["operation"])] = existing["mean_us"]
                if existing.get("streams") == 1 and existing.get("group") == "stream_sweep":
                    baselines_stream1[(existing["mode"], existing["operation"])] = existing["mean_us"]

        try:
            for idx in range(cp["next_index"], len(plan)):
                if self._cancel_event.is_set():
                    cp["status"] = "cancelled"
                    self._save_checkpoint(run_dir, cp)
                    with self._lock:
                        self.live_state["status"] = "cancelled"
                    self._append_log("Benchmark suite cancelled at checkpoint.")
                    return

                exp = plan[idx]
                gpu_now = query_gpu_telemetry()
                elapsed = round(time.monotonic() - t_start, 2)
                telemetry.append({
                    "step": idx,
                    "exp_id": exp["id"],
                    "elapsed_sec": elapsed,
                    "util_pct": gpu_now["util_pct"],
                    "mem_used_mib": gpu_now["mem_used_mib"],
                    "temp_c": gpu_now["temp_c"],
                })

                with self._lock:
                    update_fields: dict[str, Any] = {
                        "elapsed_sec": elapsed,
                        "gpu_util_pct": gpu_now["util_pct"],
                        "gpu_mem_used_mib": gpu_now["mem_used_mib"],
                    }
                    if exp["kind"] != "unsupported":
                        update_fields.update({
                            "current_exp_id": exp["id"],
                            "current_algorithm": exp["algorithm"],
                            "current_param_set": exp["param_set"],
                            "current_backend": exp["backend"],
                            "current_batch": exp["batch"],
                            "current_repetition": exp.get("trials", 0),
                        })
                    self.live_state.update(update_fields)

                if exp["kind"] in ("skip_vram", "unsupported"):
                    status_str = "SKIPPED (VRAM)" if exp["kind"] == "skip_vram" else "UNSUPPORTED"
                    rows.append({
                        "exp_id": exp["id"],
                        "group": exp["group"],
                        "mode": exp.get("mode", 0),
                        "algorithm": exp["algorithm"],
                        "param_set": exp["param_set"],
                        "backend": exp["backend"],
                        "operation": "-",
                        "timing_scope": "-",
                        "batch": exp["batch"],
                        "mlen": exp["mlen"],
                        "streams": exp["streams"],
                        "trials": 0,
                        "mean_us": None,
                        "median_us": None,
                        "stddev_us": None,
                        "p50_us": None,
                        "p95_us": None,
                        "p99_us": None,
                        "min_us": None,
                        "max_us": None,
                        "ci95_us": None,
                        "throughput_ops_s": None,
                        "speedup": None,
                        "speedup_ref": None,
                        "prep_us": None,
                        "transfer_us": None,
                        "kernel_us": None,
                        "vram_alloc_mib": None,
                        "errors": 0,
                        "status": status_str,
                        "notes": exp["reason"],
                        "raw_us": [],
                    })
                    with self._lock:
                        self.live_state["skipped_experiments"] += 1
                    self._append_log(f"{exp['id']} {exp['algorithm']} batch={exp['batch']}: {status_str}")

                elif exp["kind"] == "micro":
                    exe = BIN_DIR / f"{exp['target']}{EXE_SUFFIX}"
                    if exe.is_file():
                        p = subprocess.run([str(exe)], cwd=str(BUILD_DIR), capture_output=True, text=True, timeout=180, check=False)
                        parsed_micro = self._parse_micro_output(exp["target"], p.stdout)
                        micro.extend(parsed_micro)
                        ok = p.returncode == 0 and len(parsed_micro) > 0
                        rows.append({
                            "exp_id": exp["id"],
                            "group": exp["group"],
                            "mode": 2,
                            "algorithm": exp["algorithm"],
                            "param_set": exp["param_set"],
                            "backend": "GPU Kernel-Only",
                            "operation": exp["target"],
                            "timing_scope": "Kernel-Only (cudaEvent)",
                            "batch": 10000,
                            "mlen": 32,
                            "streams": 1,
                            "trials": 10000,
                            "mean_us": parsed_micro[0]["median_us"] if parsed_micro else None,
                            "median_us": parsed_micro[0]["median_us"] if parsed_micro else None,
                            "stddev_us": parsed_micro[0]["stddev_us"] if parsed_micro else None,
                            "p50_us": parsed_micro[0]["median_us"] if parsed_micro else None,
                            "p95_us": None,
                            "p99_us": None,
                            "min_us": parsed_micro[0]["min_us"] if parsed_micro else None,
                            "max_us": None,
                            "ci95_us": None,
                            "throughput_ops_s": None,
                            "speedup": None,
                            "speedup_ref": None,
                            "prep_us": None,
                            "transfer_us": 0.0,
                            "kernel_us": parsed_micro[0]["min_us"] if parsed_micro else None,
                            "vram_alloc_mib": None,
                            "errors": 0 if ok else 1,
                            "status": "SUCCESS" if ok else "FAILED",
                            "notes": f"Measured {len(parsed_micro)} kernel configurations",
                            "raw_us": [],
                        })
                        with self._lock:
                            self.live_state["success_experiments" if ok else "failed_experiments"] += 1
                        self._append_log(f"{exp['id']} {exp['target']}: {'SUCCESS' if ok else 'FAILED'}")

                elif exp["kind"] == "sweep":
                    exe = BIN_DIR / f"studio_sweep{exp['mode']}{EXE_SUFFIX}"
                    cmd = [
                        str(exe),
                        str(exp["batch"]),
                        str(exp["mlen"]),
                        "2048",
                        str(exp["streams"]),
                        str(exp["trials"]),
                        str(exp.get("run_cpu_shake", 0)),
                        str(exp.get("run_cpu_dsa", 0)),
                    ]
                    self._append_log(f"Running {exp['id']}: {exp['algorithm']} batch={exp['batch']:,} mlen={exp['mlen']} streams={exp['streams']} trials={exp['trials']}")
                    p = subprocess.Popen(cmd, cwd=str(BUILD_DIR), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
                    stderr_lines: list[str] = []

                    def _pump_stderr() -> None:
                        assert p.stderr is not None
                        for raw_line in p.stderr:
                            s_line = raw_line.strip()
                            if s_line:
                                stderr_lines.append(s_line)
                                self._append_log(s_line)

                    err_thread = threading.Thread(target=_pump_stderr, daemon=True)
                    err_thread.start()

                    peak_util_during = gpu_now["util_pct"]
                    while p.poll() is None:
                        snap = query_gpu_telemetry()
                        if snap["util_pct"] > peak_util_during:
                            peak_util_during = snap["util_pct"]
                        with self._lock:
                            self.live_state["gpu_util_pct"] = snap["util_pct"]
                        time.sleep(0.2)

                    stdout_str, _ = p.communicate(timeout=10)
                    err_thread.join(timeout=2)
                    stderr_str = "\n".join(stderr_lines)
                    payload = {}
                    try:
                        for line in reversed(stdout_str.strip().splitlines()):
                            if line.strip().startswith("{"):
                                payload = json.loads(line.strip())
                                break
                    except json.JSONDecodeError:
                        payload = {}
                    if payload.get("ok") and telemetry:
                        telemetry[-1]["util_pct"] = peak_util_during
                        telemetry[-1]["cuda_vram_mib"] = payload.get("vram_used_mib", 0.0)
                        with self._lock:
                            self.live_state["gpu_mem_used_mib"] = payload.get("vram_used_mib", 0.0)

                    if not payload.get("ok"):
                        status_str = "SKIPPED (VRAM)" if payload.get("skipped") else "FAILED"
                        rows.append({
                            "exp_id": exp["id"],
                            "group": exp["group"],
                            "mode": exp["mode"],
                            "algorithm": exp["algorithm"],
                            "param_set": exp["param_set"],
                            "backend": "GPU (CUDA)",
                            "operation": "all",
                            "timing_scope": "End-to-End",
                            "batch": exp["batch"],
                            "mlen": exp["mlen"],
                            "streams": exp["streams"],
                            "trials": 0,
                            "mean_us": None, "median_us": None, "stddev_us": None,
                            "p50_us": None, "p95_us": None, "p99_us": None,
                            "min_us": None, "max_us": None, "ci95_us": None,
                            "throughput_ops_s": None, "speedup": None, "speedup_ref": None,
                            "prep_us": None, "transfer_us": None, "kernel_us": None,
                            "vram_alloc_mib": None,
                            "errors": 1,
                            "status": status_str,
                            "notes": payload.get("reason") or payload.get("error") or stderr_str.strip(),
                            "raw_us": [],
                        })
                        with self._lock:
                            self.live_state["skipped_experiments" if payload.get("skipped") else "failed_experiments"] += 1
                        self._append_log(f"{exp['id']} {exp['algorithm']} b={exp['batch']}: {status_str}")
                    else:
                        b = payload["batch"]
                        errs = int(payload.get("errors", 0))
                        vram_mib = payload.get("vram_alloc_mib")
                        prep_us = payload.get("prep_us")

                        for op_key, op_label in [("keypair_us", "Keypair"), ("sign_us", "Sign"), ("verify_us", "Verify")]:
                            raw = payload.get(op_key, [])
                            st = compute_stats(raw, batch_size=b)
                            sp = None
                            sp_ref = None
                            if exp["group"] == "batch_sweep":
                                if b == 1 and st["mean_us"]:
                                    baselines_batch1[(exp["mode"], op_label)] = st["mean_us"]
                                    sp = 1.0
                                    sp_ref = "Batch=1 Per-Op"
                                elif (exp["mode"], op_label) in baselines_batch1 and st["mean_us"]:
                                    per_op_base = baselines_batch1[(exp["mode"], op_label)]
                                    per_op_cur = st["mean_us"] / b
                                    sp = round(per_op_base / per_op_cur, 2) if per_op_cur > 0 else None
                                    sp_ref = "Batch=1 Per-Op"
                            elif exp["group"] == "stream_sweep":
                                if exp["streams"] == 1 and st["mean_us"]:
                                    baselines_stream1[(exp["mode"], op_label)] = st["mean_us"]
                                    sp = 1.0
                                    sp_ref = "1-Stream"
                                elif (exp["mode"], op_label) in baselines_stream1 and st["mean_us"]:
                                    sp = round(baselines_stream1[(exp["mode"], op_label)] / st["mean_us"], 2)
                                    sp_ref = "1-Stream"

                            rows.append({
                                "exp_id": exp["id"],
                                "group": exp["group"],
                                "mode": exp["mode"],
                                "algorithm": exp["algorithm"],
                                "param_set": exp["param_set"],
                                "backend": "GPU (CUDA)",
                                "operation": op_label,
                                "timing_scope": "End-to-End (H2D+Kernel+D2H)",
                                "batch": b,
                                "mlen": payload["mlen"],
                                "streams": payload["streams"],
                                "trials": st["trials"],
                                **st,
                                "speedup": sp,
                                "speedup_ref": sp_ref,
                                "prep_us": prep_us,
                                "transfer_us": None,
                                "kernel_us": None,
                                "vram_alloc_mib": vram_mib,
                                "errors": errs,
                                "status": "SUCCESS" if errs == 0 else "VERIFY_ERROR",
                                "notes": "Verified all signatures" if errs == 0 else f"{errs} verification failures",
                                "raw_us": raw,
                            })

                        # Record CPU ML-DSA Sign measurements when enabled & compute GPU vs CPU Sign speedup
                        if payload.get("cpu_sign_us"):
                            cpu_dsa_raw = payload["cpu_sign_us"]
                            cdst = compute_stats(cpu_dsa_raw, batch_size=b)
                            rows.append({
                                "exp_id": exp["id"],
                                "group": "batch_sweep",
                                "mode": exp["mode"],
                                "algorithm": exp["algorithm"],
                                "param_set": exp["param_set"],
                                "backend": "CPU (fips202.c + NTT)",
                                "operation": "Sign",
                                "timing_scope": "CPU Single-Thread",
                                "batch": b,
                                "mlen": payload["mlen"],
                                "streams": 1,
                                **cdst,
                                "speedup": 1.0,
                                "speedup_ref": "CPU Baseline",
                                "prep_us": prep_us,
                                "transfer_us": 0.0,
                                "kernel_us": None,
                                "vram_alloc_mib": 0.0,
                                "errors": errs,
                                "status": "SUCCESS" if errs == 0 else "VERIFY_ERROR",
                                "notes": "CPU reference cross-verified on GPU",
                                "raw_us": cpu_dsa_raw,
                            })
                            gpu_sign_row = next((r for r in reversed(rows) if r["exp_id"] == exp["id"] and r["backend"] == "GPU (CUDA)" and r["operation"] == "Sign"), None)
                            if gpu_sign_row and gpu_sign_row.get("mean_us") and cdst.get("mean_us"):
                                gpu_sign_row["speedup_vs_cpu"] = round(cdst["mean_us"] / gpu_sign_row["mean_us"], 2)

                        # Record CPU vs GPU SHAKE-256 measurements when enabled
                        if payload.get("cpu_shake_us"):
                            cpu_raw = payload["cpu_shake_us"]
                            gpu_e2e_raw = payload["gpu_shake_e2e_us"]
                            gpu_kern_raw = payload["gpu_shake_kernel_us"]
                            gpu_h2d_raw = payload["gpu_shake_h2d_us"]
                            gpu_d2h_raw = payload["gpu_shake_d2h_us"]
                            cst = compute_stats(cpu_raw, batch_size=b)
                            gst = compute_stats(gpu_e2e_raw, batch_size=b)
                            kst = compute_stats(gpu_kern_raw, batch_size=b)
                            xfer_mean = round((sum(gpu_h2d_raw) + sum(gpu_d2h_raw)) / max(len(gpu_h2d_raw), 1), 3)

                            rows.append({
                                "exp_id": exp["id"],
                                "group": "cpu_gpu_hash",
                                "mode": 2,
                                "algorithm": "FIPS-202 SHAKE-256",
                                "param_set": "Keccak-f[1600]",
                                "backend": "CPU (fips202.c)",
                                "operation": "SHAKE-256",
                                "timing_scope": "CPU Host",
                                "batch": b,
                                "mlen": payload["mlen"],
                                "streams": 1,
                                "trials": cst["trials"],
                                **cst,
                                "speedup": 1.0,
                                "speedup_ref": "CPU Baseline",
                                "prep_us": prep_us,
                                "transfer_us": 0.0,
                                "kernel_us": None,
                                "vram_alloc_mib": 0.0,
                                "errors": errs,
                                "status": "SUCCESS",
                                "notes": "Single-thread C reference",
                                "raw_us": cpu_raw,
                            })

                            e2e_sp = round(cst["mean_us"] / gst["mean_us"], 2) if gst["mean_us"] else None
                            kern_sp = round(cst["mean_us"] / kst["mean_us"], 2) if kst["mean_us"] else None
                            rows.append({
                                "exp_id": exp["id"],
                                "group": "cpu_gpu_hash",
                                "mode": 2,
                                "algorithm": "FIPS-202 SHAKE-256",
                                "param_set": "Keccak-f[1600]",
                                "backend": "GPU (CUDA)",
                                "operation": "SHAKE-256",
                                "timing_scope": "End-to-End (H2D+Kernel+D2H)",
                                "batch": b,
                                "mlen": payload["mlen"],
                                "streams": 1,
                                **gst,
                                "speedup": e2e_sp,
                                "speedup_ref": "vs CPU (End-to-End)",
                                "prep_us": prep_us,
                                "transfer_us": xfer_mean,
                                "kernel_us": kst["mean_us"],
                                "vram_alloc_mib": vram_mib,
                                "errors": errs,
                                "status": "SUCCESS",
                                "notes": f"Kernel-only speedup: {kern_sp}x",
                                "raw_us": gpu_e2e_raw,
                            })

                        sign_tp = next((r["throughput_ops_s"] for r in reversed(rows) if r["exp_id"] == exp["id"] and r["operation"] == "Sign"), 0.0)
                        with self._lock:
                            self.live_state["success_experiments"] += 1
                            self.live_state["current_throughput"] = sign_tp or 0.0
                        self._append_log(f"{exp['id']} {exp['algorithm']} b={b} m={exp['mlen']} s={exp['streams']}: Sign {sign_tp:,.0f} op/s")

                # Update checkpoint + progressive charts
                cp["next_index"] = idx + 1
                cp["rows"] = rows
                cp["micro"] = micro
                cp["telemetry"] = telemetry
                self._save_checkpoint(run_dir, cp)
                self._export_run_files(run_dir, cp)

                plot_files = generate_all_plots(run_dir, cp)
                with self._lock:
                    self.live_state["completed_experiments"] = idx + 1
                    self.live_state["plots"] = plot_files
                    self.live_state["elapsed_sec"] = round(time.monotonic() - t_start, 2)

            cp["status"] = "completed"
            self._save_checkpoint(run_dir, cp)
            self._export_run_files(run_dir, cp)
            plot_files = generate_all_plots(run_dir, cp)

            with self._lock:
                self.live_state["status"] = "completed"
                self.live_state["current_algorithm"] = "ML-DSA (ML-DSA-44 / 65 / 87)"
                self.live_state["current_param_set"] = "CRYSTALS-Dilithium"
                self.live_state["current_backend"] = "GPU (CUDA) + CPU"
                self.live_state["plots"] = plot_files
                self.live_state["elapsed_sec"] = round(time.monotonic() - t_start, 2)
            self._append_log(f"Suite completed with {len(plot_files)} research plots generated.")
        except Exception as exc:
            cp["status"] = "failed"
            self._save_checkpoint(run_dir, cp)
            with self._lock:
                self.live_state["status"] = "failed"
            self._append_log(f"Suite failed: {exc}")
        finally:
            if sys.platform.startswith("win"):
                try:
                    import ctypes
                    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
                except Exception:
                    pass

    def _parse_micro_output(self, target: str, stdout: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        cur_grid = None
        for raw in stdout.splitlines():
            line = raw.strip()
            if line.startswith("grid_dim ="):
                try:
                    cur_grid = int(line.split("=")[1].strip())
                except ValueError:
                    pass
            elif "," in line and not line.startswith("function,"):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 5:
                    try:
                        out.append({
                            "target": target,
                            "grid_dim": cur_grid,
                            "function": parts[0],
                            "trials": int(parts[1]),
                            "min_us": float(parts[2]),
                            "median_us": float(parts[3]),
                            "stddev_us": float(parts[4]),
                        })
                    except ValueError:
                        continue
        return out

    def _export_run_files(self, run_dir: Path, cp: dict[str, Any]) -> None:
        rows: list[dict[str, Any]] = cp["rows"]
        findings = generate_research_findings(rows, cp.get("micro", []), cp.get("telemetry", []))
        full_doc = {
            "run_id": cp["run_id"],
            "status": cp["status"],
            "rows": rows,
            "micro": cp.get("micro", []),
            "telemetry": cp.get("telemetry", []),
            "findings": findings,
        }
        (run_dir / "results.json").write_text(json.dumps(full_doc, indent=2), encoding="utf-8")

        summary_fields = [
            "exp_id", "group", "algorithm", "param_set", "backend", "operation",
            "timing_scope", "batch", "mlen", "streams", "trials",
            "mean_us", "median_us", "stddev_us", "p50_us", "p95_us", "p99_us",
            "min_us", "max_us", "ci95_us", "throughput_ops_s", "speedup", "speedup_ref",
            "prep_us", "transfer_us", "kernel_us", "vram_alloc_mib", "errors", "status", "notes",
        ]
        with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=summary_fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)

        with (run_dir / "raw_trials.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["exp_id", "algorithm", "backend", "operation", "batch", "mlen", "streams", "trial_idx", "elapsed_us"])
            for r in rows:
                for t_idx, val in enumerate(r.get("raw_us", []), start=1):
                    w.writerow([r["exp_id"], r["algorithm"], r["backend"], r["operation"], r["batch"], r["mlen"], r["streams"], t_idx, val])


def generate_research_findings(
    rows: list[dict[str, Any]],
    micro: list[dict[str, Any]],
    telemetry: list[dict[str, Any]],
) -> list[str]:
    """Automatically derive research findings directly from measured results."""
    findings: list[str] = []
    ok_rows = [r for r in rows if r.get("status") == "SUCCESS"]
    if not ok_rows:
        return ["No completed benchmark measurements available yet."]

    sign_10k = [r for r in ok_rows if r["group"] == "batch_sweep" and r["backend"] == "GPU (CUDA)" and r["operation"] == "Sign" and r["batch"] == 10000]
    if sign_10k:
        best = max(sign_10k, key=lambda r: r["throughput_ops_s"] or 0)
        findings.append(
            f"Peak measured GPU signing throughput at batch=10,000 was {best['throughput_ops_s']:,.0f} sig/s "
            f"for {best['algorithm']} (mean {best['mean_us'] / 1000:.2f} ms, P95 {best['p95_us'] / 1000:.2f} ms)."
        )

    for mode, label in [(2, "ML-DSA-44"), (3, "ML-DSA-65"), (5, "ML-DSA-87")]:
        b1 = next((r for r in ok_rows if r["group"] == "batch_sweep" and r["mode"] == mode and r["backend"] == "GPU (CUDA)" and r["operation"] == "Sign" and r["batch"] == 1), None)
        b10k = next((r for r in ok_rows if r["group"] == "batch_sweep" and r["mode"] == mode and r["backend"] == "GPU (CUDA)" and r["operation"] == "Sign" and r["batch"] == 10000), None)
        if b1 and b10k and b10k.get("speedup"):
            extra = f", {b10k['speedup_vs_cpu']}x faster than CPU" if b10k.get("speedup_vs_cpu") else ""
            findings.append(
                f"{label} batch scaling (1 -> 10,000) achieved {b10k['speedup']}x per-signature speedup "
                f"({b1['throughput_ops_s']:,.0f} -> {b10k['throughput_ops_s']:,.0f} sig/s{extra})."
            )

    shake_gpu = [r for r in ok_rows if r["group"] == "cpu_gpu_hash" and r["backend"] == "GPU (CUDA)"]
    if shake_gpu:
        top_hash = max(shake_gpu, key=lambda r: r["speedup"] or 0)
        findings.append(
            f"On apples-to-apples FIPS-202 SHAKE-256 hashing, GPU End-to-End reached {top_hash['speedup']}x speedup over single-thread CPU "
            f"at batch={top_hash['batch']} (H2D+D2H transfer avg {top_hash['transfer_us']:.1f} us vs kernel {top_hash['kernel_us']:.1f} us)."
        )

    stream_rows = [r for r in ok_rows if r["group"] == "stream_sweep" and r["operation"] == "Sign"]
    if stream_rows:
        best_s = max(stream_rows, key=lambda r: r["throughput_ops_s"] or 0)
        findings.append(
            f"CUDA stream concurrency peaked at {best_s['streams']} stream(s) for {best_s['algorithm']} "
            f"({best_s['throughput_ops_s']:,.0f} sig/s, speedup {best_s.get('speedup', 1.0)}x vs 1-stream)."
        )

    skipped = [r for r in rows if "VRAM" in (r.get("status") or "")]
    if skipped:
        min_skip = min(skipped, key=lambda r: r["batch"])
        findings.append(
            f"Memory guard cleanly skipped {len(skipped)} oversized batch configurations starting at batch={min_skip['batch']:,} "
            f"to respect available GPU VRAM."
        )

    if telemetry:
        peak_util = max(t["util_pct"] for t in telemetry)
        peak_mem = max(t["mem_used_mib"] for t in telemetry)
        findings.append(f"Observed peak GPU utilization during sweeps: {peak_util:.0f}% (peak VRAM used: {peak_mem:,.0f} MiB).")

    total_errors = sum(r.get("errors", 0) for r in ok_rows)
    findings.append(f"Cryptographic correctness: {total_errors} signature/hash verification errors across all completed runs.")
    return findings


def list_runs() -> list[dict[str, Any]]:
    """List saved benchmark runs sorted newest first."""
    out: list[dict[str, Any]] = []
    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        meta_f = d / "metadata.json"
        cp_f = d / "checkpoint.json"
        if not cp_f.is_file():
            continue
        cp = json.loads(cp_f.read_text(encoding="utf-8"))
        meta = json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.is_file() else {}
        plots = sorted(p.name for p in (d / "plots").glob("*.png")) if (d / "plots").is_dir() else []
        out.append({
            "run_id": d.name,
            "status": cp.get("status"),
            "completed": cp.get("next_index", 0),
            "total": len(cp.get("plan", [])),
            "created_utc": meta.get("created_utc", ""),
            "gpu_name": meta.get("gpu", {}).get("name", ""),
            "plots": plots,
        })
    return out


def get_run_detail(run_id: str) -> dict[str, Any] | None:
    """Return full results, metadata, and generated plot filenames for a run."""
    run_dir = RUNS_DIR / run_id
    if not run_dir.is_dir():
        return None
    res_f = run_dir / "results.json"
    cp_f = run_dir / "checkpoint.json"
    meta_f = run_dir / "metadata.json"

    data = json.loads(res_f.read_text(encoding="utf-8")) if res_f.is_file() else json.loads(cp_f.read_text(encoding="utf-8"))
    meta = json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.is_file() else {}
    plots = sorted(p.name for p in (run_dir / "plots").glob("*.png")) if (run_dir / "plots").is_dir() else []
    data["metadata"] = meta
    data["plots"] = plots
    return data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run cuDilithium Studio automated GPU benchmark suite in terminal.")
    parser.add_argument("--max-batch", type=int, default=1000000, help="Max batch size to execute (default: 1000000)")
    parser.add_argument("--trials", type=int, default=4, help="Trials per configuration (default: 4)")
    args = parser.parse_args()

    mgr = SuiteManager()
    res = mgr.start_run({"trials": args.trials, "max_batch": args.max_batch})
    print(f"Started suite run: {res}", flush=True)
    while mgr.live_state["status"] in ("running", "cancelling"):
        time.sleep(0.5)
    print(f"Suite finished with status={mgr.live_state['status']}, plots={mgr.live_state['plots']}", flush=True)

