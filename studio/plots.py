"""Publication-style matplotlib PNG chart generator for cuDilithium Studio.

Uses solid white backgrounds, crisp black axis spines, light dashed gridlines,
and vibrant solid colors matching the reference scientific plot design.
All charts are derived strictly from measured experiment records.

Generates:
- 01_batch_size_vs_time.png (CPU & GPU lines for ML-DSA-44, ML-DSA-65, ML-DSA-87)
- 02_algorithm_vs_time.png
- 03_batch_size_vs_throughput.png
- 04_gpu_speedup_vs_batch.png
- 06_streams_vs_throughput.png
- 07_vram_vs_batch_size.png
- 11_kernel_execution_breakdown.png
- 12_scalability_efficiency.png
(Charts 5, 8, 9, and 10 are intentionally excluded.)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

STUDIO_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(STUDIO_DIR / ".mplcache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Palette matching the reference screenshots: solid Red, Amber, Blue, Green, Slate
PALETTE = {
    "ML-DSA-44": "#d94e4e",
    "ML-DSA-65": "#e5a922",
    "ML-DSA-87": "#2b7bba",
    "Keypair": "#2b7bba",
    "Sign": "#d94e4e",
    "Verify": "#38a148",
    "CPU": "#4b5563",
    "GPU_E2E": "#2b7bba",
    "GPU_KERNEL": "#38a148",
    "TRANSFER": "#e5a922",
}

MARKERS = {
    "ML-DSA-44": "o",
    "ML-DSA-65": "s",
    "ML-DSA-87": "^",
    "CPU": "D",
    "GPU_E2E": "o",
    "GPU_KERNEL": "^",
}


def _fmt_batch(b: int) -> str:
    if b >= 1_000_000:
        return f"{b // 1_000_000}M"
    if b >= 1_000:
        return f"{b // 1_000}K"
    return str(b)


def _apply_pub_style(ax: plt.Axes) -> None:
    ax.set_facecolor("#ffffff")
    ax.grid(True, linestyle="--", linewidth=0.6, color="#d1d5db", alpha=0.85, zorder=0)
    for spine in ax.spines.values():
        spine.set_color("#1f2937")
        spine.set_linewidth(0.85)
    ax.tick_params(colors="#111827", labelsize=8)


def _save_fig(fig: plt.Figure, out_path: Path) -> str:
    try:
        fig.tight_layout(pad=1.1)
    except Exception:
        pass
    fig.savefig(out_path, dpi=150, facecolor="#ffffff", edgecolor="none", bbox_inches="tight")
    plt.close(fig)
    return out_path.name


def generate_all_plots(run_dir: Path, cp: dict[str, Any]) -> list[str]:
    """Generate research PNGs from actual measured rows (excluding 5, 8, 9, 10)."""
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Remove excluded charts if present from prior generations
    for removed in [
        "05_mlen_vs_signing_latency.png",
        "08_resource_utilization_timeline.png",
        "09_signing_latency_distribution.png",
        "10_algorithm_mean_median_comparison.png",
    ]:
        p = plots_dir / removed
        if p.is_file():
            p.unlink()

    rows = [r for r in cp.get("rows", []) if r.get("status") == "SUCCESS"]
    micro = cp.get("micro", [])
    generated: list[str] = []

    if not rows and not micro:
        return generated

    # Partition GPU & CPU Sign rows
    sign_gpu = {
        m: sorted([r for r in rows if r["group"] == "batch_sweep" and r["backend"] == "GPU (CUDA)" and r["mode"] == m and r["operation"] == "Sign"], key=lambda r: r["batch"])
        for m in (2, 3, 5)
    }
    sign_cpu = {
        m: sorted([r for r in rows if r["group"] == "batch_sweep" and "CPU" in r["backend"] and r["mode"] == m and r["operation"] == "Sign"], key=lambda r: r["batch"])
        for m in (2, 3, 5)
    }
    cpu_hash = sorted([r for r in rows if r["group"] == "cpu_gpu_hash" and "CPU" in r["backend"]], key=lambda r: r["batch"])
    gpu_hash = sorted([r for r in rows if r["group"] == "cpu_gpu_hash" and "GPU" in r["backend"]], key=lambda r: r["batch"])

    # 1. Batch Size vs Execution Time (CPU & GPU ML-DSA-44 / 65 / 87 Comparison)
    if any(sign_gpu.values()) or any(sign_cpu.values()):
        fig, ax = plt.subplots(figsize=(6.4, 4.4), facecolor="#ffffff")
        _apply_pub_style(ax)

        for mode, algo in [(2, "ML-DSA-44"), (3, "ML-DSA-65"), (5, "ML-DSA-87")]:
            c_grp = sign_cpu[mode]
            if c_grp:
                xs = [r["batch"] for r in c_grp]
                ys = [r["mean_us"] / 1000.0 for r in c_grp]
                es = [r["stddev_us"] / 1000.0 for r in c_grp]
                ax.errorbar(
                    xs, ys, yerr=es,
                    marker=MARKERS[algo], linestyle="--", color=PALETTE[algo],
                    markerfacecolor="#ffffff", markeredgewidth=1.4,
                    linewidth=1.5, markersize=5.0, capsize=3, alpha=0.9,
                    label=f"CPU {algo} Sign", zorder=3,
                )

            g_grp = sign_gpu[mode]
            if g_grp:
                xs = [r["batch"] for r in g_grp]
                ys = [r["mean_us"] / 1000.0 for r in g_grp]
                es = [r["stddev_us"] / 1000.0 for r in g_grp]
                ax.errorbar(
                    xs, ys, yerr=es,
                    marker=MARKERS[algo], linestyle="-", color=PALETTE[algo],
                    linewidth=1.8, markersize=5.0, capsize=3,
                    label=f"GPU {algo} Sign (E2E)", zorder=4,
                )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title("1. Batch Size vs Execution Time — CPU vs GPU ML-DSA (Log Scale)", fontsize=9.8, fontweight="bold", color="#111827")
        ax.set_xlabel("Batch Size (log scale)", fontsize=8.5, color="#111827")
        ax.set_ylabel("Mean Signing Time (ms, log — lower is better)", fontsize=8.5, color="#111827")
        ax.legend(fontsize=7.1, loc="upper left", ncol=2, frameon=True, facecolor="#ffffff", edgecolor="#d1d5db")
        generated.append(_save_fig(fig, plots_dir / "01_batch_size_vs_time.png"))

    # 2. Algorithm vs Execution Time (Grouped Bars by Operation)
    batch_candidates = [r["batch"] for r in rows if r["group"] == "batch_sweep" and r["backend"] == "GPU (CUDA)" and r["operation"] == "Sign"]
    if batch_candidates:
        target_b = max(batch_candidates)
        algos = ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"]
        ops = ["Keypair", "Sign", "Verify"]
        fig, ax = plt.subplots(figsize=(6.2, 4.2), facecolor="#ffffff")
        _apply_pub_style(ax)
        x = np.arange(len(ops))
        width = 0.24
        plotted = False
        max_top = 0.0
        bar_labels = []
        for i, algo in enumerate(algos):
            vals, errs = [], []
            for op in ops:
                match = next((r for r in rows if r["group"] == "batch_sweep" and r["backend"] == "GPU (CUDA)" and r["algorithm"] == algo and r["operation"] == op and r["batch"] == target_b), None)
                vals.append((match["mean_us"] / 1000.0) if match else 0.0)
                errs.append((match["stddev_us"] / 1000.0) if match else 0.0)
            if any(v > 0 for v in vals):
                plotted = True
                bars = ax.bar(x + (i - 1) * width, vals, width, yerr=errs, capsize=2.5, color=PALETTE[algo], label=algo, zorder=3, error_kw={"elinewidth": 0.9, "ecolor": "#1f2937"})
                for bar, v, e in zip(bars, vals, errs):
                    if v > 0:
                        top = v + e
                        if top > max_top:
                            max_top = top
                        bar_labels.append((bar.get_x() + bar.get_width() / 2, top, f"{v:.1f}"))
        if plotted:
            for bx, top, txt in bar_labels:
                ax.text(bx, top + max_top * 0.025, txt, ha="center", va="bottom", fontsize=7, color="#111827")
            ax.set_ylim(0, max_top * 1.16)
            ax.set_xticks(x)
            ax.set_xticklabels(ops, fontsize=8.5)
            ax.set_title(f"2. Algorithm vs Execution Time (GPU Batch = {target_b:,})", fontsize=10, fontweight="bold", color="#111827")
            ax.set_xlabel("Dilithium Operation", fontsize=8.5)
            ax.set_ylabel("Mean Execution Time (ms — lower is better)", fontsize=8.5)
            ax.legend(fontsize=7.5, loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#d1d5db")
            generated.append(_save_fig(fig, plots_dir / "02_algorithm_vs_time.png"))
        else:
            plt.close(fig)

    # 3. Batch Size vs Throughput (Signatures/sec)
    if any(sign_gpu.values()):
        fig, ax = plt.subplots(figsize=(6.2, 4.2), facecolor="#ffffff")
        _apply_pub_style(ax)
        for mode, algo in [(2, "ML-DSA-44"), (3, "ML-DSA-65"), (5, "ML-DSA-87")]:
            grp = sign_gpu[mode]
            if grp:
                xs = [r["batch"] for r in grp]
                ys = [r["throughput_ops_s"] / 1000.0 for r in grp]
                ax.plot(xs, ys, marker=MARKERS[algo], color=PALETTE[algo], linewidth=1.8, markersize=5, label=f"{algo} GPU Sign", zorder=4)
        ax.set_xscale("log")
        ax.set_title("3. Batch Size vs Signing Throughput", fontsize=10, fontweight="bold", color="#111827")
        ax.set_xlabel("Batch Size (log scale)", fontsize=8.5)
        ax.set_ylabel("Throughput (k sig/s — higher is better)", fontsize=8.5)
        ax.legend(fontsize=7.5, loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#d1d5db")
        generated.append(_save_fig(fig, plots_dir / "03_batch_size_vs_throughput.png"))

    # 4. GPU Speedup vs Batch Size (CPU vs GPU ML-DSA Sign when available, else SHAKE-256)
    has_cpu_dsa = any(sign_cpu.values())
    if has_cpu_dsa:
        batches_common = sorted({r["batch"] for grp in sign_cpu.values() for r in grp})
        fig, ax = plt.subplots(figsize=(6.4, 4.3), facecolor="#ffffff")
        _apply_pub_style(ax)
        xs = np.arange(len(batches_common))
        w = 0.25
        max_sp = 1.0
        sp_labels = []
        for idx_m, (mode, algo) in enumerate([(2, "ML-DSA-44"), (3, "ML-DSA-65"), (5, "ML-DSA-87")]):
            cpu_map = {r["batch"]: r["mean_us"] for r in sign_cpu[mode]}
            gpu_map = {r["batch"]: r["mean_us"] for r in sign_gpu[mode]}
            sps = []
            for b in batches_common:
                sp = round(cpu_map[b] / gpu_map[b], 2) if (b in cpu_map and b in gpu_map and gpu_map[b] > 0) else 0.0
                sps.append(sp)
                if sp > max_sp:
                    max_sp = sp
            bars = ax.bar(xs + (idx_m - 1) * w, sps, w, color=PALETTE[algo], label=f"{algo} GPU vs CPU", zorder=3)
            for bar, v in zip(bars, sps):
                if v > 0:
                    sp_labels.append((bar.get_x() + bar.get_width() / 2, v))
        for bx, v in sp_labels:
            ax.text(bx, v + max_sp * 0.02, f"{v:.1f}x", ha="center", va="bottom", fontsize=6.8, color="#111827")
        ax.axhline(1.0, linestyle="--", linewidth=1.0, color="#111827", label="CPU Baseline (1.0x)", zorder=2)
        ax.set_ylim(0, max_sp * 1.16)
        ax.set_xticks(xs)
        ax.set_xticklabels([_fmt_batch(b) for b in batches_common], fontsize=8.5)
        ax.set_title("4. GPU Speedup vs Batch Size (ML-DSA Signing vs CPU)", fontsize=10, fontweight="bold", color="#111827")
        ax.set_xlabel("Batch Size", fontsize=8.5)
        ax.set_ylabel("Speedup vs CPU (x — higher is better)", fontsize=8.5)
        ax.legend(fontsize=7.2, loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#d1d5db")
        generated.append(_save_fig(fig, plots_dir / "04_gpu_speedup_vs_batch.png"))
    elif gpu_hash:
        fig, ax = plt.subplots(figsize=(6.2, 4.2), facecolor="#ffffff")
        _apply_pub_style(ax)
        xs = np.arange(len(gpu_hash))
        labels = [_fmt_batch(r["batch"]) for r in gpu_hash]
        e2e_sp = [r["speedup"] or 0.0 for r in gpu_hash]
        kern_sp = [round(c["mean_us"] / r["kernel_us"], 2) if r.get("kernel_us") else 0.0 for r, c in zip(gpu_hash, cpu_hash)]
        w = 0.34
        b1 = ax.bar(xs - w / 2, e2e_sp, w, color=PALETTE["GPU_E2E"], label="GPU End-to-End vs CPU", zorder=3)
        b2 = ax.bar(xs + w / 2, kern_sp, w, color=PALETTE["GPU_KERNEL"], label="GPU Kernel-Only vs CPU", zorder=3)
        ax.axhline(1.0, linestyle="--", linewidth=1.0, color="#111827", label="CPU Baseline (1.0x)", zorder=2)
        for bar, v in list(zip(b1, e2e_sp)) + list(zip(b2, kern_sp)):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.1f}x", ha="center", va="bottom", fontsize=7, color="#111827")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title("4. GPU Speedup vs Batch Size (FIPS-202 SHAKE-256 vs CPU)", fontsize=10, fontweight="bold", color="#111827")
        ax.set_xlabel("Batch Size", fontsize=8.5)
        ax.set_ylabel("Speedup vs CPU (x — higher is better)", fontsize=8.5)
        ax.legend(fontsize=7.2, loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#d1d5db")
        generated.append(_save_fig(fig, plots_dir / "04_gpu_speedup_vs_batch.png"))

    # 6. CUDA Streams vs Throughput
    st_rows = [r for r in rows if r["group"] == "stream_sweep" and r["operation"] == "Sign"]
    if st_rows:
        fig, ax = plt.subplots(figsize=(6.2, 4.2), facecolor="#ffffff")
        _apply_pub_style(ax)
        for algo in ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"]:
            grp = sorted([r for r in st_rows if r["algorithm"] == algo], key=lambda r: r["streams"])
            if grp:
                xs = [r["streams"] for r in grp]
                ys = [r["throughput_ops_s"] / 1000.0 for r in grp]
                ax.plot(xs, ys, marker=MARKERS[algo], color=PALETTE[algo], linewidth=1.8, markersize=5, label=algo, zorder=4)
        ax.set_title("6. CUDA Streams vs Signing Throughput (Batch = 10,000)", fontsize=10, fontweight="bold", color="#111827")
        ax.set_xlabel("Number of CUDA Streams", fontsize=8.5)
        ax.set_ylabel("Throughput (k sig/s — higher is better)", fontsize=8.5)
        ax.legend(fontsize=7.5, loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#d1d5db")
        generated.append(_save_fig(fig, plots_dir / "06_streams_vs_throughput.png"))

    # 7. GPU Memory Consumption vs Batch Size
    if any(sign_gpu.values()):
        fig, ax = plt.subplots(figsize=(6.2, 4.2), facecolor="#ffffff")
        _apply_pub_style(ax)
        for mode, algo in [(2, "ML-DSA-44"), (3, "ML-DSA-65"), (5, "ML-DSA-87")]:
            grp = sign_gpu[mode]
            if grp:
                xs = [r["batch"] for r in grp]
                ys = [r["vram_alloc_mib"] or 0.0 for r in grp]
                ax.plot(xs, ys, marker=MARKERS[algo], color=PALETTE[algo], linewidth=1.8, markersize=5, label=algo, zorder=4)
        ax.set_xscale("log")
        ax.set_title("7. GPU Memory Pool Allocation vs Batch Size", fontsize=10, fontweight="bold", color="#111827")
        ax.set_xlabel("Batch Size (log scale)", fontsize=8.5)
        ax.set_ylabel("Allocated GPU VRAM (MiB)", fontsize=8.5)
        ax.legend(fontsize=7.5, loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#d1d5db")
        generated.append(_save_fig(fig, plots_dir / "07_vram_vs_batch_size.png"))

    # 11. Kernel & Transfer Breakdown (Measured cudaEvent timings)
    if gpu_hash or micro:
        has_both = bool(gpu_hash) and bool(micro)
        fig, axes = plt.subplots(1, 2 if has_both else 1, figsize=(6.8 if has_both else 6.2, 4.2), facecolor="#ffffff")
        ax_list = list(axes) if has_both else [axes]
        for ax in ax_list:
            _apply_pub_style(ax)

        idx_ax = 0
        if gpu_hash:
            ax = ax_list[idx_ax]
            idx_ax += 1
            xs = np.arange(len(gpu_hash))
            labels = [_fmt_batch(r["batch"]) for r in gpu_hash]
            kern = [r["kernel_us"] or 0.0 for r in gpu_hash]
            xfer = [r["transfer_us"] or 0.0 for r in gpu_hash]
            ax.bar(xs, kern, 0.48, color=PALETTE["GPU_KERNEL"], label="Kernel (cudaEvent)", zorder=3)
            ax.bar(xs, xfer, 0.48, bottom=kern, color=PALETTE["TRANSFER"], label="PCIe H2D+D2H", zorder=3)
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, fontsize=7.5)
            ax.set_ylabel("Time (us — lower is better)", fontsize=8)
            ax.set_title("11a. SHAKE-256 Kernel vs Transfer", fontsize=9, fontweight="bold", color="#111827")
            ax.legend(fontsize=7, loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#d1d5db")

        if micro:
            ax = ax_list[idx_ax]
            wanted = [
                ("bench_ntt_radix2", 10000, "ntt radix2 opt 5", "NTT R2"),
                ("bench_ntt_radix2", 10000, "intt radix2 opt 5", "INTT R2"),
                ("bench_ntt_radix8", None, "ntt radix8", "NTT R8"),
                ("bench_ntt_radix8", None, "intt radix8", "INTT R8"),
                ("bench_rej_sampling", None, "our rej sampling", "RejSamp"),
            ]
            m_labels, m_vals, m_cols = [], [], []
            colors_cycle = [PALETTE["ML-DSA-87"], PALETTE["ML-DSA-44"], PALETTE["ML-DSA-65"], PALETTE["GPU_KERNEL"], PALETTE["CPU"]]
            for i_w, (tgt, gdim, fn, short_lbl) in enumerate(wanted):
                hit = next((m for m in micro if m["target"] == tgt and m["function"] == fn and (gdim is None or m.get("grid_dim") == gdim)), None)
                if hit:
                    m_labels.append(short_lbl)
                    m_vals.append(hit["median_us"])
                    m_cols.append(colors_cycle[i_w % len(colors_cycle)])
            if m_vals:
                xs = np.arange(len(m_vals))
                bars = ax.bar(xs, m_vals, 0.52, color=m_cols, zorder=3)
                for bar, v in zip(bars, m_vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, v * 1.03, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color="#111827")
                ax.set_xticks(xs)
                ax.set_xticklabels(m_labels, fontsize=7.5)
                ax.set_ylabel("Kernel Median (us, log)", fontsize=8)
                ax.set_yscale("log")
                ax.set_title("11b. CUDA Kernel Microbenchmarks", fontsize=9, fontweight="bold", color="#111827")

        generated.append(_save_fig(fig, plots_dir / "11_kernel_execution_breakdown.png"))

    # 12. Scalability & Efficiency Analysis (Batch Scaling Speedup)
    if any(sign_gpu.values()):
        fig, ax = plt.subplots(figsize=(6.2, 4.2), facecolor="#ffffff")
        _apply_pub_style(ax)
        for mode, algo in [(2, "ML-DSA-44"), (3, "ML-DSA-65"), (5, "ML-DSA-87")]:
            valid = [r for r in sign_gpu[mode] if r.get("speedup")]
            if valid:
                xs = [r["batch"] for r in valid]
                ys = [r["speedup"] for r in valid]
                ax.plot(xs, ys, marker=MARKERS[algo], color=PALETTE[algo], linewidth=1.8, markersize=5, label=f"{algo} Batch Speedup", zorder=4)
        ax.axhline(1.0, linestyle="--", linewidth=1.0, color="#4b5563", label="Single-Signature Baseline (1.0x)", zorder=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title("12. Scalability Analysis: Per-Signature Batch Speedup", fontsize=10, fontweight="bold", color="#111827")
        ax.set_xlabel("Batch Size (log scale)", fontsize=8.5)
        ax.set_ylabel("Batching Speedup vs Batch=1 (x — higher is better)", fontsize=8.5)
        ax.legend(fontsize=7.2, loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#d1d5db")
        generated.append(_save_fig(fig, plots_dir / "12_scalability_efficiency.png"))

    return generated
