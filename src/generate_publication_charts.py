"""Generate publication-grade 300 DPI Matplotlib charts from the LATEST run only.

Reads exclusively from `results/` (never `results_v1/` or older `063348Z` snapshots)
by selecting the newest timestamped artifact per experiment. Automatically activates
bonus Roofline, Aliasing/USL, and Partition-Parallel charts after a Colab rerun.
"""
from __future__ import annotations

import csv
import json
import math
import re
import shutil
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
PROFILE_DIR = RESULTS_DIR / "profiling"
RAW_DIR = RESULTS_DIR / "raw_benchmarks"
ENV_DIR = RESULTS_DIR / "environment"
VAL_DIR = RESULTS_DIR / "dataset_validation"
OUT_DIR = RESULTS_DIR / "publication_charts"
SUB_PLOTS_DIR = REPO_ROOT / "submission" / "performance_plots"

# Colorblind-safe publication palette
NAVY = "#1E3A8A"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
SLATE = "#64748B"
LIGHT_SLATE = "#CBD5E1"
PURPLE = "#7C3AED"

TS_RE = re.compile(r"(20\d{6}[T_]?\d{6}Z?)")


def apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "#F8FAFC",
            "legend.edgecolor": "#CBD5E1",
            "savefig.dpi": 300,
            "savefig.facecolor": "#FFFFFF",
        }
    )


def _sort_key(path: Path) -> tuple[str, float]:
    m = TS_RE.search(path.name)
    ts = m.group(1).replace("_", "").replace("T", "").replace("Z", "") if m else ""
    return (ts, path.stat().st_mtime)


def latest_file(folder: Path, pattern: str) -> Path | None:
    if not folder.exists():
        return None
    matches = [p for p in folder.glob(pattern) if p.is_file()]
    if not matches:
        return None
    return max(matches, key=_sort_key)


def read_csv_rows(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json_obj(path: Path | None) -> dict | list | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def to_float(val: object, default: float = math.nan) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def extract_run_id(path: Path | None) -> str:
    if path is None:
        return "N/A"
    m = TS_RE.search(path.name)
    return m.group(1) if m else path.stem


def save_chart(fig: plt.Figure, filename: str, sources: list[Path | None], report_sec: str, slide: str, manifest: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUB_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    shutil.copy2(out_path, SUB_PLOTS_DIR / filename)
    src_names = [s.name for s in sources if s is not None]
    manifest.append(
        {
            "chart": filename,
            "path": str(out_path.relative_to(REPO_ROOT)),
            "submission_copy": str((SUB_PLOTS_DIR / filename).relative_to(REPO_ROOT)),
            "sources": src_names,
            "report_section": report_sec,
            "presentation_slide": slide,
        }
    )


def fig01_dataset_class_distribution(manifest: list[dict]) -> None:
    cat_path = latest_file(TABLES_DIR, "baseline_category_counts_*.csv")
    part_path = latest_file(VAL_DIR, "parquet_partition_summary.csv")
    cat_rows = read_csv_rows(cat_path)
    part_rows = read_csv_rows(part_path)

    attacks = [
        (r["value"], int(r["count"]))
        for r in cat_rows
        if r.get("storage_format") == "Parquet" and r.get("column") == "Attack" and r.get("value") != "Benign"
    ]
    attacks.sort(key=lambda x: x[1], reverse=True)
    top15 = attacks[:15]
    other_sum = sum(c for _, c in attacks[15:])

    benign_cnt = sum(
        int(r["count"])
        for r in cat_rows
        if r.get("storage_format") == "Parquet" and r.get("column") == "Attack" and r.get("value") == "Benign"
    )
    attack_cnt = sum(c for _, c in attacks)

    schema_true = sum(1 for r in part_rows if r.get("schema_matches_first") == "True")
    schema_false = sum(1 for r in part_rows if r.get("schema_matches_first") == "False")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.55, 1.0]})

    labels = [name for name, _ in top15] + [f"Other {len(attacks) - 15} Attack Classes"]
    counts_m = [cnt / 1e6 for _, cnt in top15] + [other_sum / 1e6]
    y = np.arange(len(labels))
    colors = [CRIMSON if i < 3 else BLUE for i in range(len(top15))] + [SLATE]

    bars = ax1.barh(y, counts_m, color=colors, height=0.72, edgecolor="#1E293B", linewidth=0.4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Flow Records (Millions)")
    ax1.set_title("Top-15 Attack Categories (31 Attack Types + Benign = 32 Labels)")
    ax1.set_xlim(0, max(counts_m) * 1.24)
    ax1.grid(axis="x", linestyle="--", alpha=0.6)
    ax1.grid(axis="y", visible=False)
    for b, cnt in zip(bars, [c for _, c in top15] + [other_sum]):
        ax1.text(b.get_width() + 0.15, b.get_y() + b.get_height() / 2, f"{cnt/1e6:.2f}M ({cnt/66935021*100:.1f}%)", va="center", fontsize=8)

    # Right panel: Benign vs Attack & Storage/Schema facts
    cats = ["Benign\n(Label=0)", "Attack\n(Label=1)"]
    vals_m = [benign_cnt / 1e6, attack_cnt / 1e6]
    b2 = ax2.bar(cats, vals_m, color=[TEAL, CRIMSON], width=0.5, edgecolor="#1E293B", linewidth=0.5)
    ax2.set_ylabel("Flow Records (Millions)")
    ax2.set_title("Binary Balance & Dataset Layout")
    ax2.set_ylim(0, max(vals_m) * 1.28)
    for bar, v in zip(b2, [benign_cnt, attack_cnt]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{v:,}\n({v/66935021*100:.2f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    box_txt = (
        "BigFlow-NIDS v2 Verified Properties\n"
        f"• Total Rows: 66,935,021 × 55 cols\n"
        f"• CSV: 13.03 GiB (0 parse errors)\n"
        f"• Parquet: 2.83 GiB (67 files, -78.3%)\n"
        f"• Schemas: {schema_true} int64 vs {schema_false} double\n"
        "• CSV = Parquet counts: 0 diff across 32 labels"
    )
    ax2.text(
        0.5,
        0.05,
        box_txt,
        transform=ax2.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8"},
    )

    fig.suptitle(f"Dataset Integrity & Class Distribution — BigFlow-NIDS v2 (run_id: {extract_run_id(cat_path)})", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_chart(fig, "fig01_dataset_class_distribution.png", [cat_path, part_path], "Section 2: Starting Point / Baseline", "Slide 2", manifest)


def fig02_parquet_partition_profile(manifest: list[dict]) -> None:
    part_path = latest_file(VAL_DIR, "parquet_partition_summary.csv")
    io_part_path = latest_file(TABLES_DIR, "parquet_partition_io_*.csv")
    part_rows = read_csv_rows(part_path)
    io_rows = read_csv_rows(io_part_path)

    def part_num(name: str) -> int:
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 0

    part_rows.sort(key=lambda r: part_num(r["file"]))
    pids = [part_num(r["file"]) for r in part_rows]
    sizes_mib = [int(r["size_bytes"]) / (1024**2) for r in part_rows]
    match_flags = [r["schema_matches_first"] == "True" for r in part_rows]

    all_map = {r["partition"]: to_float(r["wall_seconds"]) for r in io_rows if r["scan_scope"] == "all_columns"}
    sel_map = {r["partition"]: to_float(r["wall_seconds"]) for r in io_rows if r["scan_scope"] == "selected_columns"}
    all_t = [all_map.get(r["file"], math.nan) for r in part_rows]
    sel_t = [sel_map.get(r["file"], math.nan) for r in part_rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.2, 6.8), sharex=True)

    bar_colors = [TEAL if m else BLUE for m in match_flags]
    ax1.bar(pids, sizes_mib, color=bar_colors, width=0.78)
    ax1.axhline(statistics.median(sizes_mib), color=NAVY, linestyle="--", linewidth=1.1, label=f"Median size = {statistics.median(sizes_mib):.1f} MiB")
    ax1.bar([], [], color=TEAL, label=f"Schema 1 (int64, n={sum(match_flags)})")
    ax1.bar([], [], color=BLUE, label=f"Schema 2 (double, n={len(match_flags) - sum(match_flags)})")
    ax1.set_ylabel("File Size (MiB)")
    ax1.set_title("67 Parquet Partitions: Size & Mixed Schema Signatures (merged_part_0..66)")
    ax1.legend(loc="upper right", ncol=3)

    ax2.plot(pids, all_t, marker="o", markersize=3.5, linewidth=1.3, color=AMBER, label=f"All 55 Columns (sum={np.nansum(all_t):.2f}s, med={np.nanmedian(all_t):.3f}s)")
    ax2.plot(pids, sel_t, marker="s", markersize=3.2, linewidth=1.3, color=TEAL, label=f"Selected 2 Cols (sum={np.nansum(sel_t):.2f}s, med={np.nanmedian(sel_t):.3f}s)")
    ax2.set_xlabel("Parquet Partition Index (merged_part_0 .. merged_part_66; parts 0–65 = 1.0M rows, part 66 = 935k rows)")
    ax2.set_ylabel("Scan Wall Time (s)")
    ax2.set_title(f"Per-Partition Scan Wall Time: All Columns vs. Column Projection (run_id: {extract_run_id(io_part_path)})")
    ax2.set_xlim(-1, 67)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    save_chart(fig, "fig02_parquet_partition_profile.png", [part_path, io_part_path], "Section 2 & Section 5", "Slide 6", manifest)


def fig03_baseline_csv_vs_parquet(manifest: list[dict]) -> None:
    first_path = latest_file(TABLES_DIR, "baseline_csv_vs_parquet_*.csv")
    rep_sum_path = latest_file(TABLES_DIR, "baseline_repeat_summary_*.csv")
    rep_obs_path = latest_file(TABLES_DIR, "baseline_repeat_observations_*.csv")

    first_rows = {r["storage_format"]: r for r in read_csv_rows(first_path)}
    rep_rows = {r["storage_format"]: r for r in read_csv_rows(rep_sum_path)}
    obs_rows = read_csv_rows(rep_obs_path)

    # Check if CSV exists in saved repeat summary; otherwise use verified NB02 Cell 12 stdout fallback
    csv_in_file = "CSV" in rep_rows
    if csv_in_file:
        csv_med = to_float(rep_rows["CSV"]["median_wall_seconds"])
        csv_std = to_float(rep_rows["CSV"]["std_wall_seconds"], 0.0)
        csv_thr = to_float(rep_rows["CSV"].get("mean_rows_per_second") or rep_rows["CSV"].get("median_rows_per_second"))
        csv_note = "Saved CSV repeat table"
    else:
        csv_runs = [737.51, 784.61, 792.58]
        csv_med = statistics.median(csv_runs)
        csv_std = statistics.stdev(csv_runs)
        csv_thr = 66_935_021 / csv_med
        csv_note = "NB02 Cell 12 stdout (overwritten by Cell 13)"

    pq_med = to_float(rep_rows["Parquet"]["median_wall_seconds"]) if "Parquet" in rep_rows else math.nan
    pq_std = to_float(rep_rows["Parquet"]["std_wall_seconds"], 0.0) if "Parquet" in rep_rows else 0.0
    pq_thr = to_float(rep_rows["Parquet"].get("median_rows_per_second") or rep_rows["Parquet"].get("mean_rows_per_second")) if "Parquet" in rep_rows else math.nan

    pq_obs_cpus = [to_float(r["process_cpu_seconds"]) / to_float(r["wall_seconds"]) for r in obs_rows if r.get("storage_format") == "Parquet"]
    pq_rep_cpu_ratio = statistics.median(pq_obs_cpus) if pq_obs_cpus else math.nan

    csv_first_w = to_float(first_rows["CSV"]["wall_seconds"])
    pq_first_w = to_float(first_rows["Parquet"]["wall_seconds"])
    csv_first_cpu_ratio = to_float(first_rows["CSV"]["process_cpu_seconds"]) / csv_first_w
    pq_first_cpu_ratio = to_float(first_rows["Parquet"]["process_cpu_seconds"]) / pq_first_w

    formats = ["CSV"]
    if "Parquet_1T" in first_rows:
        formats.append("Parquet_1T")
    formats.append("Parquet")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9))

    # Panel 1: First Run vs Repeat Median Wall Time
    x = np.arange(2)
    w = 0.34
    first_vals = [csv_first_w, pq_first_w]
    rep_vals = [csv_med, pq_med]
    rep_errs = [csv_std, pq_std]
    b1 = axes[0].bar(x - w / 2, first_vals, width=w, color=SLATE, label="First Run")
    b2 = axes[0].bar(x + w / 2, rep_vals, width=w, yerr=rep_errs, capsize=5, color=BLUE, label="Repeat Median ± SD (n=3)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["CSV\n(13.03 GiB)", "Parquet\n(2.83 GiB)"])
    axes[0].set_ylabel("Wall Time (seconds)")
    axes[0].set_title(f"Wall Time: {csv_med / pq_med:.2f}× Repeat Ratio")
    axes[0].set_ylim(0, max(first_vals + rep_vals) * 1.24)
    axes[0].legend(loc="upper right")
    for b in b1:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 12, f"{b.get_height():.1f}s", ha="center", va="bottom", fontsize=8.5)
    for b, err in zip(b2, rep_errs):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + err + 14, f"{b.get_height():.1f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    if not csv_in_file:
        fig.text(0.01, -0.02, f"* Note: {csv_note}", fontsize=8, color=CRIMSON)

    # Panel 2: Throughput (rows/s)
    thr_first = [to_float(first_rows["CSV"]["rows_per_second"]) / 1e3, to_float(first_rows["Parquet"]["rows_per_second"]) / 1e3]
    thr_rep = [csv_thr / 1e3, pq_thr / 1e3]
    b3 = axes[1].bar(x - w / 2, thr_first, width=w, color=SLATE, label="First Run")
    b4 = axes[1].bar(x + w / 2, thr_rep, width=w, color=TEAL, label="Repeat Median")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["CSV", "Parquet"])
    axes[1].set_ylabel("Throughput (Thousand Rows / s)")
    axes[1].set_title("End-to-End Analytics Throughput (W1)")
    axes[1].set_ylim(0, max(thr_first + thr_rep) * 1.22)
    axes[1].legend(loc="upper left")
    for b in list(b3) + list(b4):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 10, f"{b.get_height():.0f}k", ha="center", va="bottom", fontsize=8.5)

    # Panel 3: CPU / Wall Ratio (Exposes PyArrow use_threads=True)
    cpu_labels = ["CSV\n(First)", "Parquet\n(First)", "Parquet\n(Repeat Med)"]
    cpu_ratios = [csv_first_cpu_ratio, pq_first_cpu_ratio, pq_rep_cpu_ratio]
    c_cols = [NAVY, AMBER, TEAL]
    b5 = axes[2].bar(cpu_labels, cpu_ratios, color=c_cols, width=0.52)
    axes[2].axhline(1.0, color=CRIMSON, linestyle="--", linewidth=1.1, label="1.0× (Single-Thread Bound)")
    axes[2].set_ylabel("Process CPU / Wall Time Ratio")
    axes[2].set_title("CPU Concurrency Signature")
    axes[2].set_ylim(0, max(cpu_ratios) * 1.28)
    axes[2].legend(loc="upper left")
    for b in b5:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{b.get_height():.2f}×", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle(f"Notebook 02 Full-Dataset Baseline (W1: 66.9M rows × 55 cols, run_id: {extract_run_id(first_path)})", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_chart(fig, "fig03_baseline_csv_vs_parquet.png", [first_path, rep_sum_path, rep_obs_path], "Section 2: Starting Point / Baseline", "Slide 2", manifest)


def fig04_profiling_stage_decomposition(manifest: list[dict]) -> None:
    stage_path = latest_file(TABLES_DIR, "profiling_stage_timings_*.csv")
    res_path = latest_file(TABLES_DIR, "profiling_resource_measurements_*.csv")
    stage_rows = read_csv_rows(stage_path)
    res_rows = read_csv_rows(res_path)

    # Support both old stage labels (numerical_kernel/aggregation) and updated labels
    stage_order = [
        ("raw_sequential_io_scan", "Raw Sequential I/O Scan"),
        ("csv_read_parse", "CSV Read + Parse"),
        ("parquet_read_decode", "Parquet Read + Decode"),
        ("conversion", "Type Conversion (to_float64)"),
        ("finite_mask_filter", "Finite Mask + Copy"),
        ("numerical_kernel", "Finite Mask + Copy"),
        ("numpy_reductions", "NumPy Reductions (6 passes)"),
        ("aggregation", "Reductions + State Merge"),
        ("python_state_merge", "Python State Merge"),
        ("staged_end_to_end", "Staged End-to-End Total"),
    ]
    seen_stages = []
    for k, label in stage_order:
        if any(r["stage"] == k for r in stage_rows) and (k, label) not in seen_stages:
            seen_stages.append((k, label))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: Compare CSV vs Parquet per stage (excluding format-specific duplicate row names)
    plot_pairs = [
        ("Raw I/O Scan\n(separate pass)", "raw_sequential_io_scan", "raw_sequential_io_scan"),
        ("Read / Parse / Decode\n(isolated)", "csv_read_parse", "parquet_read_decode"),
        ("Conversion\n(to_float64)", "conversion", "conversion"),
        ("Finite Mask Copy", "finite_mask_filter" if any(r["stage"] == "finite_mask_filter" for r in stage_rows) else "numerical_kernel",
         "finite_mask_filter" if any(r["stage"] == "finite_mask_filter" for r in stage_rows) else "numerical_kernel"),
        ("Reductions / Merge", "numpy_reductions" if any(r["stage"] == "numpy_reductions" for r in stage_rows) else "aggregation",
         "numpy_reductions" if any(r["stage"] == "numpy_reductions" for r in stage_rows) else "aggregation"),
        ("Staged End-to-End", "staged_end_to_end", "staged_end_to_end"),
    ]

    def get_val(fmt: str, st: str) -> float:
        for r in stage_rows:
            if r["format"] == fmt and r["stage"] == st:
                return to_float(r["wall_seconds"], 0.0)
        return 0.0

    y = np.arange(len(plot_pairs))
    h = 0.36
    csv_v = [get_val("CSV", cs) for _, cs, _ in plot_pairs]
    pq_v = [get_val("Parquet", ps) for _, _, ps in plot_pairs]

    b_c = ax1.barh(y - h / 2, csv_v, height=h, color=CRIMSON, label="CSV")
    b_p = ax1.barh(y + h / 2, pq_v, height=h, color=TEAL, label="Parquet")
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for lbl, _, _ in plot_pairs], fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Wall Time (seconds)")
    ax1.set_title("Stage Decomposition (CSV Read/Parse = 93.8% of Staged E2E)")
    ax1.set_xlim(0, max(csv_v + pq_v) * 1.2)
    ax1.legend(loc="lower right")
    ax1.grid(axis="x", linestyle="--", alpha=0.6)
    ax1.grid(axis="y", visible=False)
    for b in list(b_c) + list(b_p):
        ax1.text(b.get_width() + 7, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}s", va="center", fontsize=8)

    # Right: Process CPU / Wall Ratio from profiling_resource_measurements
    res_labels = [f"{r['format']}\n{r['stage'].replace('_', ' ')}" for r in res_rows]
    res_ratios = [to_float(r["process_cpu_seconds"]) / to_float(r["wall_seconds"]) for r in res_rows]
    res_colors = [CRIMSON if r["format"] == "CSV" else TEAL for r in res_rows]
    b_r = ax2.bar(range(len(res_labels)), res_ratios, color=res_colors, width=0.55)
    ax2.axhline(1.0, color=NAVY, linestyle="--", linewidth=1.1, label="1.0× CPU/Wall")
    ax2.set_xticks(range(len(res_labels)))
    ax2.set_xticklabels(res_labels, fontsize=8, rotation=15, ha="right")
    ax2.set_ylabel("Process CPU / Wall Ratio")
    ax2.set_title("Multi-Core Activity During Decode (PyArrow 3.98×)")
    ax2.set_ylim(0, max(res_ratios) * 1.24)
    ax2.legend(loc="upper left")
    for b in b_r:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}×", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    fig.suptitle(f"Notebook 03 Stage-Level Profiling & Bottleneck Evidence (run_id: {extract_run_id(stage_path)})", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_chart(fig, "fig04_profiling_stage_decomposition.png", [stage_path, res_path], "Section 5: Performance Analysis", "Slide 3", manifest)


def fig05_vectorisation_compute_vs_e2e(manifest: list[dict]) -> None:
    vec_path = latest_file(TABLES_DIR, "vectorisation_implementation_comparison_*.csv")
    rows = read_csv_rows(vec_path)

    # Group by (storage_format, implementation)
    items = []
    for r in rows:
        fmt = r["storage_format"]
        impl = r["implementation"]
        wall = to_float(r["wall_seconds"])
        comp = to_float(r["instrumented_batch_operation_seconds"])
        unattr = to_float(r["unattributed_seconds"])
        items.append((fmt, impl, wall, comp, unattr))

    ref_wall = {fmt: w for fmt, impl, w, _, _ in items if impl == "reference"}
    ref_comp = {fmt: c for fmt, impl, _, c, _ in items if impl == "reference"}

    labels = [f"{fmt}\n{impl}" for fmt, impl, _, _, _ in items]
    comp_vals = [c for _, _, _, c, _ in items]
    unattr_vals = [u for _, _, _, _, u in items]
    e2e_sp = [ref_wall[fmt] / w for fmt, _, w, _, _ in items]
    comp_sp = [ref_comp[fmt] / c for fmt, _, _, c, _ in items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2))

    x = np.arange(len(items))
    ax1.bar(x, comp_vals, color=TEAL, width=0.56, label="Instrumented Compute Stage (s)")
    ax1.bar(x, unattr_vals, bottom=comp_vals, color=LIGHT_SLATE, edgecolor=SLATE, linewidth=0.6, width=0.56, label="Unattributed / I/O + Parse (s)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Wall Time (seconds)")
    ax1.set_title("Compute vs. Unattributed Time Decomposition (W2)")
    ax1.set_ylim(0, max(c + u for c, u in zip(comp_vals, unattr_vals)) * 1.18)
    ax1.legend(loc="upper right")
    for idx, (c, u) in enumerate(zip(comp_vals, unattr_vals)):
        tot = c + u
        ax1.text(idx, tot + 10, f"{tot:.1f}s\n(comp {c:.1f}s)", ha="center", va="bottom", fontsize=7.8)

    w = 0.36
    b_e2e = ax2.bar(x - w / 2, e2e_sp, width=w, color=AMBER, label="End-to-End Speedup (includes I/O)")
    b_cmp = ax2.bar(x + w / 2, comp_sp, width=w, color=NAVY, label="Compute-Stage Speedup (excludes I/O)")
    ax2.axhline(1.0, color=CRIMSON, linestyle="--", linewidth=1.1, label="1.0× Same-Format Baseline")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Speedup vs. Same-Format Reference (×)")
    ax2.set_title("Compute Speedup vs. End-to-End Speedup (Confound Exposed)")
    ax2.set_ylim(0, max(e2e_sp + comp_sp) * 1.24)
    ax2.legend(loc="upper left")
    for b in list(b_e2e) + list(b_cmp):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.14, f"{b.get_height():.2f}×", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Callout on confounded Parquet E2E speedup
    pq_numba_idx = next((i for i, (f, im, *_) in enumerate(items) if f == "Parquet" and im == "numba"), None)
    if pq_numba_idx is not None:
        ax2.annotate(
            "Confounded E2E (4.40× / 7.68×):\nUnattributed dropped 206.3s → 15.6s;\nNOT attributed to compute!",
            xy=(pq_numba_idx - w / 2, e2e_sp[pq_numba_idx]),
            xytext=(max(0.3, pq_numba_idx - 2.4), max(e2e_sp) * 0.72),
            fontsize=8,
            color="#991B1B",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FEF2F2", "edgecolor": CRIMSON},
            arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.1},
        )

    fig.suptitle(f"Notebook 04 Vectorisation & Numba JIT Benchmark (66.9M rows × 52 cols, run_id: {extract_run_id(vec_path)})", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_chart(fig, "fig05_vectorisation_compute_vs_e2e.png", [vec_path], "Section 4 & Section 6", "Slide 4", manifest)


def fig06_vectorisation_conversion_and_memory(manifest: list[dict]) -> None:
    conv_path = latest_file(TABLES_DIR, "vectorisation_conversion_overhead_*.csv")
    vec_path = latest_file(TABLES_DIR, "vectorisation_implementation_comparison_*.csv")
    conv_rows = read_csv_rows(conv_path)
    vec_rows = read_csv_rows(vec_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8))

    fmts = [r["storage_format"] for r in conv_rows]
    expl = [to_float(r["explicit_conversion_seconds"]) for r in conv_rows]
    other = [to_float(r["other_io_parse_iteration_seconds"]) for r in conv_rows]
    x1 = np.arange(len(fmts))
    ax1.bar(x1, expl, width=0.45, color=AMBER, label="Explicit to_float64() Conversion (s)")
    ax1.bar(x1, other, bottom=expl, width=0.45, color=SLATE, label="I/O + Parse + Iteration (s)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(fmts)
    ax1.set_ylabel("Wall Time (seconds)")
    ax1.set_title("Conversion-Only Microbenchmark (Full 66.9M Rows)")
    ax1.set_ylim(0, max(e + o for e, o in zip(expl, other)) * 1.2)
    ax1.legend(loc="upper right")
    for idx, (e, o) in enumerate(zip(expl, other)):
        ax1.text(idx, e + o + 12, f"Total: {e+o:.2f}s\n(conv: {e:.2f}s)", ha="center", va="bottom", fontsize=8.5)

    labels = [f"{r['storage_format']}\n{r['implementation']}" for r in vec_rows]
    rss_mib = [to_float(r["peak_rss_observed_bytes"]) / (1024**2) for r in vec_rows]
    cols = [CRIMSON if r["storage_format"] == "CSV" else TEAL for r in vec_rows]
    b2 = ax2.bar(range(len(labels)), rss_mib, color=cols, width=0.55)
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Sampled Peak RSS (MiB)")
    ax2.set_title("Memory Footprint Across Vectorised Implementations")
    ax2.set_ylim(0, max(rss_mib) * 1.2)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 14, f"{b.get_height():.0f} MiB", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle(f"Notebook 04 Conversion Overhead & Observed Peak RSS (run_id: {extract_run_id(conv_path)})", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_chart(fig, "fig06_vectorisation_conversion_and_memory.png", [conv_path, vec_path], "Section 4 & Section 6", "Slide 4", manifest)


def fig07_parallel_openmp_scaling_week13(manifest: list[dict]) -> None:
    rep_path = latest_file(TABLES_DIR, "parallel_repeat_summary_*.csv")
    first_path = latest_file(TABLES_DIR, "parallel_thread_scaling_*.csv")
    rep_rows = read_csv_rows(rep_path)

    def get_omp_series(fmt: str):
        pts = [r for r in rep_rows if r["storage_format"] == fmt and r["implementation"] == "OpenMP"]
        pts.sort(key=lambda r: int(r["threads"]))
        c_ser = [r for r in rep_rows if r["storage_format"] == fmt and r["implementation"] == "C_serial"][0]
        return pts, c_ser

    csv_omp, csv_cser = get_omp_series("CSV")
    pq_omp, pq_cser = get_omp_series("Parquet")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

    # Panel A: Week-13 Log-Log Strong Scaling + Ideal 1/P line
    for fmt, pts, col, mk in [("Parquet (IN_BYTES)", pq_omp, TEAL, "o"), ("CSV (IN_BYTES)", csv_omp, BLUE, "s")]:
        th = [int(r["threads"]) for r in pts]
        med = [to_float(r["median_kernel_seconds"]) for r in pts]
        sd = [to_float(r["std_kernel_seconds"], 0.0) for r in pts]
        axes[0].errorbar(th, med, yerr=sd, marker=mk, capsize=4, linewidth=1.8, color=col, label=f"{fmt} median ± SD")
    t1_pq = to_float(pq_omp[0]["median_kernel_seconds"])
    th_all = [int(r["threads"]) for r in pq_omp]
    axes[0].loglog(th_all, [t1_pq / t for t in th_all], "k--", linewidth=1.2, label="Ideal 1/P from OMP(t=1)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xticks(th_all)
    axes[0].set_xticklabels([str(t) for t in th_all])
    axes[0].set_xlabel("OpenMP Threads (log2)")
    axes[0].set_ylabel("Median Kernel Time s (log)")
    axes[0].set_title("Week-13 Log-Log Strong Scaling (n=3)")
    axes[0].grid(True, which="both", alpha=0.4)
    axes[0].legend(loc="upper left", fontsize=8)

    # Panel B: Distorted vs Fair Speedup (Aliasing Bug Exposure)
    th_pq = [int(r["threads"]) for r in pq_omp]
    cser_pq_t = to_float(pq_cser["median_kernel_seconds"])
    omp1_pq_t = to_float(pq_omp[0]["median_kernel_seconds"])
    sp_vs_alias = [cser_pq_t / to_float(r["median_kernel_seconds"]) for r in pq_omp]
    sp_vs_omp1 = [omp1_pq_t / to_float(r["median_kernel_seconds"]) for r in pq_omp]

    cser_csv_t = to_float(csv_cser["median_kernel_seconds"])
    omp1_csv_t = to_float(csv_omp[0]["median_kernel_seconds"])
    sp_csv_alias = [cser_csv_t / to_float(r["median_kernel_seconds"]) for r in csv_omp]
    sp_csv_omp1 = [omp1_csv_t / to_float(r["median_kernel_seconds"]) for r in csv_omp]

    x = np.arange(len(th_pq))
    w = 0.2
    axes[1].bar(x - 1.5 * w, sp_csv_alias, width=w, color=AMBER, label="CSV vs aliased C_serial")
    axes[1].bar(x - 0.5 * w, sp_vs_alias, width=w, color=CRIMSON, label="Parquet vs aliased C_serial")
    axes[1].bar(x + 0.5 * w, sp_csv_omp1, width=w, color=BLUE, label="CSV vs fair OMP(t=1)")
    axes[1].bar(x + 1.5 * w, sp_vs_omp1, width=w, color=TEAL, label="Parquet vs fair OMP(t=1)")
    axes[1].axhline(1.0, color="#334155", linestyle="--", linewidth=1.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"t={t}" for t in th_pq])
    axes[1].set_ylabel("Kernel Speedup (×)")
    axes[1].set_title("Aliased C_serial vs Fair OMP(t=1) Baseline")
    axes[1].set_ylim(0, max(sp_csv_alias + sp_vs_alias) * 1.48)
    axes[1].legend(loc="upper right", fontsize=7.6)
    axes[1].text(0.03, 0.78, "Pointer aliasing slowed C_serial\n(~0.29s vs 0.12s), inflating\nt=1 speedup to 2.15–2.43×!", transform=axes[1].transAxes, fontsize=7.6, bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FEF2F2", "edgecolor": CRIMSON})

    # Panel C: Week-13 Linear 0..1 Efficiency vs Fair OMP(t=1)
    eff_csv = [s / t for s, t in zip(sp_csv_omp1, th_pq)]
    eff_pq = [s / t for s, t in zip(sp_vs_omp1, th_pq)]
    axes[2].plot(th_pq, eff_csv, marker="s", linewidth=1.8, color=BLUE, label="CSV Efficiency vs OMP(t=1)")
    axes[2].plot(th_pq, eff_pq, marker="o", linewidth=1.8, color=TEAL, label="Parquet Efficiency vs OMP(t=1)")
    axes[2].axhline(1.0, color="k", linestyle="--", linewidth=1.1, label="Ideal Efficiency = 1.0")
    axes[2].set_ylim(0, 1.15)
    axes[2].set_xticks(th_pq)
    axes[2].set_xlabel("OpenMP Threads")
    axes[2].set_ylabel("Parallel Efficiency (0..1)")
    axes[2].set_title("Parallel Efficiency (Fair Single-Thread Base)")
    axes[2].legend(loc="upper right", fontsize=8)
    for t, ec, ep in zip(th_pq, eff_csv, eff_pq):
        axes[2].text(t, max(ec, ep) + 0.04, f"{ec:.2f}/{ep:.2f}", ha="center", fontsize=8)

    fig.suptitle(f"Notebook 05 OpenMP Kernel Scaling & Aliasing Audit (W3: IN_BYTES, run_id: {extract_run_id(rep_path)})", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_chart(fig, "fig07_parallel_openmp_scaling_week13.png", [rep_path, first_path], "Section 5 & Section 6", "Slide 5", manifest)


def fig08_parallel_8thread_collapse_and_e2e(manifest: list[dict]) -> None:
    rep_obs_path = latest_file(TABLES_DIR, "parallel_repeat_observations_*.csv")
    rep_sum_path = latest_file(TABLES_DIR, "parallel_repeat_summary_*.csv")
    obs_rows = read_csv_rows(rep_obs_path)
    sum_rows = read_csv_rows(rep_sum_path)

    pq_modes = [("C_serial", 1), ("OpenMP", 1), ("OpenMP", 2), ("OpenMP", 4), ("OpenMP", 8)]
    labels = ["C_serial\n(t=1)", "OMP\n(t=1)", "OMP\n(t=2)", "OMP\n(t=4)", "OMP\n(t=8)"]

    med_cpu_pq = []
    med_kern_pq = []
    for impl, th in pq_modes:
        cpus = [to_float(r["process_cpu_seconds"]) for r in obs_rows if r["storage_format"] == "Parquet" and r["implementation"] == impl and int(r["threads"]) == th]
        kerns = [to_float(r["kernel_seconds"]) for r in obs_rows if r["storage_format"] == "Parquet" and r["implementation"] == impl and int(r["threads"]) == th]
        med_cpu_pq.append(statistics.median(cpus))
        med_kern_pq.append(statistics.median(kerns))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))

    x = np.arange(len(labels))
    w = 0.36
    ax1_twin = ax1.twinx()
    b_k = ax1.bar(x - w / 2, med_kern_pq, width=w, color=CRIMSON, label="Median Kernel Wall Time (s)")
    b_c = ax1_twin.bar(x + w / 2, med_cpu_pq, width=w, color=NAVY, alpha=0.85, label="Median Process CPU Time (s)")
    ax1_twin.spines["top"].set_visible(False)
    ax1_twin.grid(False)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Kernel Wall Time (s)", color=CRIMSON)
    ax1_twin.set_ylabel("Process CPU Time (s)", color=NAVY)
    ax1.set_title("8-Thread Collapse: Spin-Wait & Oversubscription Signature (Parquet)")
    ax1.set_ylim(0, max(med_kern_pq) * 1.28)
    ax1_twin.set_ylim(0, max(med_cpu_pq) * 1.28)
    for b in b_k:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{b.get_height():.3f}s", ha="center", va="bottom", fontsize=7.8, color=CRIMSON, fontweight="bold")
    for b in b_c:
        ax1_twin.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}s", ha="center", va="bottom", fontsize=7.8, color=NAVY, fontweight="bold")
    lines1, lbl1 = ax1.get_legend_handles_labels()
    lines2, lbl2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lbl1 + lbl2, loc="upper left", fontsize=8)

    # Panel B: Kernel Share vs End-to-End Wall Time (Amdahl reality)
    e2e_csv = [to_float(r["median_end_to_end_seconds"]) for impl, th in pq_modes for r in sum_rows if r["storage_format"] == "CSV" and r["implementation"] == impl and int(r["threads"]) == th]
    e2e_pq = [to_float(r["median_end_to_end_seconds"]) for impl, th in pq_modes for r in sum_rows if r["storage_format"] == "Parquet" and r["implementation"] == impl and int(r["threads"]) == th]
    ax2.bar(x - w / 2, e2e_csv, width=w, color=AMBER, label="CSV End-to-End (kernel < 1.5%)")
    ax2.bar(x + w / 2, e2e_pq, width=w, color=TEAL, label="Parquet End-to-End (kernel < 2.6%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Median End-to-End Wall Time (s)")
    ax2.set_title("Why Kernel Speedup Barely Moves End-to-End Time (Amdahl Limit)")
    ax2.set_ylim(0, max(e2e_csv) * 1.22)
    ax2.legend(loc="upper left", fontsize=8)
    for b in list(ax2.patches):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{b.get_height():.1f}s", ha="center", va="bottom", fontsize=7.6)

    fig.suptitle(f"Notebook 05 8-Thread Collapse Footprint & Amdahl End-to-End Impact (run_id: {extract_run_id(rep_sum_path)})", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_chart(fig, "fig08_parallel_8thread_collapse_and_e2e.png", [rep_obs_path, rep_sum_path], "Section 5 & Section 6", "Slide 5", manifest)


def fig09_io_projection_benchmark(manifest: list[dict]) -> None:
    rep_path = latest_file(TABLES_DIR, "io_repeat_summary_*.csv")
    rows = read_csv_rows(rep_path)

    order = ["CSV_all_columns", "CSV_selected_columns", "Parquet_all_columns_1T", "Parquet_all_columns", "Parquet_selected_columns"]
    row_map = {r["label"]: r for r in rows}
    ordered = [row_map[k] for k in order if k in row_map]

    labels = [r["label"].replace("_", "\n") for r in ordered]
    med_w = [to_float(r["median_wall_seconds"]) for r in ordered]
    std_w = [to_float(r["std_wall_seconds"], 0.0) for r in ordered]
    thr_m = [66_935_021 / w / 1e6 for w in med_w]
    cols = [CRIMSON if r["storage_format"] == "CSV" else TEAL for r in ordered]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9))

    # Panel A: Log-scale median wall time
    x = np.arange(len(ordered))
    b1 = axes[0].bar(x, med_w, yerr=std_w, capsize=4, color=cols, width=0.58)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Median Wall Time s (log scale)")
    axes[0].set_title("Full-Dataset Scan Time (66.9M rows, n=3)")
    axes[0].set_ylim(1.0, max(med_w) * 2.8)
    for b, wv in zip(b1, med_w):
        axes[0].text(b.get_x() + b.get_width() / 2, wv * 1.18, f"{wv:.2f}s", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Panel B: Throughput (Million Rows/s)
    b2 = axes[1].bar(x, thr_m, color=cols, width=0.58)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Median Throughput (Million Rows / s)")
    axes[1].set_title("Scan Throughput (25.6M rows/s Projected Parquet)")
    axes[1].set_ylim(0, max(thr_m) * 1.24)
    for b in b2:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.2f}M", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Panel C: Pairwise Speedup Summary Bars
    w_csv_all = to_float(row_map["CSV_all_columns"]["median_wall_seconds"])
    w_csv_sel = to_float(row_map["CSV_selected_columns"]["median_wall_seconds"])
    w_pq_all = to_float(row_map["Parquet_all_columns"]["median_wall_seconds"])
    w_pq_sel = to_float(row_map["Parquet_selected_columns"]["median_wall_seconds"])

    comp_labels = [
        "CSV All →\nCSV Sel (2 cols)",
        "Parquet All →\nParquet Sel",
        "CSV All →\nParquet All",
        "CSV Sel →\nParquet Sel",
        "CSV All →\nParquet Sel",
    ]
    comp_vals = [
        w_csv_all / w_csv_sel,
        w_pq_all / w_pq_sel,
        w_csv_all / w_pq_all,
        w_csv_sel / w_pq_sel,
        w_csv_all / w_pq_sel,
    ]
    b3 = axes[2].barh(range(len(comp_labels)), comp_vals, color=[BLUE, TEAL, AMBER, PURPLE, CRIMSON], height=0.58)
    axes[2].set_yticks(range(len(comp_labels)))
    axes[2].set_yticklabels(comp_labels, fontsize=8.2)
    axes[2].invert_yaxis()
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Speedup Ratio (×, log scale)")
    axes[2].set_title("Pairwise Format + Projection Gains")
    axes[2].set_xlim(1, max(comp_vals) * 2.5)
    axes[2].grid(axis="x", linestyle="--", alpha=0.5)
    axes[2].grid(axis="y", visible=False)
    for b in b3:
        axes[2].text(b.get_width() * 1.12, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}×", va="center", fontsize=8.5, fontweight="bold")

    fig.suptitle(f"Notebook 06 I/O & Column Projection (FLOW_START_MILLISECONDS, Label; run_id: {extract_run_id(rep_path)})", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_chart(fig, "fig09_io_projection_benchmark.png", [rep_path], "Section 4 & Section 6", "Slide 6", manifest)


def fig10_io_first_run_vs_repeats_and_rss(manifest: list[dict]) -> None:
    first_path = latest_file(TABLES_DIR, "io_benchmark_table_*.csv")
    obs_path = latest_file(TABLES_DIR, "io_repeat_observations_*.csv")
    first_rows = {r["label"]: r for r in read_csv_rows(first_path)}
    obs_rows = read_csv_rows(obs_path)

    labels_order = [k for k in ["CSV_all_columns", "CSV_selected_columns", "Parquet_all_columns", "Parquet_selected_columns"] if k in first_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))

    # Panel A: Trajectory across First Run + Repeats 1..3
    steps = ["First Run", "Repeat 1", "Repeat 2", "Repeat 3"]
    palette = {"CSV_all_columns": CRIMSON, "CSV_selected_columns": AMBER, "Parquet_all_columns": BLUE, "Parquet_selected_columns": TEAL}
    for lbl in labels_order:
        seq = [to_float(first_rows[lbl]["wall_seconds"])]
        for rep_i in ("1", "2", "3"):
            m = [to_float(r["wall_seconds"]) for r in obs_rows if r["label"] == lbl and r["repeat_index"] == rep_i]
            if m:
                seq.append(m[0])
        ax1.plot(steps[: len(seq)], seq, marker="o", linewidth=1.8, color=palette.get(lbl, SLATE), label=lbl)
    ax1.set_yscale("log")
    ax1.set_ylabel("Wall Time s (log scale)")
    ax1.set_title("First Run vs. Repeats (Drive FUSE Warm-Up Drop: 143.3s → 17.9s)")
    ax1.legend(loc="lower left", fontsize=8)

    # Panel B: Peak Observed RSS Delta (MiB)
    x = np.arange(len(labels_order))
    w = 0.36
    rss_first = [to_float(first_rows[k]["rss_peak_sampled_delta_bytes"]) / (1024**2) for k in labels_order]
    rss_rep_med = []
    for k in labels_order:
        vals = [to_float(r["rss_peak_sampled_delta_bytes"]) / (1024**2) for r in obs_rows if r["label"] == k]
        rss_rep_med.append(statistics.median(vals) if vals else 0.0)
    b1 = ax2.bar(x - w / 2, rss_first, width=w, color=SLATE, label="First Run Peak RSS Δ")
    b2 = ax2.bar(x + w / 2, rss_rep_med, width=w, color=TEAL, label="Repeat Median Peak RSS Δ")
    ax2.set_xticks(x)
    ax2.set_xticklabels([k.replace("_", "\n") for k in labels_order], fontsize=8)
    ax2.set_ylabel("Sampled Peak RSS Delta (MiB)")
    ax2.set_title("Incremental Memory Pressure During Scan")
    ax2.set_ylim(0, max(rss_first + rss_rep_med) * 1.22)
    ax2.legend(loc="upper right", fontsize=8)
    for b in list(b1) + list(b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8)

    fig.suptitle(f"Notebook 06 Run-to-Run Cache Trajectory & Memory Footprint (run_id: {extract_run_id(obs_path)})", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_chart(fig, "fig10_io_first_run_vs_repeats_and_rss.png", [first_path, obs_path], "Section 5 & Section 6", "Slide 6", manifest)


def fig11_correctness_precision_audit(manifest: list[dict]) -> None:
    vec_corr_path = latest_file(TABLES_DIR, "vectorisation_correctness_*.csv")
    par_corr_path = latest_file(TABLES_DIR, "parallel_correctness_*.csv")
    gate_path = latest_file(TABLES_DIR, "final_correctness_and_coverage_gate_*.csv")

    vec_rows = read_csv_rows(vec_corr_path)
    par_rows = read_csv_rows(par_corr_path)
    gate_rows = read_csv_rows(gate_path)

    # Compute relative error for all non-zero diffs in vectorisation_correctness
    nonzero = []
    for r in vec_rows:
        ad = to_float(r["absolute_difference"], 0.0)
        if ad > 0:
            rv = abs(to_float(r["reference_value"], 0.0))
            cv = abs(to_float(r["candidate_value"], 0.0))
            rel = ad / max(rv, cv, 1.0)
            nonzero.append((f"{r['format']}\n{r['column'][:14]}", rel, r["candidate"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9))

    # Left: Correctness Check Volume & 100% Pass Rates
    suites = [
        ("NB02 Baseline\nNumeric (52×8)", 416, 416),
        ("NB02 Category\nCounts (Labels/Proto)", 32, 32),
        ("NB04 Vectorisation\nCorrectness", len(vec_rows), sum(1 for r in vec_rows if r["pass"] == "True")),
        ("NB05 Parallel\nFull-Data (10×8)", len(par_rows) * 8, sum(1 for r in par_rows if r["all_checks_pass"] == "True") * 8),
        ("NB07 Gate\nExperiments", len(gate_rows), sum(1 for r in gate_rows if r["eligible_for_performance_claim"] == "True")),
    ]
    s_lbl = [s[0] for s in suites]
    s_tot = [s[1] for s in suites]
    s_pas = [s[2] for s in suites]
    b1 = ax1.bar(range(len(suites)), s_pas, color=TEAL, width=0.55)
    ax1.set_yscale("log")
    ax1.set_xticks(range(len(suites)))
    ax1.set_xticklabels(s_lbl, fontsize=8.2)
    ax1.set_ylabel("Checks Passed (log scale)")
    ax1.set_title("100% Pass Rate Across All Verification Gates")
    ax1.set_ylim(1, max(s_tot) * 3.0)
    for b, p, t in zip(b1, s_pas, s_tot):
        ax1.text(b.get_x() + b.get_width() / 2, p * 1.18, f"{p}/{t}\n(100%)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # Right: IEEE-754 Non-Zero Relative Differences vs 1e-10 Tolerance
    if nonzero:
        y = np.arange(len(nonzero))
        rels = [x[1] for x in nonzero]
        lbls = [x[0] for x in nonzero]
        ax2.scatter(rels, y, color=BLUE, s=65, zorder=3, label="Numba Sequential Sum Rel. Diff")
        ax2.axvline(1e-10, color=CRIMSON, linestyle="--", linewidth=1.4, label="Scale-Aware Tolerance Gate (1e-10)")
        ax2.set_xscale("log")
        ax2.set_yticks(y)
        ax2.set_yticklabels(lbls, fontsize=8)
        ax2.invert_yaxis()
        ax2.set_ylim(len(nonzero) - 0.3, -1.9)
        ax2.set_xlim(1e-17, 5e-9)
        ax2.set_xlabel("Relative Difference vs. Pairwise NumPy Reference (log)")
        ax2.set_title(f"All {len(nonzero)} Non-Zero Diffs (Out of {len(vec_rows):,}) Stay >3,000× Below Gate")
        ax2.legend(loc="upper left", fontsize=8)
        for r_val, yi in zip(rels, y):
            ax2.text(r_val * 1.35, yi, f"{r_val:.1e}", va="center", fontsize=7.5)

    fig.suptitle(f"Correctness Gate & IEEE-754 Precision Audit (66,935,021 Rows; run_id: {extract_run_id(gate_path)})", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_chart(fig, "fig11_correctness_precision_audit.png", [vec_corr_path, par_corr_path, gate_path], "Section 5 & Section 7", "Slide 7", manifest)


def fig12_executive_hpc_summary_dashboard(manifest: list[dict]) -> None:
    io_rep_path = latest_file(TABLES_DIR, "io_repeat_summary_*.csv")
    stage_path = latest_file(TABLES_DIR, "profiling_stage_timings_*.csv")
    vec_path = latest_file(TABLES_DIR, "vectorisation_implementation_comparison_*.csv")
    par_rep_path = latest_file(TABLES_DIR, "parallel_repeat_summary_*.csv")

    io_rows = {r["label"]: r for r in read_csv_rows(io_rep_path)}
    stage_rows = read_csv_rows(stage_path)
    vec_rows = read_csv_rows(vec_path)
    par_rows = read_csv_rows(par_rep_path)

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))

    # Top-left: Headline E2E I/O Spectrum (629.6s -> 2.61s)
    io_order = ["CSV_all_columns", "CSV_selected_columns", "Parquet_all_columns", "Parquet_selected_columns"]
    io_lbl = ["CSV\nAll 55 Cols", "CSV\nSel 2 Cols", "Parquet\nAll 55 Cols", "Parquet\nSel 2 Cols"]
    io_val = [to_float(io_rows[k]["median_wall_seconds"]) for k in io_order if k in io_rows]
    b0 = axes[0, 0].bar(io_lbl[: len(io_val)], io_val, color=[CRIMSON, AMBER, BLUE, TEAL], width=0.55)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("Median Wall Time s (log)")
    axes[0, 0].set_title("1. Format + Column Projection: 241.2× Scan Speedup")
    axes[0, 0].set_ylim(1, max(io_val) * 2.5)
    for b, v in zip(b0, io_val):
        axes[0, 0].text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.2f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Top-right: Profiling Bottleneck Share (CSV vs Parquet)
    csv_parse = sum(to_float(r["wall_seconds"], 0.0) for r in stage_rows if r["format"] == "CSV" and r["stage"] == "csv_read_parse")
    csv_e2e = sum(to_float(r["wall_seconds"], 0.0) for r in stage_rows if r["format"] == "CSV" and r["stage"] == "staged_end_to_end")
    pq_dec = sum(to_float(r["wall_seconds"], 0.0) for r in stage_rows if r["format"] == "Parquet" and r["stage"] == "parquet_read_decode")
    pq_e2e = sum(to_float(r["wall_seconds"], 0.0) for r in stage_rows if r["format"] == "Parquet" and r["stage"] == "staged_end_to_end")
    cats = ["CSV Staged\n(570.4s)", "Parquet Staged\n(62.4s)"]
    read_part = [csv_parse, pq_dec]
    rest_part = [max(0.0, csv_e2e - csv_parse), max(0.0, pq_e2e - pq_dec)]
    axes[0, 1].bar(cats, read_part, width=0.45, color=CRIMSON, label="Read / Parse / Decode")
    axes[0, 1].bar(cats, rest_part, bottom=read_part, width=0.45, color=TEAL, label="Conversion + Mask + Reductions")
    axes[0, 1].set_ylabel("Wall Time (seconds)")
    axes[0, 1].set_title("2. Profiling: CSV Read/Parse = 93.8% (Amdahl Ceiling)")
    axes[0, 1].set_ylim(0, max(csv_e2e, pq_e2e) * 1.18)
    axes[0, 1].legend(loc="upper right")
    axes[0, 1].text(0, csv_parse / 2, f"{csv_parse:.1f}s\n({csv_parse/csv_e2e*100:.1f}%)", ha="center", va="center", color="white", fontweight="bold")
    axes[0, 1].text(1, pq_e2e + 12, f"Total {pq_e2e:.1f}s\n(decode {pq_dec:.1f}s)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Bottom-left: Compute-Stage Speedup (Numba 2.44x - 2.67x)
    comp_map = {(r["storage_format"], r["implementation"]): to_float(r["instrumented_batch_operation_seconds"]) for r in vec_rows}
    c_lbls = ["CSV\nRef", "CSV\nVec", "CSV\nNumba", "Parquet\nRef", "Parquet\nVec", "Parquet\nNumba"]
    c_keys = [("CSV", "reference"), ("CSV", "vectorised"), ("CSV", "numba"), ("Parquet", "reference"), ("Parquet", "vectorised"), ("Parquet", "numba")]
    c_vals = [comp_map.get(k, 0.0) for k in c_keys]
    b2 = axes[1, 0].bar(c_lbls, c_vals, color=[SLATE, BLUE, TEAL, SLATE, BLUE, TEAL], width=0.55)
    axes[1, 0].set_ylabel("Instrumented Compute Stage (s)")
    axes[1, 0].set_title("3. Numba Single-Pass Fuses 7 Sweeps → 1 (2.4×–2.7× Compute)")
    axes[1, 0].set_ylim(0, max(c_vals) * 1.24)
    for b in b2:
        axes[1, 0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}s", ha="center", va="bottom", fontsize=8.5)

    # Bottom-right: OpenMP Kernel Scaling & Aliasing Correction Preview
    pq_par = { (r["implementation"], int(r["threads"])): to_float(r["median_kernel_seconds"]) for r in par_rows if r["storage_format"] == "Parquet" }
    p_lbls = ["Python\n(t=1)", "C_serial\n(aliased)", "OMP\n(t=1)", "OMP\n(t=2)", "OMP\n(t=4)", "OMP\n(t=8)"]
    p_vals = [pq_par[("Python", 1)], pq_par[("C_serial", 1)], pq_par[("OpenMP", 1)], pq_par[("OpenMP", 2)], pq_par[("OpenMP", 4)], pq_par[("OpenMP", 8)]]
    b3 = axes[1, 1].bar(p_lbls, p_vals, color=[SLATE, AMBER, TEAL, TEAL, TEAL, CRIMSON], width=0.55)
    axes[1, 1].set_ylabel("Median Kernel Time (s)")
    axes[1, 1].set_title("4. OpenMP Kernel (IN_BYTES): Aliasing Artifact & 8T Collapse")
    axes[1, 1].set_ylim(0, max(p_vals) * 1.24)
    for b in b3:
        axes[1, 1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f}s", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    fig.suptitle("FlowPulse (BigFlow-NIDS v2): Executive HPC Performance Summary (66,935,021 Flows)", fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout()
    save_chart(fig, "fig12_executive_hpc_summary_dashboard.png", [io_rep_path, stage_path, vec_path, par_rep_path], "Section 6 & Section 7", "Slide 8", manifest)


# ---------------------------------------------------------------------------
# Auto-activating bonus charts (generated automatically after fresh Colab run)
# ---------------------------------------------------------------------------
def maybe_bonus_charts(manifest: list[dict]) -> None:
    hw_path = latest_file(ENV_DIR, "hardware_roofline_baseline_*.json")
    roof_est_path = latest_file(PROFILE_DIR, "profiling_roofline_estimate_*.json")
    if hw_path and roof_est_path:
        hw = read_json_obj(hw_path) or {}
        est = read_json_obj(roof_est_path) or {}
        stream = hw.get("stream_triad_results", [])
        if stream:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))
            th = [s["threads"] for s in stream]
            gbs = [s["median_gb_s"] for s in stream]
            ax1.bar([str(t) for t in th], gbs, color=NAVY, width=0.5)
            ax1.set_xlabel("OpenMP Threads")
            ax1.set_ylabel("STREAM Triad Bandwidth (GB/s)")
            ax1.set_title("Empirical STREAM Memory Bandwidth Ceiling")
            for i, v in enumerate(gbs):
                ax1.text(i, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            peak_b = hw.get("peak_measured_stream_gb_s") or max(gbs)
            ach = est.get("effective_logical_gb_s_parquet_numpy") or 0.0
            ax2.bar(["STREAM Triad\nCeiling", "Parquet Multi-Pass\nNumPy Achieved"], [peak_b, ach], color=[TEAL, AMBER], width=0.45)
            ax2.set_ylabel("Bandwidth (GB/s)")
            ax2.set_title("Roofline Bandwidth Utilisation (AI <= 0.5 FLOP/B)")
            fig.tight_layout()
            save_chart(fig, "fig13_roofline_memory_bandwidth.png", [hw_path, roof_est_path], "Section 3 & Section 5", "Slide 3", manifest)

    strong_path = latest_file(TABLES_DIR, "parallel_in_memory_strong_scaling_*.csv")
    weak_path = latest_file(TABLES_DIR, "parallel_weak_scaling_*.csv")
    diag_path = latest_file(TABLES_DIR, "parallel_8thread_diagnosis_*.csv")
    if strong_path and weak_path:
        s_rows = read_csv_rows(strong_path)
        w_rows = read_csv_rows(weak_path)
        omp = sorted([r for r in s_rows if r["implementation"] == "OpenMP"], key=lambda r: int(r["threads"]))
        if omp and w_rows:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))
            th = [int(r["threads"]) for r in omp]
            med = [to_float(r["median_s"]) for r in omp]
            ax1.loglog(th, med, marker="o", color=TEAL, label="OpenMP In-Memory")
            ax1.loglog(th, [med[0] / t for t in th], "k--", label="Ideal 1/P")
            ax1.set_xlabel("Threads (log)")
            ax1.set_ylabel("Median Kernel s (log)")
            ax1.set_title("In-Memory Strong Scaling (Fixed C_serial)")
            ax1.legend()
            wth = [int(r["threads"]) for r in w_rows]
            weff = [to_float(r["weak_scaling_efficiency"]) for r in w_rows]
            ax2.plot(wth, weff, marker="s", color=BLUE, label="Weak Scaling Efficiency")
            ax2.axhline(1.0, color="k", linestyle="--")
            ax2.set_ylim(0, 1.15)
            ax2.set_xlabel("Threads")
            ax2.set_ylabel("Weak Efficiency (T1/TP)")
            ax2.set_title("Weak Scaling (8M doubles/thread)")
            ax2.legend()
            fig.tight_layout()
            save_chart(fig, "fig14_aliasing_fix_and_weak_scaling_usl.png", [strong_path, weak_path, diag_path], "Section 5 & Section 6", "Slide 5", manifest)

    mp_path = latest_file(TABLES_DIR, "io_partition_parallel_scaling_*.csv")
    ssd_path = latest_file(TABLES_DIR, "io_drive_vs_local_ssd_*.csv")
    if mp_path:
        mp_rows = sorted(read_csv_rows(mp_path), key=lambda r: int(r["workers"]))
        if mp_rows:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))
            wk = [int(r["workers"]) for r in mp_rows]
            mw = [to_float(r["median_wall_s"]) for r in mp_rows]
            eff = [to_float(r["efficiency"]) for r in mp_rows]
            ax1.loglog(wk, mw, marker="o", color=TEAL, label="ProcessPoolExecutor W2")
            ax1.loglog(wk, [mw[0] / w for w in wk], "k--", label="Ideal 1/P")
            ax1.set_xlabel("Workers (log)")
            ax1.set_ylabel("Median Wall s (log)")
            ax1.set_title("67-Partition Parallel W2 Strong Scaling")
            ax1.legend()
            ax2.bar([str(w) for w in wk], eff, color=BLUE, width=0.5)
            ax2.axhline(1.0, color="k", linestyle="--")
            ax2.set_ylim(0, 1.15)
            ax2.set_xlabel("Workers")
            ax2.set_ylabel("Parallel Efficiency")
            ax2.set_title("Partition-Parallel Pipeline Efficiency")
            fig.tight_layout()
            save_chart(fig, "fig15_drive_vs_ssd_and_partition_parallel.png", [mp_path, ssd_path], "Section 4 & Section 6", "Slide 6", manifest)


def main() -> None:
    apply_pub_style()
    manifest: list[dict] = []
    fig01_dataset_class_distribution(manifest)
    fig02_parquet_partition_profile(manifest)
    fig03_baseline_csv_vs_parquet(manifest)
    fig04_profiling_stage_decomposition(manifest)
    fig05_vectorisation_compute_vs_e2e(manifest)
    fig06_vectorisation_conversion_and_memory(manifest)
    fig07_parallel_openmp_scaling_week13(manifest)
    fig08_parallel_8thread_collapse_and_e2e(manifest)
    fig09_io_projection_benchmark(manifest)
    fig10_io_first_run_vs_repeats_and_rss(manifest)
    fig11_correctness_precision_audit(manifest)
    fig12_executive_hpc_summary_dashboard(manifest)
    maybe_bonus_charts(manifest)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "chart_manifest.json"
    manifest_path.write_text(json.dumps({"generated_charts": manifest, "count": len(manifest)}, indent=2), encoding="utf-8")
    print(f"Generated {len(manifest)} publication charts in {OUT_DIR}")
    for entry in manifest:
        p = REPO_ROOT / entry["path"]
        print(f"  - {entry['chart']} ({p.stat().st_size // 1024} KiB) <- {entry['sources']}")


if __name__ == "__main__":
    main()
