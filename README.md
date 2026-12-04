# FlowPulse

**Performance Engineering of Large-Scale Network Traffic Analytics Using Vectorisation, Parallel Processing & I/O Optimisation**

`FlowPulse` profiles, optimises, and verifies end-to-end streaming analytics across all **66,935,021 network-flow records × 55 attributes** of **BigFlow-NIDS Version 2** (`13.034 GiB` CSV vs. `2.832 GiB` across 67 Parquet partitions) using memory-bounded `250,000`-row batches (`268` batches) on an 8-vCPU Linux runtime (`54.75 GB` RAM).

---

## Key Results

| Workload | Optimization / Finding | Verified Result |
| :--- | :--- | :--- |
| **W1 Baseline** | Parquet vs. CSV full scan | `123.81 s` vs. `784.61 s` (`6.34×` speedup, `540.6k rows/s`) |
| **Stage Profiling** | CSV text parsing bottleneck | `534.99 s / 570.41 s` (`93.8%` of wall time; Amdahl ceiling `1.066×`) |
| **W2 Vectorisation** | Fused single-pass Numba `@njit` | `16.07 s` (CSV, `2.67×`) & `16.23 s` (Parquet, `2.44×`) compute speedup |
| **W3 Native C & OpenMP** | `restrict` aliasing fix & 8T diagnosis | Eliminated pointer-aliasing penalty; isolated `10×–19×` 8T barrier/spin-wait collapse |
| **W4 I/O Projection** | 2-column Parquet scan (`FLOW_START_MILLISECONDS`, `Label`) | `2.61 s` median (`25.65M rows/s`, `241.2×` vs. full CSV, `6.84×` vs. full Parquet) |
| **Correctness Gate** | Full-dataset & kernel equivalence | `66,935,021 / 66,935,021` rows, `32` attack classes, `0` CSV/Parquet discrepancy, `5/5` tests |

---

## Capstone Report

Full technical report: [PDF](report/FINAL_HPC_Capstone_Report_FlowPulse.pdf)

---

## Pipeline & Notebooks

| Stage | Notebook | Focus | Est. Runtime |
| :---: | :--- | :--- | :---: |
| `00` | [`00_environment_setup.ipynb`](notebooks/00_environment_setup.ipynb) | Hardware topology, GCC/OpenMP checks, STREAM Roofline | ~1 min |
| `01` | [`01_dataset_validation.ipynb`](notebooks/01_dataset_validation.ipynb) | Archive SHA-256, 67-partition Parquet & CSV schema audit | ~5 sec |
| `02` | [`02_baseline.ipynb`](notebooks/02_baseline.ipynb) | Streaming baseline & repeats (`CSV`, `Parquet_1T`, `Parquet`) | ~40 min |
| `03` | [`03_profiling.ipynb`](notebooks/03_profiling.ipynb) | 4-stage decomposition, `cProfile` & Roofline placement | ~18 min |
| `04` | [`04_vectorisation.ipynb`](notebooks/04_vectorisation.ipynb) | NumPy vs. fused Numba `@njit` vs. PyArrow compute | ~8 min |
| `05` | [`05_parallel_processing.ipynb`](notebooks/05_parallel_processing.ipynb) | C aliasing fix, OpenMP scaling, Karp-Flatt & USL | ~3 min |
| `06` | [`06_io_benchmarks.ipynb`](notebooks/06_io_benchmarks.ipynb) | Column projection, Drive vs. SSD & `ProcessPoolExecutor` | ~6 min |
| `07` | [`07_final_analysis.ipynb`](notebooks/07_final_analysis.ipynb) | Correctness/repeatability gates, manifest & publication charts | < 30 sec |

---

## Repository Layout

```text
FlowPulse_v2/
├── configs/          # Verified dataset configuration & label totals
├── logs/             # Environment setup & toolchain verification logs
├── notebooks/        # End-to-end HPC pipeline notebooks (00–07)
├── report/           # Final capstone report (PDF)
├── results/          # Validation, profiling, raw benchmarks, tables & charts
├── src/              # C11/OpenMP kernel, partition worker & chart generator
├── submission/       # Consolidated benchmark tables, plots & evidence manifest
├── tests/            # Kernel equivalence & offline artifact validation tests
├── requirements.txt
└── LICENSE
```

---

## Quick Start & Reproducibility

1. **Clone & install dependencies:**
   ```bash
   git clone https://github.com/sanketsaurav2411/FlowPulse_v2.git
   cd FlowPulse_v2
   pip install -r requirements.txt
   ```
2. **Download the dataset:** Fetch **BigFlow-NIDS Version 2** from [Mendeley Data](https://data.mendeley.com/datasets/nv729tbdgz/2) (`DOI: 10.17632/nv729tbdgz.2`) and place it under `data/` (gitignored).
3. **Configure your storage root:** In Google Colab, mount your own Google Drive (`drive.mount('/content/drive')`) or set `BIGFLOW_PROJECT_ROOT` to your local/Drive project directory. No API keys or external credentials are required.
4. **Verify offline artifacts & kernels:**
   ```bash
   pytest -v tests/
   ```

---

## Companion Demonstration Dashboard (Optional Add-On)

An optional interactive web dashboard built for visual exploration of these benchmark results is maintained separately at [`sanketsaurav2411/FlowPulse_dashboard_v2`](https://github.com/sanketsaurav2411/FlowPulse_dashboard_v2).

[![FlowPulse Companion Dashboard](https://raw.githubusercontent.com/sanketsaurav2411/FlowPulse_dashboard_v2/main/screenshots/BigFlow-NIDS_01_Project_Brief.png)](https://github.com/sanketsaurav2411/FlowPulse_dashboard_v2)

---

## Citation & License

- **Dataset:** Uddin, Mohammed Borhan; Arefin, Mohammad Shamsul (2026). *BigFlow-NIDS*. Mendeley Data, Version 2. DOI: `10.17632/nv729tbdgz.2` (CC BY 4.0).
- **License:** [MIT License](LICENSE).
