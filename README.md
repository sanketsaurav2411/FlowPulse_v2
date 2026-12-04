# FlowPulse (`BigFlow_NIDS_HPC`)

**Performance Engineering of Large-Scale Network Traffic Analytics Using Vectorisation, Parallel Processing and I/O Optimisation**

*Capstone Project · High Performance Computing (Executive Post-Graduate Diploma in Artificial Intelligence & Machine Learning, CMInDS, Indian Institute of Technology Bombay)*  
**Author:** Sanket Saurav · **Instructor:** Prof. Shiva Gopalakrishnan · **Track:** #5 — *Optimisation of Data Pipelines for AI/ML Workloads*  
**Target Dataset:** BigFlow-NIDS Version 2 (`66,935,021` Network Flows × `55` Attributes; `13.034 GiB` CSV vs. `2.832 GiB` across 67 Parquet partitions)

---

## Project Overview & Methodology

`FlowPulse` systematically benchmarks, profiles, optimizes, and verifies end-to-end analytics across **all 66,935,021 flow records** of **BigFlow-NIDS Version 2** on an 8-vCPU Linux CPU runtime (54.75 GB RAM) using memory-bounded 250,000-row streaming batches (`268` batches).

The pipeline follows a strict measure-first 8-stage HPC engineering methodology:

1. **Environment & Hardware Roofline Baseline (`00`)** — OS, cgroup quotas, GCC/OpenMP smoke checks (`checksum=47999055`), `lscpu` cache topology, and empirical STREAM Triad memory bandwidth ($\beta$).
2. **Dataset Validation (`01`)** — Archive SHA-256 verification, 67-partition Parquet metadata/schema audit (catching mixed `int64`/`double` column types across 14 vs. 53 partitions), and full CSV parse check across all `66,935,021` rows.
3. **Full-Dataset Baseline (`02`)** — 250k-row streaming (`268` batches) across CSV, single-threaded Parquet (`use_threads=False`), and multi-threaded Parquet (`use_threads=True`), with repeat medians, IQR, and P95.
4. **Stage Profiling & Roofline (`03`)** — 4-stage runtime decomposition, 250k-row `cProfile` diagnostics, and arithmetic-intensity Roofline placement.
5. **Vectorisation & Compiled Kernels (`04`)** — Multi-pass NumPy vs. fused `@njit` Numba vs. zero-copy `pyarrow.compute`, plus a bounded 1M-row scalar diagnostic.
6. **Native C & OpenMP Parallelism (`05`)** — [`src/parallel_kernel.c`](src/parallel_kernel.c) comparing the pointer-aliasing serial baseline against the fixed `restrict`/local-scalar kernel, OpenMP strong & weak scaling, Karp-Flatt $e(P)$, Universal Scalability Law ($P^*$), and diagnosis of 8-thread spin-wait/oversubscription collapse.
7. **I/O, Projection & Partition-Parallel Multiprocessing (`06`)** — CSV vs. Parquet full and column-projected scans (`FLOW_START_MILLISECONDS`, `Label`), Google Drive FUSE vs. Local SSD isolation, and 67-partition `ProcessPoolExecutor` parallel W2 execution via [`src/partition_worker.py`](src/partition_worker.py).
8. **Consolidation & Correctness Gate (`07`)** — Full-dataset coverage (`66,935,021` rows), numerical equivalence, repeatability completeness, Bailey anti-fooling claim guard, and publication charts via [`src/generate_publication_charts.py`](src/generate_publication_charts.py).

---

## Repository Structure

```text
FlowPulse_BigFlow_NIDS_HPC/
├── configs/
│   └── dataset_config.json                  # Verified dataset schema, row counts & label totals
├── logs/
│   └── environment_setup/                   # Environment setup & toolchain verification logs
├── notebooks/
│   ├── 00_environment_setup.ipynb           # Stage 00: Hardware, cgroups, GCC/OpenMP & STREAM Roofline
│   ├── 01_dataset_validation.ipynb          # Stage 01: Archive integrity, 67-partition Parquet & CSV audit
│   ├── 02_baseline.ipynb                    # Stage 02: Full-dataset streaming baseline (CSV vs. Parquet)
│   ├── 03_profiling.ipynb                   # Stage 03: Stage decomposition, cProfile & Roofline model
│   ├── 04_vectorisation.ipynb               # Stage 04: NumPy vs. fused Numba @njit vs. PyArrow compute
│   ├── 05_parallel_processing.ipynb         # Stage 05: C aliasing fix, OpenMP scaling, Karp-Flatt & USL
│   ├── 06_io_benchmarks.ipynb               # Stage 06: Column projection, Drive vs. SSD & ProcessPoolExecutor
│   └── 07_final_analysis.ipynb              # Stage 07: Correctness gates, manifest & publication charts
├── report/
│   ├── FINAL_HPC_Capstone_Report_FlowPulse.pdf
│   ├── FINAL_HPC_Capstone_Report_FlowPulse.docx
│   └── FINAL_HPC_Capstone_Report_FlowPulse.md
├── resources/
│   └── README.md                            # Notes on large *.mp4 walkthrough videos omitted from Git
├── results/
│   ├── dataset_validation/                  # Full-dataset validation JSON & 67-partition summary CSV
│   ├── environment/                         # Runtime environment snapshots, quotas & C build sources/logs
│   ├── plots/                               # Per-stage diagnostic plots
│   ├── profiling/                           # Stage profiling & cProfile summaries
│   ├── publication_charts/                  # High-resolution publication figures (fig01–fig12)
│   ├── raw_benchmarks/                      # Raw JSON benchmark outputs
│   └── tables/                              # Benchmark CSV tables & category cross-checks
├── src/
│   ├── generate_publication_charts.py       # Publication figure generator (fig01–fig12)
│   ├── parallel_kernel.c                    # C11 & OpenMP numeric summary kernels (aliasing & fixed)
│   └── partition_worker.py                  # Spawn-isolated ProcessPoolExecutor partition worker
├── submission/
│   ├── benchmark_tables/                    # Final consolidated benchmark CSV tables
│   ├── performance_plots/                   # Final submission figure suite
│   └── report_evidence/                     # Evidence manifest, claim guard & analysis summary
├── tests/
│   ├── test_correctness.py                  # Pure-Python vs. C/OpenMP kernel numerical equivalence tests
│   └── test_data_validation.py              # Offline artifact consistency & 66.9M-row coverage tests
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Capstone Report

The complete technical report is included in [`report/`](report/):

- **PDF:** [FINAL_HPC_Capstone_Report_FlowPulse.pdf](report/FINAL_HPC_Capstone_Report_FlowPulse.pdf)
- **Word Document:** [FINAL_HPC_Capstone_Report_FlowPulse.docx](report/FINAL_HPC_Capstone_Report_FlowPulse.docx)
- **Markdown Source:** [FINAL_HPC_Capstone_Report_FlowPulse.md](report/FINAL_HPC_Capstone_Report_FlowPulse.md)

---

## Key Verified Benchmark Results

All headline benchmarks process the full **66,935,021-row** BigFlow-NIDS v2 dataset (`268` × `250k`-row batches) and pass full-dataset correctness verification:

| Stage / Workload | Finding | Verified Measurement |
| :--- | :--- | :--- |
| **W1 Full Baseline** | Columnar storage baseline scaling | CSV median `784.61 s` vs. Parquet `124.70 s` (Series 1, `6.29×`) and `123.81 s` (Series 2, `6.34×`, `540.6k rows/s`) |
| **Stage Profiling** | ASCII text parsing dominates CSV | CSV read/parse `534.99 s / 570.41 s` (`93.8%`, Amdahl cap `1.066×`); Parquet decoding `13.45 s / 62.39 s` (`21.6%`) |
| **W2 Vectorisation (Compute)** | Single-pass loop fusion (`@njit`) | Numba fused `@njit`: `16.07 s` (CSV, `2.67×`) and `16.23 s` (Parquet, `2.44×`) vs. ~40–43 s multi-pass Pandas/NumPy |
| **W3 Native C & OpenMP** | Pointer aliasing & 8T collapse | `restrict` + local-scalar aliasing fix; 8-thread OpenMP degrades `10×–19×` due to 268 barriers, `libgomp` spin-wait & pool contention |
| **W4 I/O Projection** | 2-column Parquet projection (`FLOW_START_MILLISECONDS`, `Label`) | Median `2.61 s` (`25.65M rows/s`): `241.2×` faster than full CSV (`629.56 s`) and `6.84×` faster than full Parquet (`17.86 s`) |
| **Correctness & Coverage** | Full-dataset & kernel verification | `66,935,021 / 66,935,021` rows, `32` `Attack` classes (`36,596,560` Benign + `30,338,461` Attack), `0` CSV-vs-Parquet discrepancy, `5/5` `pytest` checks |

---

## Reproducibility & Environment Setup

- **No API Keys Required:** This repository requires **no API keys, access tokens, or external service credentials** (no Gemini/LLM API key or private secrets). All notebooks, C/OpenMP kernels, and verification tests run self-contained locally or on a standard Google Colab CPU runtime.
- **Connect Your Own Storage / Project Root:** Clone or copy this repository into your own Google Drive directory (or local workspace) and configure the project root in one of two ways:
  - Mount your own Google Drive in Colab (`drive.mount('/content/drive')`) and place your project folder in your Drive, **or**
  - Set the `BIGFLOW_PROJECT_ROOT` environment variable to your own project directory path (if unset, the notebooks default to `/content/drive/MyDrive/BigFlow_NIDS_HPC` inside your mounted Drive).
- **Dataset Acquisition:** Download **BigFlow-NIDS Version 2** directly from Mendeley Data ([https://data.mendeley.com/datasets/nv729tbdgz/2](https://data.mendeley.com/datasets/nv729tbdgz/2), DOI `10.17632/nv729tbdgz.2`) and place the dataset inside `data/` under your configured project root (`data/` is excluded in `.gitignore`).

### Google Colab Execution Order

Once your storage root and dataset are configured, execute the notebooks sequentially:

| Notebook | Purpose | Estimated Colab CPU Time |
| :--- | :--- | :--- |
| [`notebooks/00_environment_setup.ipynb`](notebooks/00_environment_setup.ipynb) | Environment snapshot, GCC/OpenMP smoke test, hardware & STREAM Roofline | ~1 min |
| [`notebooks/01_dataset_validation.ipynb`](notebooks/01_dataset_validation.ipynb) | Archive SHA-256, 67-partition Parquet & full CSV validation | ~5 sec (full extract: ~20 min) |
| [`notebooks/02_baseline.ipynb`](notebooks/02_baseline.ipynb) | Full-dataset streaming baseline & repeats (`CSV`, `Parquet_1T`, `Parquet`) | ~40 min (Parquet-only: ~6 min) |
| [`notebooks/03_profiling.ipynb`](notebooks/03_profiling.ipynb) | 4-stage profiling, 250k `cProfile`, Roofline placement | ~18 min |
| [`notebooks/04_vectorisation.ipynb`](notebooks/04_vectorisation.ipynb) | NumPy vs. Numba `@njit` vs. PyArrow compute + Parquet-first repeats | ~8 min (w/ CSV repeats: ~35 min) |
| [`notebooks/05_parallel_processing.ipynb`](notebooks/05_parallel_processing.ipynb) | Aliasing fix, in-memory strong/weak scaling, Karp-Flatt/USL, 8T diagnosis | ~3 min (w/ CSV streaming: ~22 min) |
| [`notebooks/06_io_benchmarks.ipynb`](notebooks/06_io_benchmarks.ipynb) | I/O scans, Drive vs. Local SSD, 67-partition `ProcessPoolExecutor` W2 | ~6 min (w/ CSV repeats: ~40 min) |
| [`notebooks/07_final_analysis.ipynb`](notebooks/07_final_analysis.ipynb) | Consolidation, correctness/repeatability gates, publication charts, manifest | < 30 sec |

---

## Local Verification (`pytest`)

Run the offline artifact validation and kernel equivalence test suite locally or in Colab:

```bash
pip install -r requirements.txt
pytest -v tests/
```

---

## Dataset Citation & License

- **Dataset Citation:** Uddin, Mohammed Borhan; Arefin, Mohammad Shamsul (2026). *BigFlow-NIDS*. Mendeley Data, Version 2. DOI: `10.17632/nv729tbdgz.2` (CC BY 4.0).
- **Repository License:** Released under the [MIT License](LICENSE).
