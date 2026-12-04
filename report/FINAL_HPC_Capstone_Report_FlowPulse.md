# Performance Engineering of Large-Scale Network Traffic Analytics Using Vectorisation, Parallel Processing and I/O Optimisation

**Capstone Project Technical Report (FlowPulse / BigFlow-NIDS)**  
**Program:** Executive Post-Graduate Diploma in Artificial Intelligence & Machine Learning, CMInDS, Indian Institute of Technology Bombay  
**Course:** High Performance Computing · **Instructor:** Prof. Shiva Gopalakrishnan  
**Author:** Sanket Saurav  
**Selected Topic Track:** Track 5 — *Optimisation of Data Pipelines for AI/ML Workloads*  
**Target Dataset:** BigFlow-NIDS Version 2 (66,935,021 Network Flows × 55 Attributes · Download: [https://data.mendeley.com/datasets/nv729tbdgz/2](https://data.mendeley.com/datasets/nv729tbdgz/2))  
**Report Date:** 1 December 2026

---

## Abstract

In large-scale network intrusion detection, data ingestion, integrity verification, type coercion, and summary statistics frequently consume more wall-clock time than model training itself. When flow telemetry reaches tens of millions of records, standard sequential Python pipelines stall on text parsing, redundant DRAM traffic, dynamic type conversion, and poorly coordinated thread pools. This project, **FlowPulse**, systematically profiles, optimizes, and verifies an end-to-end analytics pipeline across **all 66,935,021 flow records** of **BigFlow-NIDS Version 2** (55 attributes), evaluating both a 13.034 GiB uncompressed CSV file and 67 compressed Apache Parquet partitions (2.832 GiB) on an 8-vCPU Linux virtual machine (54.75 GB RAM).

Every headline measurement processes the full 66,935,021-row dataset in memory-bounded streaming batches of 250,000 rows (268 batches) and is validated against reference outputs. Across the completed experimental runs and follow-up source audit, five quantitative findings stand out:

1. **Columnar storage sets the baseline scale (6.29×–6.34×):** Across repeated baseline passes (Workload W1), CSV recorded a median wall time of **784.61 s** (0.97× CPU/wall, 85.3k rows/s), whereas Parquet finished in **124.70 s** (Series 1, 6.29×) and **123.81 s** (Series 2, 6.34×, 540.6k rows/s, 1.52× CPU/wall via PyArrow's internal C++ thread pool). First-run timings showed notable filesystem warm-up variance (675.73 s CSV vs. 332.25 s Parquet, 2.03×).
2. **ASCII text parsing dominates 93.8% of staged CSV runtime:** Stage-level profiling isolated **534.99 s** inside CSV reading and parsing out of a 570.41 s pipeline (0.97× CPU/wall). By Amdahl's Law, downstream compute optimizations cannot exceed 1.066× end-to-end on CSV. On Parquet, decoding fell to **13.45 s** (21.6% of 62.39 s staged runtime, 3.98× CPU/wall), exposing `float64` type conversion (13.02 s), finite masking (11.24 s), and multi-pass NumPy reductions (24.81 s) as the primary bottlenecks.
3. **Single-pass loop fusion accelerates compute 2.44×–2.67×:** Contiguous NumPy (39.50 s CSV, 40.33 s Parquet) performed almost identically to the Pandas/NumPy reference (42.94 s, 39.54 s) because both swept each numeric array seven to eight times. Fusing masks and reductions inside a single-pass Numba `@njit` kernel cut compute time to **16.07 s (CSV, 2.67×)** and **16.23 s (Parquet, 2.44×)**, bounded below by roughly 8 s of `to_float64()` type coercion. Apparent Parquet end-to-end speedups (4.40× and 7.68×) are explicitly rejected as compute claims because unattributed I/O latency dropped from 206.33 s to 15.58 s between runs.
4. **Pointer aliasing and barrier thrashing govern OpenMP behavior:** In single-column native C tests (Workload W3 on `IN_BYTES`), single-thread OpenMP outperformed the serial C kernel by 2.52×–2.82× (0.100–0.115 s vs. 0.283–0.290 s). Source inspection identified C11 strict-aliasing ambiguity on unqualified `Summary *out`, blocking GCC `-O3` register promotion. Relative to single-thread OpenMP, 2–4 thread scaling across 2.0 MB streamed batches remained 1.00×–1.34×, and 8-thread runs degraded 10×–19× (1.152 s Parquet, 2.063 s CSV; Parquet CPU 7.00 s → 19.39 s) due to 268 fork-join barriers, `libgomp` active spin-waiting, and contention with PyArrow and OpenBLAS thread pools.
5. **Columnar projection delivers the largest overall speedup (241.2×):** Selecting 2 of 55 columns (`FLOW_START_MILLISECONDS` and `Label`) in Workload W4 lowered steady-state scan time from **629.56 s** (full CSV) to **2.61 s** (projected Parquet, **25.65 million rows/s**, 0.0 MiB incremental repeat RSS delta), beating full Parquet (17.86 s) by 6.84×.

All numerical paths cleared full-dataset coverage and equivalence checks (2,196 benchmark checks plus 5/5 automated `pytest` tests). Kernel page caches could not be dropped inside the container environment (`warm_or_unknown` cache policy), hardware `perf` counters were unavailable, and CSV repeats in the vectorisation benchmark were interrupted on the third pass. Subsequent code remediations—including the `restrict`/local-scalar aliasing fix, explicit BLAS/OMP pinning, zero-copy PyArrow compute, and spawn-isolated `ProcessPoolExecutor` partition parallelism—are implemented and verified offline, establishing clear operating guidelines for large-scale data pipelines.

---

## Abbreviations and Nomenclature

### Abbreviations and Technical Acronyms

*Table 1: Abbreviations and technical acronyms.*

| Abbreviation | Full Expansion / Meaning |
| :--- | :--- |
| **AVX2** | Advanced Vector Extensions 2 (256-bit x86 SIMD instruction set) |
| **BLAS** | Basic Linear Algebra Subprograms (backed here by OpenBLAS) |
| **CMInDS** | Centre for Machine Intelligence and Data Science, IIT Bombay |
| **CSV** | Comma-Separated Values (row-oriented plain-text tabular format) |
| **DOI** | Digital Object Identifier |
| **DRAM** | Dynamic Random-Access Memory |
| **EPGD** | Executive Post-Graduate Diploma (IIT Bombay AI & ML) |
| **FLOP** | Floating-Point Operation |
| **FMA** | Fused Multiply-Add vector instruction extension |
| **FUSE** | Filesystem in Userspace (Google Drive mount layer in Colab) |
| **GCC** | GNU Compiler Collection (`gcc` 13.3.0) |
| **HPC** | High Performance Computing |
| **I/O** | Input and Output data transfer operations |
| **IEEE-754** | IEEE Standard for Floating-Point Arithmetic |
| **IQR** | Interquartile Range ($Q_3 - Q_1$) |
| **JIT** | Just-In-Time Compilation |
| **MPI** | Message Passing Interface (distributed-memory parallelism standard) |
| **NIDS** | Network Intrusion Detection System |
| **OpenMP** | Open Multi-Processing (shared-memory thread parallelism API) |
| **PMU** | Performance Monitoring Unit (hardware performance counters) |
| **RSS** | Resident Set Size (physical memory held by a process) |
| **SHA-256** | Secure Hash Algorithm 256-bit integrity digest |
| **SIMD** | Single Instruction, Multiple Data execution |
| **SMT** | Simultaneous Multithreading |
| **ULP** | Unit in the Last Place (`float64` spacing at a given magnitude) |
| **USL** | Gunther's Universal Scalability Law |
| **vCPU** | Virtual Central Processing Unit |
| **VM** | Virtual Machine |

### Nomenclature and Mathematical Symbols

*Table 2: Nomenclature and mathematical symbols.*

| Symbol | Definition | Units / Range |
| :--- | :--- | :--- |
| $N, P$ | Number of OpenMP threads or worker processes | Integer (1–8) |
| $T_{\text{ref}}, T_{\text{opt}}$ | Elapsed wall-clock time of reference and optimized paths | Seconds (s) |
| $S(P)$ | Speedup ratio $T_{\text{ref}} / T(P)$ on identical workload and row count | Dimensionless (×) |
| $E(P)$ | Parallel efficiency $S(P) / P$ | Dimensionless (0..1) |
| $p, f$ | Parallelisable fraction $p$; Amdahl's Law idealised serial fraction | Dimensionless |
| $e(P)$ | Karp-Flatt experimentally observed serial fraction | Dimensionless |
| $\alpha, \beta_{\text{USL}}, P^*$ | USL contention coefficient ($\alpha$), coherency penalty ($\beta_{\text{USL}}$), and optimal concurrency $P^*$ | Dimensionless / Threads |
| $I$ | Roofline arithmetic intensity (FLOPs per byte transferred from DRAM) | FLOP/byte |
| $\text{Throughput}$ | Dataset flow ingestion or processing rate | rows/s |
| $\text{CPU / Wall}$ | Ratio of process CPU time (`user + sys`) to elapsed wall time | Ratio (×) |

---

# 1. Project Objective

## 1.1 Problem Statement and Engineering Motivation

Machine learning pipelines for network intrusion detection begin well before gradient updates or decision-tree splits. Tens of millions of captured flow records must be read from storage, checked for truncation or corrupted delimiters, parsed into typed numeric arrays, screened for non-finite anomalies (`NaN`, `+inf`, `-inf`), and reduced into clean descriptive statistics or feature matrices. Because modern processor arithmetic throughput has outpaced memory and storage bandwidth for decades, real-world AI preprocessing pipelines hit **data-movement and serialization bottlenecks** long before saturating arithmetic units.

At the scale of **BigFlow-NIDS Version 2** (66,935,021 flow records × 55 columns, 13.034 GiB in CSV), standard Python workflows hide expensive systems behavior behind convenient calls such as `pd.read_csv()` and Boolean array masking. Without profiling, engineers frequently invest effort optimizing compute loops that occupy a small fraction of runtime, or mistake filesystem cache warming between passes for genuine algorithmic improvement.

This work addresses a focused engineering question:

> *How can a 66.9-million-row network-traffic analytics pipeline be systematically profiled, optimized across compute, memory, and storage tiers on a shared cloud CPU node, and rigorously verified so that every reported speedup is genuine, numerically accurate, and reproducible?*

## 1.2 Alignment and Scope

This project falls under **Optimisation of Data Pipelines for AI/ML Workloads**, targeting high-throughput data ingestion, columnar pruning, cache-aware benchmarking, shared-memory tuning, and partition-level parallelism across the pipeline. Four strict ground rules govern all experiments:

- **Zero Subsampling:** Every headline benchmark processes all 66,935,021 records using memory-bounded 250,000-row streaming (268 batches) so RAM remains flat without shrinking total work.
- **Identical Workload Semantics:** All implementations (`reference`, contiguous NumPy, Numba `@njit`, PyArrow Compute, C11, and OpenMP) compute exact row counts, missing/infinity tallies, finite sum, minimum, and maximum.
- **Kernel vs. End-to-End Separation:** Pure numerical kernels are timed separately from file ingestion so Amdahl's Law limits remain explicit.
- **Correctness Before Performance:** Any execution failing full 66,935,021-row coverage or numerical equivalence tolerances is disqualified from claiming speedup.

Figure 1 summarizes the four-layer pipeline architecture, while Figure 2 shows the top-level project summary panel from the reporting console.

![Figure 1: Four-layer HPC architecture of FlowPulse.](<Diagram/FlowPulse HPC Data Pipeline Architecture (1).png>)

![Figure 2: FlowPulse reporting console project brief overview.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_01_Project_Brief.png>)

*Note: Figure 2 summarizes the workflow into seven conceptual stages and notes a general 10k–500k batch range, whereas the implemented pipeline executes uniformly at 250,000 rows per batch (268 batches) across all 66,935,021 rows.*

## 1.3 Project Objectives

*Table 3: Project objectives and workflow alignment.*

| Objective ID | Engineering Objective | Core HPC Concept Addressed | Report Mapping |
| :---: | :--- | :--- | :--- |
| **O1** | Capture hardware topology, cgroup quotas, and compile-time C11/OpenMP behaviour | Hardware foundations, compiler flags, bandwidth limits | Section 3 |
| **O2** | Verify dataset SHA-256 digests, cross-format schemas, and class counts before timing | Reproducibility and defensive data validation | Section 2.1–2.2 |
| **O3** | Measure unoptimised full-dataset baseline runtimes across CSV and Parquet repeats | Fair serial baselines, median/spread reporting | Section 2.4 |
| **O4** | Decompose pipeline stages and Python call stacks to isolate dominant hotspots | Iterative measure-first profiling methodology | Section 5.1–5.2 |
| **O5** | Implement and evaluate vectorisation/JIT, native C/OpenMP, columnar projection, and parallel I/O | Spatial locality, loop fusion, aliasing, thread/process scaling | Sections 4, 5.3, 6.2–6.4 |
| **O6** | Verify numerical equivalence across every path and retain negative results transparently | IEEE-754 precision, Bailey's reporting rules, CI tests | Sections 6.5, 7 |

---

# 2. Baseline

## 2.1 BigFlow-NIDS Version 2 Dataset and Class Distribution

**BigFlow-NIDS Version 2** (Uddin & Arefin, 2026; CC BY 4.0) is publicly available on Mendeley Data and can be downloaded directly at [https://data.mendeley.com/datasets/nv729tbdgz/2](https://data.mendeley.com/datasets/nv729tbdgz/2) (DOI: `10.17632/nv729tbdgz.2`). The dataset contains **66,935,021 network-flow records** across **55 attributes**: 52 numeric flow features and 3 string/categorical attributes (`IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, and `Attack`), with `PROTOCOL` and binary `Label` also tallied categorically.

From an HPC memory-layout perspective, the dataset enables a controlled comparison between two storage formats. Row-oriented uncompressed CSV (13.034 GiB; 13,995,435,340 bytes) places attributes of a single record adjacently in ASCII text, forcing sequential parsing across every field even when only two columns are requested. Columnar Apache Parquet splits the data into 67 binary files totaling 2.832 GiB (3,040,466,914 bytes—a 78.3% size reduction), arranging values of the same attribute contiguously to exploit spatial locality, hardware prefetching, compression, and column pruning.

Baseline verification confirmed bit-for-bit identical label counts across CSV and Parquet: **36,596,560 Benign flows (54.675%)** and **30,338,461 Attack flows (45.325%)** spanning 31 attack families (32 unique `Attack` strings; complete ledger in Appendix C). Figure 5 visualizes the top attack classes and binary balance.

*Table 4: Structural properties and source repository details of BigFlow-NIDS Version 2.*

| Property | Verified Specification / Measurement |
| :--- | :--- |
| **Dataset Download Link** | [https://data.mendeley.com/datasets/nv729tbdgz/2](https://data.mendeley.com/datasets/nv729tbdgz/2) (DOI: `10.17632/nv729tbdgz.2`) |
| **Total Flow Records** | 66,935,021 (268 streaming batches at 250,000 rows per batch) |
| **Total Attributes** | 55 (52 numeric + `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `Attack`) |
| **Outer Compressed Archive** | 4.86 GiB ZIP · SHA-256 `d7012a3fbfb38b97e994892de7869ada410154715a7e294acd877b00f97e3e4b` |
| **Uncompressed CSV** | 13,995,435,340 bytes (13.034 GiB) · 0 wrong-width rows · 0 parse errors |
| **Parquet Partitions** | 67 files · 3,040,466,914 bytes (2.832 GiB; 78.3% smaller than CSV) |
| **Partition Geometry** | 66 × 1,000,000 rows + 1 × 935,021 rows (1 row group per file; 29.52–62.84 MiB) |
| **Parquet Schema Split** | 14 partitions encode 2 rate columns as `int64` vs. 53 partitions encoded as `double` |
| **Class Totals (CSV = Parquet)** | Benign (`Label=0`): 36,596,560 (54.67%) · 31 Attack classes (`Label=1`): 30,338,461 (45.33%) |

## 2.2 Pre-Benchmark Integrity Validation

Fast code running over truncated archives or misaligned schemas invalidates downstream analysis. After downloading the source archive from [https://data.mendeley.com/datasets/nv729tbdgz/2](https://data.mendeley.com/datasets/nv729tbdgz/2), the validation stage executed four pre-benchmark checks (Figure 3, Figure 4):

1. **Cryptographic Digest Check:** Verified the 4.86 GiB outer archive's SHA-256 digest (`d7012a3fbfb38b97e994892de7869ada410154715a7e294acd877b00f97e3e4b`) and tested nested ZIP readability before extracting CSV and Parquet trees.
2. **Full CSV Schema Scan:** Streamed all 66,935,021 rows (296.78 s), verifying 55 unique headers in exact Parquet column order with zero malformed widths or parse exceptions.
3. **Parquet Footer and Sample Check:** Read metadata across all 67 Parquet partitions (totaling 66,935,021 rows) and sampled 2,000 rows per partition (67/67 passed). Figure 6 plots partition file sizes alongside scan wall times.
4. **Mixed Schema and Non-Finite Value Discovery:** Footer inspection caught an unexpected schema discrepancy: `SRC_TO_DST_SECOND_BYTES` and `DST_TO_SRC_SECOND_BYTES` are typed as `int64` across 14 partitions and `double` across 53 partitions. Full-dataset baseline tallies (`Table 5`) revealed 450,775 `NaN` values and 723,823 `+inf` values in `SRC_TO_DST_SECOND_BYTES`, plus 1,174,598 `+inf` values in `DST_TO_SRC_SECOND_BYTES` (65,760,423 finite entries each; all remaining 50 numeric columns contain zero non-finite entries). Reading Parquet partition-by-partition with explicit `float64` conversion prevents multi-file Arrow schema conflicts.

*Table 5: Non-finite value counts and cross-format numerical consistency across numeric columns.*

| Numeric Column Scope | Rows Seen | Null / NaN | +inf | -inf | Finite Count | CSV vs. Parquet Consistency |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `SRC_TO_DST_SECOND_BYTES` | 66,935,021 | 450,775 | 723,823 | 0 | 65,760,423 | Counts/Min/Max bit-exact; Sum diff 2.4e-16 rel |
| `DST_TO_SRC_SECOND_BYTES` | 66,935,021 | 0 | 1,174,598 | 0 | 65,760,423 | Counts/Min/Max bit-exact; Sum diff 1.3e-16 rel |
| `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS`, `L7_PROTO` | 66,935,021 | 0 | 0 | 0 | 66,935,021 | Counts/Min/Max bit-exact; Sum diff 2.9e-16–4.8e-16 rel |
| Remaining 47 Numeric Columns (376 fields) | 66,935,021 | 0 | 0 | 0 | 66,935,021 | 376 / 376 bit-for-bit identical |

To avoid repeating the 13.03 GiB archive extraction during subsequent runs, the validation pipeline was extended with an idempotent under-5 s header and Parquet-footer check when extracted files are already present on Drive.

![Figure 3: BigFlow-NIDS v2 ingestion lifecycle from SHA-256 verification to 32-class validation.](<Diagram/BigFlow-NIDS v2 Data Lifecycle Infographic (1).png>)

![Figure 4: FlowPulse reporting console view confirming dataset integrity and archive validation.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_03_Dataset_and_Integrity.png>)

![Figure 5: Verified BigFlow-NIDS v2 top-15 attack classes and binary class balance.](<../v1_BigFlow_NIDS_HPC/results/publication_charts/fig01_dataset_class_distribution.png>)

![Figure 6: Parquet partition file size profile (top) and per-partition scan wall times (bottom).](<../v1_BigFlow_NIDS_HPC/results/publication_charts/fig02_parquet_partition_profile.png>)

## 2.3 Workload Definitions

To prevent misleading comparisons across operations with different column counts or compute scope, four explicit workload contracts (`Table 6`) define exact work per experiment across the benchmarking suite.

*Table 6: Workload definitions isolating ingestion, compute, threading, and projection effects.*

| Workload | Stage / Scope | Column & Computation Scope | Streaming Geometry |
| :--- | :---: | :--- | :--- |
| **W1: Full Baseline Analytics** | Baseline & Profiling | All 55 columns (52 numeric summaries + 3 categorical/label tallies) | 268 batches × 250,000 rows |
| **W2: Multi-Implementation Numeric** | Vectorisation & MP | Identical numeric summary semantics across all 52 numeric columns (`reference`, `vectorised`, `numba`, `pyarrow_compute`, `ProcessPoolExecutor`) | 268 batches or 67 partitions |
| **W3: Single-Column Native Kernel** | Parallel OpenMP | Mergeable numeric reduction on one contiguous `double` column (`IN_BYTES`, ~511 MiB) in Python, serial C, and OpenMP C | 268 batches / 511 MiB RAM |
| **W4: Storage & Projection Scans** | I/O Benchmarks | Full-row scans reading all 55 columns vs. 2 projected columns (`FLOW_START_MILLISECONDS`, `Label`) across CSV and Parquet | 268 batches / 67 partitions |

## 2.4 Unoptimised Full-Dataset Baseline

A reliable performance baseline requires separating cold first-pass I/O effects from steady-state repeats and tracking process CPU time to expose hidden multi-threading inside standard libraries. Figure 7 illustrates the three-step foundation workflow (`Environment Setup → Dataset Validation → Baseline`). In the unoptimised baseline, CSV was streamed via `pandas.read_csv(..., chunksize=250_000)` and Parquet via `ParquetFile.iter_batches(batch_size=250_000, use_threads=True)`. Both initial passes (`Table 7`) and repeated steady-state runs (`Table 8`, Figure 8, Figure 9) were recorded.

*Table 7: First-run full-dataset baseline timing and resource comparison.*

| Format | Wall Time (s) | Throughput (rows/s) | Process CPU (s) | CPU / Wall | Peak Sampled RSS (GiB) | Input Size (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CSV** | 675.73 | 99,055 | 655.23 | 0.97× | 0.447 | 13.034 |
| **Parquet (`use_threads=True`)** | 332.25 | 201,457 | 216.80 | 0.65× | 0.905 | 2.832 |

*Table 8: Repeated full-dataset baseline measurements across CSV and Parquet.*

| Format & Repeat Set | Individual Runs (s) | Mean (s) | Median (s) | Std Dev (s) | Median Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CSV (n=3)** | 737.51, 784.61, 792.58 | 771.57 | **784.61** | 29.77 | 85,310 rows/s |
| **Parquet Series 1 (n=3)** | 163.40, 124.70, 124.18 | 137.42 | **124.70** | 22.50 | 536,768 rows/s |
| **Parquet Series 2 (n=3)** | 125.86, 123.81, 122.92 | 124.20 | **123.81** | 1.51 | **540,622 rows/s** |

**Baseline Disclosures:**
1. **Confounded Library Concurrency (0.97× vs. 1.52× CPU/Wall):** During steady-state Parquet repeats, process CPU averaged 188.4 s against 123.8 s wall time (1.52×), proving PyArrow's C++ reader decoded columns across multiple internal threads (`use_threads=True`) while `pandas.read_csv` executed single-threaded (0.97×). The 6.29×–6.34× Parquet lead therefore reflects *both columnar storage and implicit multi-threaded decoding*. To decouple those two variables in future runs, the updated baseline adds an explicit single-threaded `Parquet_1T` (`use_threads=False`) control.
2. **Repeat Log Preservation:** During execution, a duplicate repeat cell overwrote the CSV repeat rows in the summary file under the same timestamp, leaving CSV's three repeat timings preserved in execution stdout while Parquet Series 2 was persisted in the CSV table. The updated baseline removes the duplicate cell and checkpoints after every iteration.

![Figure 7: Three-stage pre-optimization workflow from setup through W1 baseline benchmarking.](<Diagram/Pre-Optimization Foundation Workflow (1).png>)

![Figure 8: W1 baseline runtime, throughput, and CPU-to-wall concurrency ratios across formats.](<../v1_BigFlow_NIDS_HPC/results/publication_charts/fig03_baseline_csv_vs_parquet.png>)

![Figure 9: FlowPulse reporting console baseline W1 comparison panel.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_05_Baseline.png>)

*Note: Figure 9 displays CSV (784.61 s) vs. Parquet Series 1 median (124.70 s, 6.29×) from notebook stdout, while the persisted repeat summary captures Parquet Series 2 (123.81 s, 6.34× vs. CSV).*

---

# 3. Hardware Specifications

## 3.1 Execution Environment and Toolchain

Because absolute performance numbers only make sense alongside exact hardware topology and software toolchain versions, the initial environment setup recorded the container Linux kernel, cgroup v2 resource limits, CPU affinity, RAM headroom, active BLAS library, compiler version, and deterministic C/OpenMP smoke-test checksums before reading any flow records (`Table 9`, Figure 10, Figure 11).

*Table 9: Execution environment hardware, container limits, and software toolchain.*

| Subsystem | Recorded Specification | Verification / Notes |
| :--- | :--- | :--- |
| **Platform & OS** | Google Colab VM · Ubuntu 24.04.1 LTS (`Linux-6.6.159+-x86_64`) | Single shared cloud VM; CPU-only execution |
| **CPU & Affinity** | 8 logical CPUs (`x86_64 Haswell` target); OS affinity `[0..7]` | All 8 logical CPUs visible to process |
| **Cgroup v2 Quotas** | `cpu.max = "max 100000"` · `memory.max = "max"` | Uncapped container CPU and RAM quotas |
| **System Memory** | 54,750,392,320 bytes (51.0 GiB / 54.75 GB); 53.14 GB free | Exceeds 511 MiB single-column array buffer |
| **Storage Capacity** | 242.49 GB total (194.56 GB free at startup) | Google Drive FUSE mount + `/content/` local SSD |
| **C Compiler & OpenMP** | `gcc` 13.3.0 (Ubuntu 24.04.1) · OpenMP `_OPENMP = 201511` | `omp_get_max_threads() = 8` |
| **Smoke Test Verification** | `-O2 -std=c11 -Wall -Wextra -pedantic (± -fopenmp)` over `n = 1,000,000` | Checksum 47,999,055 exact across Serial, 4T, 8T |
| **Python & Core Stack** | Python 3.13.18, `numpy` 2.1.3, `pandas` 2.2.3, `pyarrow` 23.0.1, `numba` 0.61.2, `scipy` 1.16.3, `pytest` 8.4.2 | Pinned in `requirements.txt` (`libscipy_openblas` 0.3.27) |
| **Profiling & MPI Tools** | `vmstat` available; `perf`, `iostat`, `pidstat` unavailable; Open MPI 4.1.6 present (`mpi4py` absent) | Single-node shared-memory scope (no MPI run) |

![Figure 10: Colab 8-vCPU testbed architecture, native library thread pools, and dual storage tiers.](<Diagram/Colab Execution Testbed Infographic.png>)

![Figure 11: FlowPulse reporting console execution environment and toolchain panel.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_04_Environment.png>)

## 3.2 Intra-Process Thread-Pool Architecture and BLAS Pinning

When multiple native C/C++ libraries share one Python process, uncoordinated thread pools compete for the same 8 logical vCPUs. During environment capture, `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` were unset (`null`), leaving OpenBLAS (`pthreads`) at its default 8-thread pool while PyArrow spawned internal reader threads (`use_threads=True`) and GNU `libgomp` initialized OpenMP worker teams.

To enforce clean thread isolation in the updated codebase, every benchmark pins `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `NUMEXPR_NUM_THREADS=1` before importing NumPy or Pandas, and additionally pins `OMP_NUM_THREADS=1` outside the explicit OpenMP sweep.

## 3.3 Storage and Cache-Control Protocol

Execution on Colab spans two storage tiers (`Figure 10`):
1. **Google Drive FUSE Mount:** Stores the 13.034 GiB CSV, 2.832 GiB Parquet tree, and persistent artifacts. Reading across the network-backed FUSE boundary produces sharp first-pass latency drops between initial traversal and steady-state repeats (332.25 s → 123.81 s in Baseline W1; 143.34 s → 17.86 s in I/O Scan W4).
2. **Colab Local SSD Scratch:** Staging the 67 Parquet files once into `/content/bigflow_cache/parquet/` isolates Drive network variance from CPU decode and compute benchmarks across optimization stages.

**Cache-Control Protocol:** Because unprivileged containers forbid dropping Linux kernel page caches (`/proc/sys/vm/drop_caches`), **no run is reported as cold-cache**. All measurements are explicitly documented under a `warm_or_unknown` cache policy, first runs are tabulated separately from repeat medians, and benchmark stages execute strictly one after another.

## 3.4 Roofline Baseline and Hardware Counter Constraints

Evaluating whether a kernel is compute-bound or memory-bandwidth-bound hinges on the Roofline model, comparing hardware DRAM bandwidth and peak floating-point throughput against a kernel's arithmetic intensity ($I$). Because Linux `perf` hardware PMU counters (`LLC-load-misses`, hardware memory bytes transferred) are disabled in Colab containers, Roofline placement in Section 5.2 relies on exact analytical arithmetic intensity ($I$) and memory-sweep ratios without fabricating unmeasured hardware bandwidth figures. To enable empirical STREAM Triad calibration on bare-metal hosts, the environment-setup module includes a `lscpu`/cache-topology collector plus a compiled C11/OpenMP **STREAM Triad** microbenchmark (`a[i] = b[i] + scalar * c[i]`, working set 384 MB exceeding L3 cache, compiled with `#define _POSIX_C_SOURCE 200809L`, `-O3 -march=native -std=c11 -fopenmp`).

---

# 4. Approach

HPC optimization balances two physical levers: **improving data locality** (keeping values in registers or cache lines and pruning unnecessary disk reads) and **matching parallelism granularity to hardware cost** (vector SIMD, shared-memory threads, or independent processes). Guided by Section 5.1 profiling—where CSV ingestion spent 93.8% of time in text parsing while Parquet shifted remaining runtime into dynamic type conversion and multi-pass reductions—four optimization stages were implemented. Since all 66.9M flows fit on a single 51.0 GiB node, distributed MPI was intentionally left out of scope to avoid network serialization overhead.

## 4.1 Vectorisation, Loop Fusion, and Arrow Compute

Workload W2 tests four ways of computing identical 52-column statistics across 66,935,021 rows (`Figure 12`, `Figure 13`):

1. **Multi-Pass Pandas/NumPy (`reference`):** Converts each batch column via `pd.to_numeric(..., errors='coerce').to_numpy(dtype='float64')`, allocates a filtered heap copy `arr[np.isfinite(arr)]`, and calls six separate NumPy reductions (`isnan`, `isposinf`, `isneginf`, `sum`, `min`, `max`).
2. **Explicit Contiguous NumPy (`vectorised`):** Wraps arrays with `np.ascontiguousarray(..., dtype=np.float64)` before executing the same multi-pass mask and reduction sequence to test whether contiguous memory layout alone improves NumPy throughput.
3. **Fused Single-Pass Kernel (`numba`):** Compiles `_numba_scan(a)` via `@njit(cache=False)`, fusing `isnan`, `isinf`, finite count, sum, minimum, and maximum into a **single register-resident sequential sweep** with zero temporary heap arrays.
4. **Zero-Copy Arrow Extension (`pyarrow_compute`):** Added during post-run repository hardening to remove the 7.76–8.23 s `to_float64()` coercion floor (`Table 14`), applying `pc.cast(col, pa.float64(), safe=False)`, `pc.is_nan`, `pc.is_inf`, `pc.filter`, and `pc.min_max` directly on Arrow `RecordBatch` buffers without `batch.to_pandas()`.

![Figure 12: Memory-traffic contrast between multi-pass NumPy sweeps, fused single-pass kernels, and Arrow.](<Diagram/Kernel Memory-Traffic Optimization Infographic (1).png>)

![Figure 13: Explicit float64 conversion overhead (left) and peak RSS memory across implementations (right).](<../v1_BigFlow_NIDS_HPC/results/publication_charts/fig06_vectorisation_conversion_and_memory.png>)

## 4.2 Native C11 Kernel and OpenMP Parallelisation

Workload W3 isolates pure native numerical throughput on a single contiguous `double` column (`IN_BYTES`, 66,935,021 elements, ~511 MiB), compiled with GCC 13.3.0 (`-O3 -std=c11 -fPIC -shared ± -fopenmp -lm`) into shared libraries invoked via `ctypes`.

Inspection of `src/parallel_kernel.c` exposed a subtle compiler hazard in the baseline `summary_serial` routine: mutating `Summary *out` on every element without `restrict` forced GCC to treat `out` as potentially aliasing `const double *x`, preventing register promotion. The remediated source retains `summary_serial_aliasing_baseline` for reproducible compiler comparison alongside the fixed local-scalar `summary_serial`:

```c
/* Preserved baseline: unqualified Summary *out blocks register promotion */
void summary_serial_aliasing_baseline(const double *x, size_t n, Summary *out) {
    init_summary(out);
    for (size_t i = 0; i < n; ++i) add_value(out, x[i]);
    if (out->finite_count == 0) { out->min_value = NAN; out->max_value = NAN; }
}

/* Fixed serial reference: restrict + local scalars match OpenMP(t=1) register allocation */
void summary_serial(const double * restrict x, size_t n, Summary * restrict out) {
    uint64_t rows = 0, nan_count = 0, posinf_count = 0, neginf_count = 0, finite_count = 0;
    double sum = 0.0, min_value = INFINITY, max_value = -INFINITY;
    for (size_t i = 0; i < n; ++i) {
        double v = x[i];
        rows++;
        if (isnan(v)) nan_count++;
        else if (isinf(v)) { if (v > 0) posinf_count++; else neginf_count++; }
        else {
            finite_count++; sum += v;
            if (v < min_value) min_value = v;
            if (v > max_value) max_value = v;
        }
    }
    out->rows = rows; out->nan_count = nan_count; out->posinf_count = posinf_count;
    out->neginf_count = neginf_count; out->finite_count = finite_count; out->sum = sum;
    out->min_value = (finite_count == 0) ? NAN : min_value;
    out->max_value = (finite_count == 0) ? NAN : max_value;
}
```

Beyond streamed CSV/Parquet runs (1, 2, 4, 8 threads), the extended OpenMP scaling harness adds in-memory 511 MiB strong scaling (`[1, 2, 3, 4, 6, 8]` threads), weak scaling (8M doubles/thread), Karp-Flatt/USL fitting, and clean subprocess sweeps isolating `OMP_WAIT_POLICY` (`ACTIVE` vs. `PASSIVE`), `OMP_PROC_BIND`, and batch granularity (250k, 4M, 66.9M single-shot).

## 4.3 Columnar Storage and Column Projection

Workload W4 directly eliminates the 93.8% parsing wall by evaluating four scan configurations (`Figure 14`):
1. `CSV_all_columns`: Reads and parses all 55 fields across 13.034 GiB.
2. `CSV_selected_columns`: Calls `pd.read_csv(..., usecols=['FLOW_START_MILLISECONDS', 'Label'])`, skipping Pandas Series construction for 53 attributes while still scanning all 13.034 GiB of raw CSV bytes to tokenize delimiters.
3. `Parquet_all_columns`: Decodes all 55 columns across the 67 binary files (2.832 GiB).
4. `Parquet_selected_columns`: Reads Parquet footers (`columns=['FLOW_START_MILLISECONDS', 'Label']`) and seeks directly to 2 compressed column chunks, skipping 53 columns entirely on disk.

![Figure 14: Row-oriented CSV parsing vs. Parquet columnar pruning for 2-column analytics.](<Diagram/CSV vs Parquet_ 241.2× Faster Scans.png>)

## 4.4 Partition-Parallel Multiprocessing Pipeline

Because OpenMP accelerated only a sub-2.6% single-column C loop while file decoding and Pandas coercion remained serial, the updated I/O pipeline pairs `src/partition_worker.py` with a coarse-grained **`ProcessPoolExecutor` pipeline** distributing all 67 Parquet partitions across independent worker processes (`Figure 15`):

- **Spawn Isolation & Thread Pinning:** Workers launch via `multiprocessing.get_context("spawn")` to avoid Linux `fork`-after-PyArrow-threads deadlocks, pinning `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and PyArrow `use_threads=False` inside each child process.
- **Associative Reduction:** Workers sweep 1, 2, 4, and 8 processes over local SSD partitions, returning compact per-partition summary tuples to the parent for associative count/sum/min/max reduction across all 66,935,021 rows (verified offline; empirical multi-worker runs are listed in Future Work, Section 7.4).

![Figure 15: Spawn-isolated ProcessPoolExecutor pipeline distributing 67 Parquet partitions.](<Diagram/Parallel Data Pipeline Architecture.png>)

---

# 5. Performance Analysis

## 5.1 Stage-Level Profiling and Bottleneck Isolation

Before writing any optimization kernel, stage profiling decomposed CSV and Parquet W1 pipelines across four measurements: raw sequential 16 MiB byte reads, isolated format read/parse vs. read/decode loops, stage timers, and `cProfile` call-stack sampling alongside an 8,000,000-element `np.sum(probe * probe)` RAM bandwidth probe (median 0.02606 s over 8 iterations). `Table 10`, Figure 16, Figure 17, and Figure 18 summarize where time actually goes.

*Table 10: Stage-level profiling timings and CPU-to-wall concurrency ratios.*

| Stage | CSV Wall (s) | CSV CPU (s) | CSV CPU/Wall | Parquet Wall (s) | Parquet CPU (s) | PQ CPU/Wall | Diagnostic Observation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `raw_sequential_io_scan` | 162.81 | 7.04 | 0.043× | 157.50 *(sum 67)* | 3.12 | 0.020× | Unbuffered 16 MiB byte read (81.98 MiB/s CSV) |
| `read_parse` / `read_decode` | **534.99** | 517.42 | 0.97× | 13.45 | **53.49** | **3.98×** | **93.8%** of CSV staged E2E; PyArrow MT decode |
| `conversion` | 8.83 | — | — | 13.02 | — | — | Parquet covers `batch.to_pandas()` + `to_numeric()` |
| `finite_mask` | 14.27 | — | — | 11.24 | — | — | Allocates filtered `a[np.isfinite(a)]` heap copy |
| `reductions_merge` | 25.81 | — | — | 24.81 | — | — | Runs 6 NumPy reductions (`isnan`, `±isinf`, `sum`, `min`, `max`) |
| `staged_end_to_end` | 570.41 | 552.77 | 0.97× | 62.39 | **112.97** | **1.81×** | Unattributed = 521.51 s (91.4%) CSV, 13.31 s PQ |

**Core Profiling Findings:**
- **CSV Parse Wall (93.8%):** Raw sequential reads pulled 13.034 GiB of CSV bytes in 162.81 s, yet `read_parse` took **534.99 s** (93.8% of 570.41 s) at 0.97× CPU/wall. Single-threaded ASCII tokenization and float parsing dominate CSV runtime.
- **Parquet Shifts the Bottleneck to Python Compute:** PyArrow multi-threaded C++ decoding (3.98× CPU/wall) compressed reading to **13.45 s** (21.6%), leaving conversion (13.02 s), finite masking (11.24 s), and multi-pass reductions (24.81 s) responsible for **78.7%** of remaining Parquet runtime.
- **`cProfile` Stack Inspection:** In 250,000-row CSV chunks (0.100 s compute), `to_numpy` (0.035 s), `asarray` (0.021 s), and `ufunc.reduce` (0.017 s) led CPU cost; in 100,000-row Parquet chunks (0.058 s), `to_numpy` (0.022 s), `Series.__init__` (0.010 s), and `table_to_dataframe` (0.008 s) dominated.
- **Profiler Instrumentation Fixes:** Code auditing flagged five bookkeeping flaws in the initial profiler (label swap between reduction and mask timers, keeping 52 arrays simultaneously live at ~200 MiB, 55 vs. 52 column mismatch in staged timing, 250k vs. 100k `cProfile` size mismatch, and missing staged RSS). All five are corrected in the updated profiling harness.

![Figure 16: Proportional CSV (570.4 s) vs. Parquet (62.4 s) pipeline stage anatomy.](<Diagram/Stage-Level Profiling_ CSV vs Parquet Bottlenecks.png>)

![Figure 17: Stage decomposition timings (left) and CPU-to-wall concurrency ratios (right).](<../v1_BigFlow_NIDS_HPC/results/publication_charts/fig04_profiling_stage_decomposition.png>)

![Figure 18: FlowPulse reporting console profiling and stage decomposition panel.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_06_Profiling_and_Stages.png>)

*Note: In Figure 18, the 91.43% headline reflects staged unattributed time (521.51 s / 570.41 s) versus 93.8% for isolated CSV read/parse (534.99 s); the lower Roofline graphic is an illustrative reference curve, as hardware `perf` PMU counters were unavailable.*

## 5.2 Analytical Methodology and Theoretical Bounds

All optimization work follows an iterative measure-first cycle (`Figure 19`): *model theoretical ceilings → measure with warmup and spread → isolate limiting stage → modify one variable and verify equivalence*. Four quantitative bounds frame our results cleanly.

### 1. Roofline Arithmetic Intensity (`Figure 20`)
Evaluating `NaN`, `±inf`, count, sum, minimum, and maximum requires roughly 4 scalar operations per 8-byte IEEE-754 `double`. In a register-fused single sweep (`numba` or C), arithmetic intensity ($I$) is bounded by:

$$I_{\text{fused}} \approx \frac{4\ \text{ops}}{8\ \text{bytes}} = 0.50\ \text{FLOP/byte}$$

In seven-to-eight-pass NumPy (`reference` / `vectorised`), repeated array scans and temporary heap allocations depress effective intensity to:

$$I_{\text{multipass}} \approx 0.08\text{–}0.15\ \text{FLOP/byte}$$

Both sit well left of modern x86_64 AVX2 ridge points ($I^* \approx 4\text{–}10\ \text{FLOP/byte}$). Thus, kernel optimization succeeds solely by eliminating redundant DRAM transfers rather than raising peak FLOP/s.

### 2. Amdahl's Law End-to-End Ceiling
When sequential parsing accounts for $1 - p \approx 0.938$ ($p \approx 0.062$) of CSV runtime, Amdahl's Law caps total CSV pipeline speedup even under instantaneous compute ($T_{\text{compute}} \to 0$):

$$S_{\max}(p) = \frac{1}{1 - p} = \frac{1}{1 - 0.062} \approx 1.066\times$$

For single-column `IN_BYTES` (Workload W3), where the kernel occupies $p < 0.026$, end-to-end speedup is likewise bounded below 1.03× regardless of thread count.

### 3. Karp-Flatt Metric & Universal Scalability Law (USL)
Because real shared-memory execution suffers contention ($\alpha$) and cache/synchronization overhead ($\beta_{\text{USL}}$), we extend Amdahl's ideal serial fraction with Karp-Flatt $e(P)$ and Gunther's USL capacity $C(P)$:

$$e(P) = \frac{1/S(P) - 1/P}{1 - 1/P}$$

$$C(P) = \frac{P}{1 + \alpha(P - 1) + \beta_{\text{USL}}\, P(P - 1)}, \qquad P^* = \sqrt{\frac{1 - \alpha}{\beta_{\text{USL}}}}$$

Rising $e(P)$ values signal growing synchronization drag, while positive $\beta_{\text{USL}}$ predicts the retrograde collapse point ($P^* < 8$) observed empirically at 8 OpenMP threads.

### 4. Benchmark Reporting Checklist (`Table 11`)

*Table 11: Methodological reporting and experimental fairness checklist.*

| Reporting Rule | Applied Engineering Practice |
| :--- | :--- |
| **Fair Serial Baseline** | Caught pointer aliasing in `summary_serial`; measured OpenMP relative to `OMP(t=1)` and fixed `src/parallel_kernel.c` with `restrict` and local scalars. |
| **Medians & Spread Reporting** | Reported `n=3` means, medians, and standard deviations (`IQR` and `P95` added in updates); first runs always separated. |
| **Separate Kernel vs. E2E Scope** | Tabulated pure kernel times alongside full pipeline timings across Workloads W2 and W3. |
| **Reject Confounded Wins** | Disallowed raw 4.40× and 7.68× Parquet end-to-end speedups caused by 206.33 s → 15.58 s unattributed I/O drops. |
| **Proper Scaling Axes** | Plotted strong scaling on log-log axes with ideal $1/P$ slope alongside linear efficiency (0..1). |
| **Preserve Negative Outcomes** | Retained CSV Numba (0.941×), NumPy `vectorised` (1.003×), and 8-thread OpenMP collapse (0.14×–0.27×) with full diagnosis. |

![Figure 19: Four-step measure-first HPC loop linking Roofline bounds, repeats, USL, and audit rules.](<Diagram/Measure-First HPC Performance Loop.png>)

![Figure 20: Conceptual Roofline placement of multi-pass NumPy and fused Numba/C kernels.](<Diagram/Roofline Model_ Breaking Through the Memory Wall.png>)

## 5.3 Root-Cause Performance Diagnostics

### 5.3.1 Confounded Parquet Speedups in Vectorisation Benchmarks
Comparing raw Parquet end-to-end times in W2 (245.87 s `reference` vs. 55.91 s `vectorised` vs. 32.01 s `numba`) yields superficial 4.40× and 7.68× ratios (`Figure 21`). Splitting each pass into instrumented compute and unattributed I/O proves otherwise: `vectorised` compute (40.33 s) was slightly slower than `reference` (39.54 s, 0.98×), yet `unattributed_seconds` fell by 190.75 s (206.33 s → 15.58 s) purely from initial Drive FUSE cache warm-up. Only the 2.44×–2.67× compute-stage reduction is attributable to Numba.

![Figure 21: Decomposition exposing why Parquet 4.40× and 7.68× E2E ratios are confounded.](<Diagram/Exposing Confounded Parquet Speedups.png>)

### 5.3.2 Multi-Pass NumPy Traffic and the `to_float64` Floor
Both `reference` and `vectorised` call `to_float64()`, allocate `arr[np.isfinite(arr)]`, and execute six separate NumPy reductions (`7–8` traversals × 52 columns × 268 batches ≈ 167 GB of array sweeps), so `np.ascontiguousarray()` yields no speedup (39.50 s CSV, 40.33 s Parquet). Numba fuses all checks into one register pass (~32 s → ~8 s pure loop time), yet `to_float64()` coercion alone uses **8.23 s (CSV)** and **7.76 s (Parquet)** inside the timed compute boundary (`Table 14`), bounding instrumented gains at 2.67× and 2.44×.

### 5.3.3 C11 Pointer Aliasing in `src/parallel_kernel.c`
In the OpenMP benchmark (W3), single-thread OpenMP outperformed `C_serial` by **2.52× (CSV: 0.1149 s vs. 0.2897 s)** and **2.82× (Parquet: 0.1003 s vs. 0.2830 s)**, distorting Amdahl serial fractions below zero (-0.231, -0.422). Inspecting `src/parallel_kernel.c` (`Figure 22`) traced this directly to C11 strict-aliasing rules: passing unqualified `Summary *out` into `add_value()` forced GCC `-O3` to reload and store struct `double` accumulators from memory on every element, whereas `summary_openmp` accumulated in stack-local scalars held in XMM registers. Judged fairly against `OMP(t=1)`, true 2–4 thread scaling across streamed chunks was 1.00×–1.34×.

![Figure 22: C11 strict-aliasing memory reloads in serial C vs. register-promoted restrict fix.](<Diagram/OpenMP Aliasing Bug_ Before and After Fix.png>)

### 5.3.4 Mechanics of the 8-Thread OpenMP Collapse
At 8 threads, kernel wall time rose **10×–19×** (0.118 s → 1.152 s Parquet median; 0.105 s → 2.063 s CSV median) while Parquet **process CPU surged from 7.00 s (4T) to 19.39 s (8T)** (`Figure 23`). Each 250,000-row chunk is only 2.0 MB (~0.37 ms of 1-thread compute), entered 268 times. Synchronizing 8 GNU `libgomp` threads 268 times over sub-millisecond slices while sharing 8 logical CPUs (4 physical cores × 2 SMT threads) alongside active PyArrow (`use_threads=True`) and OpenBLAS thread pools triggers severe oversubscription and `ACTIVE` busy-wait spinning. Similarly, in the I/O scan benchmark, `Parquet_all_columns` dropped 8.0× after its first cold Drive pass (143.34 s → 17.86 s) due to FUSE page caching.

![Figure 23: Schematic of the 8-thread collapse via 268 barrier entries and thread oversubscription.](<Diagram/Why Eight OpenMP Threads Collapse 10×–19×.png>)

---

# 6. Results and Observations

## 6.1 Consolidated Performance Summary and Metric Reconciliation

Figure 24 displays the consolidated metrics overview from the reporting console. Because the console captures first-run snapshot tables for quick inspection whereas this report anchors headline findings on `n=3` steady-state repeat medians and causal attribution, `Table 12` reconciles every key value side by side.

![Figure 24: FlowPulse reporting console consolidated metrics overview panel.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_02_Overview_and_KPIs.png>)

*Table 12: Reconciliation between first-run console summary values and repeated-median metrics.*

| Metric / Topic | First-Run Console Snapshot | Audited Report Value | Engineering Reconciliation |
| :--- | :--- | :--- | :--- |
| **Parquet 2-Col vs. Full CSV** | 186.8× (553.6s → 2.96s) | **241.2×** (629.56s → 2.61s) | Console reflects first run; report uses `n=3` steady-state medians. |
| **Parquet 2-Col vs. PQ 55-Col** | 48.4× (143.3s → 2.96s) | **6.84×** (17.86s → 2.61s) | First-pass PQ 55-col included Drive FUSE warm-up (143.3s → 17.86s). |
| **Peak Scan Throughput** | 22,585,379 rows/s | **25,647,999 rows/s** | First run (2.964 s) vs. repeat median (2.610 s) on 66,935,021 rows. |
| **Baseline Repeat Ratio** | 6.29× (784.61s / 124.70s) | 6.34× (784.61s / 123.81s) | Console uses Parquet Series 1 (124.70 s); Series 2 median is 123.81 s. |
| **Vectorisation Compute** | 4.40× (`vec`), 7.68× (`numba`) | **2.44× PQ / 2.67× CSV compute** | Raw E2E ratios rejected (`unattributed_seconds` fell 206.33 s → 15.58 s). |
| **OpenMP 4-Thread** | 3.77× (94.4% eff) | **2.43× PQ repeat / 1.00×–1.34× vs OMP(1T)** | Console compares against aliased `C_serial` (fixed in `parallel_kernel.c`). |
| **Equivalence Check Count** | 416 / 416 | **1,664 / 1,664** | 416 = 52 cols × 8 metrics per pair across 4 format-candidate pairs. |

## 6.2 Vectorisation and Compiled Compute Results

Full-dataset W2 benchmarks (52 numeric columns × 66,935,021 rows) appear in `Table 13`, `Table 14`, Figure 25, and Figure 26.

*Table 13: Full-dataset vectorisation and compiled kernel comparison across formats.*

| Format | Implementation | Wall (s) | E2E Rows/s | Process CPU (s) | Compute Stage (s) | Unattributed (s) | Peak RSS (MiB) | E2E Speedup | Compute Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CSV** | `reference` | 571.59 | 117,102 | 548.37 | 42.94 | 528.65 | 573 | 1.000× | 1.000× |
| **CSV** | `vectorised` | 570.12 | 117,405 | 550.88 | 39.50 | 530.61 | 575 | 1.003× | 1.087× |
| **CSV** | `numba` | 607.21 | 110,233 | 587.21 | **16.07** | 591.14 | 561 | **0.941×** | **2.672×** |
| **Parquet** | `reference` | 245.87 | 272,241 | 127.98 | 39.54 | **206.33** | 839 | 1.000× | 1.000× |
| **Parquet** | `vectorised` | 55.91 | 1,197,253 | 109.77 | 40.33 | 15.58 | 866 | 4.398× *(conf.)* | 0.981× |
| **Parquet** | `numba` | 32.01 | 2,091,041 | 87.68 (2.74×) | **16.23** | 15.78 | 867 | 7.681× *(conf.)* | **2.437×** |

*Table 14: Isolated floating-point coercion overhead microbenchmark.*

| Format | Total Wall (s) | Explicit `to_float64()` (s) | I/O + Parse + Iteration (s) | Rows / s | Peak RSS (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CSV** | 622.05 | **8.23** | 613.82 | 107,604 | 1,053 |
| **Parquet** | 23.66 | **7.76** | 15.90 | 2,829,534 | 866 |

**Observations:**
- **Format-Invariant Loop Fusion:** Numba achieved almost identical compute wall time on CSV (**16.07 s**, 2.672×) and Parquet (**16.23 s**, 2.437×), with `to_float64()` conversion (~8 s) accounting for half of the remaining compute floor.
- **CSV Amdahl Neutrality & Repeat Interrupt:** With >91% of CSV runtime inside parsing, end-to-end CSV gains remained flat (1.003× `vectorised`, 0.941× `numba`). Repeat execution in W2 encountered `KeyboardInterrupt` during CSV repeat 3/3 (after two completed CSV reference passes at 652.93 s and 668.07 s); the updated harness executes Parquet repeats first and adds `pyarrow_compute`.

![Figure 25: Compute vs. unattributed split (left) and compute vs. E2E speedups (right).](<../v1_BigFlow_NIDS_HPC/results/publication_charts/fig05_vectorisation_compute_vs_e2e.png>)

![Figure 26: FlowPulse reporting console vectorisation and compiled compute panel.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_07_Vectorisation.png>)

*Note: In Figure 26, 416/416 reflects checks per format-candidate pair (1,664 total), and raw 4.40× / 7.68× Parquet E2E ratios reflect unattributed I/O variance rather than compute gain (true compute speedup: 2.44×).*

## 6.3 Native C and OpenMP Scaling Results

`Table 15`, Figure 27, Figure 28, and Figure 29 report initial passes and `n=3` repeats across Python, aliased `C_serial`, and OpenMP (`1, 2, 4, 8` threads) on `IN_BYTES` (66,935,021 elements).

*Table 15: Native C11 and OpenMP single-column thread scaling measurements.*

| Format | Impl | Threads | 1st Kernel (s) | Med Kernel (s) ± SD | vs. Aliased `C_ser` (1st / Med) | Fair vs. `OMP 1T` (1st / Med) | 1st E2E (s) | Med E2E (s) ± SD | Med CPU (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CSV** | Python | 1 | 0.7476 | 0.6471 ± 0.0382 | 0.39× / 0.45× | 0.15× / 0.21× | 192.34 | 139.09 ± 12.97 | 118.24 |
| **CSV** | `C_serial` *(aliased)* | 1 | 0.2897 | 0.2893 ± 0.0120 | 1.00× / 1.00× | 0.40× / 0.46× | 138.20 | 124.17 ± 21.44 | 107.96 |
| **CSV** | `OpenMP` | 1 | 0.1149 | 0.1343 ± 0.0099 | 2.52× / 2.15× | 1.00× / 1.00× | 118.13 | 145.54 ± 16.24 | 122.59 |
| **CSV** | `OpenMP` | 2 | 0.1113 | **0.1047 ± 0.0026** | 2.60× / 2.76× | **1.03× / 1.28×** | 124.07 | 119.54 ± 9.83 | 105.73 |
| **CSV** | `OpenMP` | 4 | 0.1249 | 0.1884 ± 0.0082 | 2.32× / 1.54× | 0.92× / 0.71× | 138.25 | 182.80 ± 30.01 | 149.51 |
| **CSV** | `OpenMP` | 8 | 1.9955 | **2.0632 ± 0.0513** | 0.15× / 0.14× | **0.06× / 0.07×** | 172.11 | 134.17 ± 18.89 | 135.18 |
| **Parquet** | Python | 1 | 0.6374 | 0.6870 ± 0.0037 | 0.44× / 0.42× | 0.16× / 0.17× | 117.04 | 49.84 ± 1.21 | 2.37 |
| **Parquet** | `C_serial` *(aliased)* | 1 | 0.2830 | 0.2867 ± 0.0035 | 1.00× / 1.00× | 0.35× / 0.41× | 51.95 | 47.97 ± 0.43 | 1.95 |
| **Parquet** | `OpenMP` | 1 | 0.1003 | 0.1179 ± 0.0059 | 2.82× / 2.43× | 1.00× / 1.00× | 52.81 | 47.12 ± 0.98 | 1.86 |
| **Parquet** | `OpenMP` | 2 | 0.0818 | 0.1158 ± 0.0302 | 3.46× / 2.48× | 1.23× / 1.02× | 52.37 | 44.18 ± 0.26 | 3.58 |
| **Parquet** | `OpenMP` | 4 | **0.0750** | 0.1177 ± 0.0085 | 3.77× / 2.43× | **1.34× / 1.00×** | 52.48 | 46.29 ± 1.81 | 7.00 |
| **Parquet** | `OpenMP` | 8 | 1.0622 | **1.1519 ± 0.0691** | 0.27× / 0.25× | **0.09× / 0.10×** | 50.81 | 43.73 ± 0.95 | **19.39** |

**Observations:**
- **Streamed Barrier Amortization:** Measured fairly against `OpenMP(1T)`, scaling at 2–4 threads remained bounded (1.03×–1.34× first pass; 1.00×–1.02× Parquet repeats) as parallel efficiency dropped from 1.00 (1T) to 0.51 (2T) and 0.25 (4T) across 268 consecutive ~0.37 ms bursts.
- **8-Thread Spin-Wait Collapse (`Figure 28`):** At 8 threads, Parquet median kernel time expanded 9.8× while process CPU surged from 7.00 s to 19.39 s.
- **Verified Remediation:** `src/parallel_kernel.c` has been corrected with `restrict` and local accumulators (verified offline via GCC `-O3` and 5/5 `pytest` checks), and the updated parallel suite adds an in-memory 511 MiB sweep plus USL/Karp-Flatt and wait-policy diagnostics for dedicated hardware runs.

![Figure 27: OpenMP log-log strong scaling, baseline speedup comparison, and linear parallel efficiency.](<../v1_BigFlow_NIDS_HPC/results/publication_charts/fig07_parallel_openmp_scaling_week13.png>)

![Figure 28: OpenMP 8-thread CPU burn spike (left) and flat end-to-end wall times (right).](<../v1_BigFlow_NIDS_HPC/results/publication_charts/fig08_parallel_8thread_collapse_and_e2e.png>)

![Figure 29: FlowPulse reporting console C11 and OpenMP parallel scaling view.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_08_Parallel_and_OpenMP.png>)

*Note: Figure 29 shows first-run 4-thread ratios (3.77× / 94.4%) computed against the pre-fix aliased `C_serial` kernel; fair scaling relative to `OpenMP(1T)` is 1.34× (first run) and 1.00× (repeats).*

## 6.4 Storage Format, Column Projection, and Multiprocessing

Workload W4 evaluated full-dataset scan throughput projecting `FLOW_START_MILLISECONDS` and `Label` (2 of 55 columns) across initial passes and `n=3` repeats (`Table 16`, Figure 30, Figure 31, Figure 32).

*Table 16: Full-dataset storage I/O and column-projection scan benchmarks.*

| Scan Scope | 1st Wall (s) | Repeat Runs (s) | Mean ± SD (s) | Median Wall (s) | Repeat CPU/Wall | Med Rows/s | 1st / Med RSS Δ | Speedup vs CSV All (Med) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `CSV_all_columns` | 553.61 | 570.31, 629.56, 648.92 | 616.26 ± 40.95 | **629.56** | 0.96× | 106,320 | 270.5 / 237.7 MiB | 1.00× |
| `CSV_selected_columns` | 198.40 | 267.32, 212.17, 204.91 | 228.14 ± 34.13 | **212.17** | 0.89–0.90× | 315,476 | 29.7 / 23.7 MiB | **2.97×** |
| `Parquet_all_columns` | 143.34 | 19.21, 17.59, 17.86 | 18.22 ± 0.87 | **17.86** | **2.87–3.07×** | 3,747,412 | 526.5 / 1.8 MiB | **35.25×** |
| `Parquet_selected_columns` | 2.96 | 2.68, 2.61, 2.55 | 2.61 ± 0.07 | **2.61** | 0.95–0.98× | **25,647,999** | 16 KiB / 0.0 MiB | **241.23×** |

**Observations:**
- **Multiplicative Format + Projection Gain (241.2×):** Switching from CSV to Parquet (all 55 columns) reduces steady-state scan time **35.25×** (629.56 s → 17.86 s); pruning 53 unused columns cuts another **6.84×** (17.86 s → 2.61 s), reaching **25,647,999 rows/s** with **0.0 MiB** repeat incremental RSS. Summing all 67 individual partition scans took 29.54 s (0.4507 s median/file) for all columns vs. 4.39 s (0.0713 s median/file) for 2 columns.
- **CSV Projection Limit (2.97×):** Even with `usecols`, CSV parsing must sequentially scan every byte of the 13.034 GiB file, capping projection gains at 2.97×.
- **Multiprocessing Readiness:** Updated `src/partition_worker.py` and the I/O suite add `Parquet_all_columns_1T` (`use_threads=False`), a Drive FUSE vs. Local SSD scan control, and the 67-partition `ProcessPoolExecutor (spawn)` sweep across 1–8 workers.

![Figure 30: Repeat scan wall times, peak throughput (25.65M rows/s), and I/O speedups.](<../v1_BigFlow_NIDS_HPC/results/publication_charts/fig09_io_projection_benchmark.png>)

![Figure 31: First-run vs. steady-state warm-up drop (left) and incremental RSS deltas (right).](<../v1_BigFlow_NIDS_HPC/results/publication_charts/fig10_io_first_run_vs_repeats_and_rss.png>)

![Figure 32: FlowPulse reporting console I/O and storage optimization view.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_09_IO_and_Storage.png>)

*Note: Figure 32 displays first-run scan ratios (186.8× vs. CSV all, 48.4× vs. PQ all, 22.59M rows/s); 3-repeat medians establish 241.2× vs. CSV all, 6.84× vs. PQ all, and 25.65M rows/s.*

## 6.5 Coverage Verification and IEEE-754 Precision Audit

Every optimization path cleared full-dataset row coverage and numerical equivalence gates (`Figure 33`, `Figure 34`, `Figure 35`, `Table 17`):

*Table 17: Consolidated coverage and numerical correctness verification status.*

| Verification Suite | Scope & Volume | Result |
| :--- | :--- | :--- |
| **Coverage Gate** | Baseline, Vectorisation, Parallel, I/O (4/4 workloads) | **66,935,021 / 66,935,021 rows (100%)** |
| **Baseline Cross-Format** | 52 cols × 8 metrics (416 fields) + 32 `Attack` labels | **411/416 bit-exact** (5 sums ~1.3–4.8e-16 rel); **32/32 labels 0 diff** |
| **Vectorisation Equivalence** | CSV & Parquet (`vectorised` and `numba` vs. `reference`) | **1,664 / 1,664 checks PASS** (832/832 `vectorised` = 0.0 diff) |
| **Parallel Data & Fixtures** | 10 full runs (`C_ser`, OMP 1–8 × CSV/PQ) + 4 edge fixtures | **80 / 80 full-data checks PASS**; **4 / 4 synthetic fixtures PASS** |
| **Automated Offline CI (`pytest`)** | Compiles `parallel_kernel.c` + OpenMP & verifies 66.9M dataset parity | **5 / 5 tests PASS** (verified offline) |

**IEEE-754 Non-Associativity Audit (`Table 18`):** Out of 1,664 numerical checks in W2, **1,654 matched identically (0.0 diff)**. Because floating-point addition is non-associative, $(a+b)+c \neq a+(b+c)$, all 10 non-zero differences occurred in `numba` `finite_sum`. On millisecond timestamps (`FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS`) summing near $1.026 \times 10^{20} \approx 2^{66.5}$, single-step `float64` spacing is:

$$\text{ulp}(1.026 \times 10^{20}) = 2^{66 - 52} = 16,384$$

Sequential left-to-right accumulation in Numba differs from NumPy's tree-structured pairwise summation by roughly 208 ULPs (**≤ 3.54 × 10⁻¹⁴ relative**), sitting more than **2,800× below** the $1.0 \times 10^{-10}$ tolerance threshold.

*Table 18: Non-zero IEEE-754 summation-order differences between Numba and NumPy reference.*

| Format | Candidate | Column | Reference `finite_sum` | Absolute Diff | Relative Diff | Tolerance Gate |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **CSV** | `numba` | `FLOW_START_MILLISECONDS` | 1.0262965469e+20 | 3.391e+06 | 3.30e-14 | **PASS** |
| **CSV** | `numba` | `FLOW_END_MILLISECONDS` | 1.0262965537e+20 | 3.555e+06 | 3.46e-14 | **PASS** |
| **CSV** | `numba` | `L7_PROTO` | 1.6502775172e+09 | 1.431e-06 | 8.67e-16 | **PASS** |
| **CSV** | `numba` | `SRC_TO_DST_SECOND_BYTES` | 2.0286812848e+09 | 1.907e-06 | 9.40e-16 | **PASS** |
| **CSV** | `numba` | `DST_TO_SRC_SECOND_BYTES` | 9.0523598968e+08 | 8.702e-06 | 9.61e-15 | **PASS** |
| **Parquet** | `numba` | `FLOW_START_MILLISECONDS` | 1.0262965469e+20 | 3.408e+06 | 3.32e-14 | **PASS** |
| **Parquet** | `numba` | `FLOW_END_MILLISECONDS` | 1.0262965537e+20 | 3.637e+06 | 3.54e-14 | **PASS** |
| **Parquet** | `numba` | `L7_PROTO` | 1.6502775172e+09 | 9.537e-07 | 5.78e-16 | **PASS** |
| **Parquet** | `numba` | `SRC_TO_DST_SECOND_BYTES` | 2.0286812848e+09 | 1.431e-06 | 7.05e-16 | **PASS** |
| **Parquet** | `numba` | `DST_TO_SRC_SECOND_BYTES` | 9.0523598968e+08 | 8.821e-06 | 9.74e-15 | **PASS** |

![Figure 33: Multi-tier verification pipeline checking row completeness, IEEE-754 ULPs, and pytest.](<Diagram/Fail-Closed Verification Pipeline.png>)

![Figure 34: Pass rates across 2,196 checks (left) and relative error vs. tolerance gate (right).](<../v1_BigFlow_NIDS_HPC/results/publication_charts/fig11_correctness_precision_audit.png>)

![Figure 35: FlowPulse reporting console correctness verification and reproducibility view.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_10_Correctness_Gates.png>)

## 6.6 Cross-Workload Consistency and Negative Results

`Table 19` contrasts CSV and Parquet timings across all four workloads. Although runtimes spanning different column subsets are not directly interchangeable, Parquet spans an order of magnitude from an initial Drive FUSE baseline (332.25 s) down to a steady-state full scan (17.86 s)—underscoring why first-pass FUSE latencies cannot be compared against cached passes. Preserving negative results (0.941× CSV Numba, 1.003× NumPy `vectorised`, and 0.14×–0.27× 8-thread OpenMP) defines clear empirical operating boundaries for each method.

*Table 19: Cross-workload wall-clock runtime comparison between CSV and Parquet.*

| Format | W1 1st Run (55c) | W1 Repeat Med (55c) | Profiling Staged (W1) | W2 Ref (52c) | W4 Full Scan (55c) | W4 2-Col Proj |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CSV** | 675.73 s | 784.61 s | 570.41 s | 571.59 s | 553.61 s (1st) / 629.56 s (med) | 198.40 s (1st) / 212.17 s (med) |
| **Parquet** | 332.25 s | 123.81 s | 62.39 s | 245.87 s | 143.34 s (1st) / 17.86 s (med) | 2.96 s (1st) / **2.61 s (med)** |

---

# 7. Conclusion

## 7.1 Summary

This project profiled, optimized, and verified an end-to-end analytics pipeline over all **66,935,021 flow records** of BigFlow-NIDS Version 2 on an 8-vCPU Linux VM. `Table 20` summarizes outcomes against each objective, illustrated in Figure 36 and Figure 37.

*Table 20: Summary of experimental outcomes mapped to project objectives.*

| Objective & Claim | Primary Empirical Evidence | Verified Conclusion |
| :--- | :--- | :--- |
| **O1/O2: Toolchain & Data Integrity** | GCC 13.3.0/OpenMP smoke test (47,999,055), SHA-256 verification, 67-file Parquet audit | Verified: 14/53 mixed Parquet schema identified; 32 Attack labels match bit-for-bit CSV vs. Parquet. |
| **O3: W1 Baseline (6.3× Parquet Lead)** | CSV repeat median 784.61 s vs. Parquet 124.70 s / 123.81 s (`n=3`) | Verified with concurrency caveat: PyArrow used `use_threads=True` (1.52× CPU/wall) vs. 1-thread CSV (`Parquet_1T` control added in updates). |
| **O4: CSV Parse Wall (93.8%)** | Isolated `read_parse` = 534.99 s of 570.41 s staged CSV E2E (0.97× CPU/wall) | Verified: Parquet decode took 13.45 s (3.98× CPU/wall), exposing downstream coercion and multi-pass reductions. |
| **O5a: Numba Loop Fusion (2.4×–2.7×)** | Compute dropped 42.94 s → 16.07 s (CSV) and 39.54 s → 16.23 s (Parquet) | Verified (1,664/1,664 pass); confounded 4.40× / 7.68× Parquet E2E ratios rejected. |
| **O5b: C11/OpenMP Kernel (W3)** | 2.15×–2.82× vs. aliased `C_serial`; 1.00×–1.34× vs. `OMP(1T)`; 8T collapse (19.39 s CPU) | Root-cause diagnosed (strict aliasing on `Summary *out` + barrier thrashing); aliasing fixed in `src/parallel_kernel.c`. |
| **O5c: Column Projection (241.2×)** | Projected Parquet (2 cols) = **2.61 s** (25.65M rows/s) vs. full CSV (629.56 s) | Verified across `n=3` repeats under warm/unknown container cache policy, 0.0 MiB repeat RSS delta. |
| **O6: Coverage & Automated CI** | Full 66,935,021-row gate + `pytest` compiling `parallel_kernel.c` | Verified: 100% row coverage across all four workloads and 5/5 offline `pytest` passes. |

![Figure 36: Executive scorecard ranking FlowPulse gains from column projection down to negative findings.](<Diagram/FlowPulse HPC Performance Scorecard (1).png>)

![Figure 37: Four-panel empirical summary across projection, profiling, loop fusion, and OpenMP.](<../v1_BigFlow_NIDS_HPC/results/publication_charts/fig12_executive_hpc_summary_dashboard.png>)

## 7.2 Key Engineering Takeaways

Figure 38 presents the synthesized performance summary alongside three core systems-engineering lessons:

1. **Data Representation and Pruning Dwarf Micro-Kernel Tuning (241.2× vs. ~1.0×):** Converting row-oriented CSV telemetry into partitioned binary Parquet and projecting only required attributes (55 → 2 columns) produced a **241.2×** scan speedup—two orders of magnitude larger than C or OpenMP loop tuning could offer when compute represents under 6% of CSV or under 2.6% of W3 runtime.
2. **Model Bounds Before Writing Parallel Code:** Computing Roofline arithmetic intensity ($I \le 0.50\ \text{FLOP/byte}$) and running stage profiling immediately exposed CSV parsing and multi-pass NumPy DRAM sweeps, steering optimization directly toward single-pass loop fusion, Arrow zero-copy buffers, and coarse-grained partition multiprocessing.
3. **Negative Results Prevent Self-Deception:** Rejecting confounded 4.40×/7.68× cache wins, isolating the C11 aliasing artifact in `summary_serial`, and explaining the 8-thread `libgomp` collapse converted surprising anomalies into actionable design criteria.

![Figure 38: FlowPulse reporting console final synthesis and findings overview.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_11_Final_Synthesis.png>)

*Note: Figure 38 reflects first-run headline ratios (186.8× / 7.68× / 0.99×) and lists false sharing as a possible hypothesis at 8 threads; code inspection confirms `summary_openmp` uses OpenMP `reduction` (thread-private accumulators), so the 8-thread degradation stems primarily from 268 × 2.0 MB barrier overhead, SMT/PyArrow/OpenBLAS contention, and `libgomp` spin-waiting.*

## 7.3 Limitations

*Table 21: Project limitations and impact on result interpretation.*

| Limitation | Impact on Interpretation |
| :--- | :--- |
| **Uncontrolled Linux/Drive Cache State** | Colab containers prohibit `drop_caches`; all measurements are warm or unknown-cache, never cold-cache. |
| **Unavailable Hardware PMU Counters (`perf`)** | L1/L3 cache-miss rates and DRAM bus utilization could not be sampled directly; Roofline arguments rely on analytical intensity $I$. |
| **Batch-Boundary RSS Sampling** | `psutil` RSS sampled at 250,000-row chunk boundaries can miss transient intra-batch memory spikes. |
| **Asymmetric Default Library Threading** | `pandas.read_csv` runs single-threaded (0.97×) while PyArrow `use_threads=True` is multi-threaded (1.52×–3.98×). |
| **Aggregate vs. Row-by-Row Identity** | Matching 66,935,021 row counts, 32 class frequencies, and 52 summary tuples proves statistical equivalence, not bit-level row ordering. |
| **Interrupted Vectorisation Repeat Loop** | CSV vectorisation repeats raised `KeyboardInterrupt` during pass 3/3 after two CSV reference passes, leaving W2 without a full multi-repeat median table. |
| **Pre-Fix `C_serial` in W3 Tables** | Executed `C_serial` timings reflect C11 pointer aliasing; fair thread scaling uses `OMP(1T)`, while `src/parallel_kernel.c` has been remediated and unit-tested offline. |
| **Single Shared Cloud VM Scope** | Shared cloud VM scheduling introduces variance; distributed MPI and GPU DataFrame execution (`cuDF`) remain out of scope. |

## 7.4 Future Work and Next Engineering Steps

Moving FlowPulse from a single cloud VM toward a production data-pipeline stack centers on four immediate engineering steps and three experimental extensions:

**Operational Best Practices for Next-Stage Pipeline Deployment:**
1. **Standardize on Validated Columnar Partitions:** Convert raw CSV telemetry to compressed Parquet once (saving 78.3% storage), validate schemas per partition before ingestion, and pass explicit `columns=[...]` projection lists everywhere.
2. **Adopt Single-Pass Fused Kernels or Native Arrow Compute:** Replace multi-pass NumPy Boolean indexing (`arr[np.isfinite(arr)]`) with fused `@njit`/C loops or direct Arrow `RecordBatch` compute to cut DRAM memory sweeps six- to eight-fold.
3. **Qualify C Kernels Against Aliasing:** Annotate non-overlapping buffers with `restrict` and accumulate into stack-local scalars before writing output structs after loop termination.
4. **Match Parallelism Granularity to System Topology:** Avoid invoking hundreds of OpenMP parallel regions over tiny 2 MB chunks alongside active BLAS/Arrow thread pools; pin `OPENBLAS_NUM_THREADS=1` and distribute coarse file/partition tasks using `spawn`-isolated `ProcessPoolExecutor` workers.

**Experimental Extensions for Dedicated Compute:**
5. **Benchmark Already-Implemented Repository Upgrades:** Run the updated STREAM Triad probe ($\beta$), single-threaded `Parquet_1T` control, `pyarrow_compute` zero-copy path, fixed `summary_serial` vs. `summary_serial_aliasing_baseline` + USL $P^*$ sweep, and 67-partition `ProcessPoolExecutor` scaling harness on dedicated hardware.
6. **Bare-Metal Controlled-Cache & `perf stat` Evaluation:** Execute identical workloads on bare-metal Linux servers with `echo 3 > /proc/sys/vm/drop_caches`, `numactl` pinning, and hardware `perf` counters (`LLC-load-misses`, `memory_bandwidth`) to measure empirical Roofline ridge points directly.
7. **Row-Level Hashing & GPU/Distributed Scaling:** Verify row-level CSV-to-Parquet hash parity and benchmark multi-node Dask/MPI or RAPIDS `cuDF` analytics over multi-terabyte telemetry streams.

---

# Appendices

## Appendix A. Pipeline Inventory and Reproducibility Protocol

*Table 22: Repository notebooks, native source modules, and automated test suite.*

| File (`v1_BigFlow_NIDS_HPC/...`) | Role in Pipeline | Key Functionality / Verification Status |
| :--- | :--- | :--- |
| `notebooks/00_environment_setup.ipynb` | OS, cgroups, GCC/OpenMP smoke test (checksum 47,999,055), `lscpu` & STREAM Triad | Environment and hardware baseline capture |
| `notebooks/01_dataset_validation.ipynb` | SHA-256 check, nested ZIP audit, 67-Parquet schema verification, fast verifier | Dataset integrity and mixed-schema discovery |
| `notebooks/02_baseline.ipynb` | Full-dataset W1 streaming (`CSV`, `Parquet_1T`, `Parquet`) + repeats | Unoptimised baseline and concurrency audit |
| `notebooks/03_profiling.ipynb` | Raw I/O, parse vs. decode isolation, stage timers, 250k `cProfile` | Pre-optimization bottleneck isolation |
| `notebooks/04_vectorisation.ipynb` | `reference`, `vectorised`, `numba`, and `pyarrow_compute` W2 evaluation | Loop fusion and conversion ceiling measurements |
| `notebooks/05_parallel_processing.ipynb` | W3 `IN_BYTES` C11/OpenMP sweep, 511 MiB strong/weak, USL & wait-policy tests | Aliasing root cause and 8-thread diagnosis |
| `notebooks/06_io_benchmarks.ipynb` | W4 scan comparisons, Drive vs. SSD control, 67-partition `ProcessPoolExecutor` | Columnar projection (241.2×) & Track 5 MP |
| `notebooks/07_final_analysis.ipynb` | Coverage/correctness consolidation, reporting checks, chart generation | Final verified metrics summary |
| `src/parallel_kernel.c` | `summary_serial_aliasing_baseline`, fixed `restrict` `summary_serial`, `summary_openmp` | Compiled via GCC & tested (5/5 `pytest` PASS) |
| `src/partition_worker.py` | Spawn-safe worker summarizing all 52 numeric columns per Parquet partition | Imported by Notebook 06 multiprocessing sweep |
| `src/generate_publication_charts.py` | Generates all 12 publication-grade 300-DPI Matplotlib charts (`fig01`–`fig12`) | Populates `results/publication_charts/` |
| `tests/test_correctness.py`, `test_data_validation.py` | Compiles C/OpenMP kernels, tests edge fixtures, validates 66.9M class sums | Offline CI verification (`pytest -v`: 5/5 PASS) |

**Reproducibility Commands:**
```bash
# 1. Offline verification of C/OpenMP kernels and dataset validation artifacts
pip install -r v1_BigFlow_NIDS_HPC/requirements.txt
pytest -v v1_BigFlow_NIDS_HPC/tests/

# 2. Regenerate all 300-DPI publication Matplotlib charts from saved results/
python v1_BigFlow_NIDS_HPC/src/generate_publication_charts.py
```

---

## Appendix B. Mathematical Formulas Reference

1. **Speedup & Parallel Efficiency (identical workload, format, and 66,935,021-row coverage):**
   $$S(P) = \frac{T_{\text{ref}}}{T(P)}, \qquad E(P) = \frac{S(P)}{P}$$
2. **Throughput & Proxy Bandwidth (for projected scans, MiB/s reflects file size divided by wall time):**
   $$\text{Throughput} = \frac{66,935,021}{T_{\text{wall}}}\ \text{rows/s}, \qquad \text{Proxy Bandwidth} = \frac{\text{Input Size (MiB)}}{T_{\text{wall}}}$$
3. **Amdahl's Law Upper Bound & Idealised Serial Fraction:**
   $$S_{\max}(p) = \frac{1}{1 - p}, \qquad f = \frac{1/S(P) - 1/P}{1 - 1/P}$$
4. **Karp-Flatt Experimental Serial Fraction & Universal Scalability Law (USL):**
   $$e(P) = \frac{1/S(P) - 1/P}{1 - 1/P}, \qquad C(P) = \frac{P}{1 + \alpha(P - 1) + \beta_{\text{USL}}\, P(P - 1)}, \qquad P^* = \sqrt{\frac{1 - \alpha}{\beta_{\text{USL}}}}$$
5. **Roofline Arithmetic Intensity & Scale-Aware IEEE-754 Summation Tolerance:**
   $$I = \frac{\text{FLOPs}}{\text{Bytes Transferred}}, \qquad \text{tol}_{\text{sum}} = \max\!\left(10^{-8},\; 10^{-10}\max(|S_{\text{ref}}|, |S_{\text{cand}}|, 1.0)\right)$$

---

## Appendix C. Complete Verified 32-Class BigFlow-NIDS v2 Attack Distribution

*Table 23: Complete class distribution across all thirty-two traffic labels.*

| # | `Attack` Label | Binary `Label` | Verified Flow Count (CSV & Parquet) | Dataset Share |
| :---: | :--- | :---: | :---: | :---: |
| `1` | `Benign` | `0` | `36,596,560` | `54.675%` |
| `2` | `DDoS` | `1` | `11,292,138` | `16.870%` |
| `3` | `DoS` | `1` | `8,243,626` | `12.316%` |
| `4` | `xss` | `1` | `2,834,435` | `4.235%` |
| `5` | `Reconnaissance` | `1` | `1,712,206` | `2.558%` |
| `6` | `password` | `1` | `1,594,777` | `2.383%` |
| `7` | `scanning` | `1` | `1,358,977` | `2.030%` |
| `8` | `DDOS_attack-HOIC` | `1` | `1,032,311` | `1.542%` |
| `9` | `FTP-BruteForce` | `1` | `386,720` | `0.578%` |
| `10` | `injection` | `1` | `381,777` | `0.570%` |
| `11` | `DDoS_attacks-LOIC-HTTP` | `1` | `288,589` | `0.431%` |
| `12` | `Backdoor` | `1` | `208,043` | `0.311%` |
| `13` | `Bot` | `1` | `207,703` | `0.310%` |
| `14` | `SSH-Bruteforce` | `1` | `188,474` | `0.282%` |
| `15` | `Infilteration` | `1` | `188,152` | `0.281%` |
| `16` | `DoS_attacks-SlowHTTPTest` | `1` | `105,550` | `0.158%` |
| `17` | `DoS_attacks-Hulk` | `1` | `100,076` | `0.150%` |
| `18` | `DoS_attacks-GoldenEye` | `1` | `61,300` | `0.092%` |
| `19` | `Exploits` | `1` | `42,748` | `0.064%` |
| `20` | `DoS_attacks-Slowloris` | `1` | `36,040` | `0.054%` |
| `21` | `Fuzzers` | `1` | `33,816` | `0.051%` |
| `22` | `Generic` | `1` | `19,651` | `0.029%` |
| `23` | `mitm` | `1` | `6,013` | `0.009%` |
| `24` | `ransomware` | `1` | `3,971` | `0.006%` |
| `25` | `DDOS_attack-LOIC-UDP` | `1` | `3,450` | `0.005%` |
| `26` | `Shellcode` | `1` | `2,381` | `0.004%` |
| `27` | `Brute_Force_-Web` | `1` | `1,618` | `0.002%` |
| `28` | `Theft` | `1` | `1,615` | `0.002%` |
| `29` | `Analysis` | `1` | `1,226` | `0.002%` |
| `30` | `Brute_Force_-XSS` | `1` | `480` | `<0.001%` |
| `31` | `SQL_Injection` | `1` | `440` | `<0.001%` |
| `32` | `Worms` | `1` | `158` | `<0.001%` |
| — | **Total Verified Flows** | **0 & 1** | **66,935,021** | **100.000%** |

---

## Appendix D. System Reporting Console and Artifact Traceability

Figures 39 through 44 present FlowPulse reporting console views indexing C11/OpenMP source code, pipeline notebooks, performance plots, persisted benchmark tables, run snapshots, and global metric search.

![Figure 39: FlowPulse reporting console inspecting C11 and OpenMP kernel source code.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_12_Artifact_Explorer_C_and_OpenMP_Source.png>)

![Figure 40: FlowPulse reporting console indexing the eight executed pipeline notebooks.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_12_Artifact_Explorer_notebooks.png>)

![Figure 41: FlowPulse reporting console browsing generated benchmark figures.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_12_Artifact_Explorer_Performance_Plots.png>)

![Figure 42: FlowPulse reporting console registry of persisted benchmark tables and manifests.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_12_Artifact_Explorer_registry.png>)

![Figure 43: FlowPulse reporting console run-snapshot lineage view.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_12_Artifact_Explorer_Run_Snapshots.png>)

![Figure 44: FlowPulse reporting console global search index across metrics and artifacts.](<BigFlow-NIDS HPC - UI screenshots/BigFlow-NIDS_search.png>)

---

## Appendix E. References, Dataset Citation, and Software Manifest

1. **Primary Dataset Citation:** Uddin, Mohammed Borhan; Arefin, Mohammad Shamsul (2026). *BigFlow-NIDS*. Mendeley Data, Version 2. DOI: `10.17632/nv729tbdgz.2` (Licence: CC BY 4.0). Dataset Download Link: [https://data.mendeley.com/datasets/nv729tbdgz/2](https://data.mendeley.com/datasets/nv729tbdgz/2).
2. **Curriculum Framework:** High Performance Computing Course Lectures & Submission Guidelines, Executive Post-Graduate Diploma in AI & ML, CMInDS, IIT Bombay (Prof. Shiva Gopalakrishnan).
3. **Scalability & Benchmarking Literature:**
   - Amdahl, G. M. (1967). *Validity of the single processor approach to achieving large scale computing capabilities*. AFIPS Conference Proceedings.
   - Karp, A. H., & Flatt, H. P. (1990). *Measuring parallel processor performance*. Communications of the ACM, 33(5), 539–543.
   - Gunther, N. J. (1993). *A simple capacity model of massively parallel transaction systems*. CMG Conference Proceedings (Universal Scalability Law).
   - Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: An insightful visual performance model for multicore architectures*. Communications of the ACM, 52(4), 65–76.
   - Bailey, D. H. (1991). *Twelve ways to fool the masses when giving performance results on parallel computers*. Supercomputing Review.
4. **Software Stack (`requirements.txt`):** Python 3.13.18, `numpy` 2.1.3, `pandas` 2.2.3, `pyarrow` 23.0.1, `polars` 1.35.2, `numba` 0.61.2, `scipy` 1.16.3, `matplotlib` 3.10.0, `psutil` 5.9.5, `pytest` 8.4.2, `threadpoolctl` 3.7.0, GCC 13.3.0, OpenMP 201511.
