# Final Results and Performance Analysis

**Project:** Performance Engineering of Large-Scale Network Traffic Analytics Using Vectorisation, Parallel Processing and I/O Optimisation

**Consolidation timestamp (UTC):** 2026-10-28T13:00:20.359605+00:00
**Expected dataset rows:** 66,935,021

## Evidence inventory

- **baseline_table:** `/content/drive/MyDrive/BigFlow_NIDS_HPC/results/tables/baseline_csv_vs_parquet_20261028T081359Z.csv`
- **vectorisation_table:** `/content/drive/MyDrive/BigFlow_NIDS_HPC/results/tables/vectorisation_implementation_comparison_20261028T084509Z.csv`
- **vectorisation_correctness:** `/content/drive/MyDrive/BigFlow_NIDS_HPC/results/tables/vectorisation_correctness_20261028T084509Z.csv`
- **vectorisation_conversion:** `/content/drive/MyDrive/BigFlow_NIDS_HPC/results/tables/vectorisation_conversion_overhead_20261028T084509Z.csv`
- **parallel_table:** `/content/drive/MyDrive/BigFlow_NIDS_HPC/results/tables/parallel_thread_scaling_20261028T080037Z.csv`
- **parallel_correctness:** `/content/drive/MyDrive/BigFlow_NIDS_HPC/results/tables/parallel_correctness_20261028T080037Z.csv`
- **io_table:** `/content/drive/MyDrive/BigFlow_NIDS_HPC/results/tables/io_benchmark_table_20261028_092958.csv`
- **io_partition_table:** `/content/drive/MyDrive/BigFlow_NIDS_HPC/results/tables/parquet_partition_io_20261028_092958.csv`
- **baseline_manifest:** `/content/drive/MyDrive/BigFlow_NIDS_HPC/results/raw_benchmarks/baseline_full_dataset_20261028T081359Z.json`
- **profiling_summary:** `/content/drive/MyDrive/BigFlow_NIDS_HPC/results/profiling/bottleneck_evidence_summary_20261028T075827Z.json`
- **profiling_manifest:** not available
- **vectorisation_manifest:** `/content/drive/MyDrive/BigFlow_NIDS_HPC/results/raw_benchmarks/vectorisation_full_data_20261028T084509Z.json`
- **parallel_manifest:** `/content/drive/MyDrive/BigFlow_NIDS_HPC/results/raw_benchmarks/parallel_full_data_20261028T080037Z.json`
- **io_manifest:** `/content/drive/MyDrive/BigFlow_NIDS_HPC/results/raw_benchmarks/io_benchmark_full_dataset_20261028_092958.json`

## Full-dataset coverage and correctness gate

| experiment          | artifact_available   | all_rows_match_expected   | correctness_checks_pass   | eligible_for_performance_claim   | notes                             |
|:--------------------|:---------------------|:--------------------------|:--------------------------|:---------------------------------|:----------------------------------|
| Baseline            | True                 | True                      |                           | True                             | Coverage and required checks pass |
| Vectorisation       | True                 | True                      | True                      | True                             | Coverage and required checks pass |
| Parallel processing | True                 | True                      | True                      | True                             | Coverage and required checks pass |
| I/O benchmarks      | True                 | True                      |                           | True                             | Coverage and required checks pass |

## Baseline: CSV vs Parquet

| storage_format   |   rows_processed |   wall_seconds |   rows_per_second |   MiB_per_second |   peak_rss_observed_GiB | status   | full_expected_rows   |
|:-----------------|-----------------:|---------------:|------------------:|-----------------:|------------------------:|:---------|:---------------------|
| CSV              |         66935021 |        675.734 |           99055.3 |          19.752  |                0.446659 | success  | True                 |
| Parquet          |         66935021 |        332.254 |          201457   |           8.7271 |                0.904846 | success  | True                 |

## Vectorisation

| storage_format   | implementation   |   rows_processed |   wall_seconds |   rows_per_second |   peak_rss_observed_bytes | status   | full_expected_rows   |   speedup_vs_reference_same_format |
|:-----------------|:-----------------|-----------------:|---------------:|------------------:|--------------------------:|:---------|:---------------------|-----------------------------------:|
| CSV              | reference        |         66935021 |       571.595  |  117102           |                 601239552 | success  | True                 |                           1        |
| CSV              | vectorised       |         66935021 |       570.119  |  117405           |                 603209728 | success  | True                 |                           1.00259  |
| CSV              | numba            |         66935021 |       607.213  |  110233           |                 588042240 | success  | True                 |                           0.941341 |
| Parquet          | reference        |         66935021 |       245.867  |  272241           |                 879583232 | success  | True                 |                           1        |
| Parquet          | vectorised       |         66935021 |        55.9072 |       1.19725e+06 |                 908320768 | success  | True                 |                           4.39777  |
| Parquet          | numba            |         66935021 |        32.0104 |       2.09104e+06 |                 909455360 | success  | True                 |                           7.68085  |

## Parallel processing

| storage_format   | implementation   |   threads |   rows_processed |   kernel_seconds |   end_to_end_wall_seconds |   kernel_speedup_vs_C_serial |   end_to_end_speedup_vs_C_serial |   parallel_efficiency | status   | full_expected_rows   |
|:-----------------|:-----------------|----------:|-----------------:|-----------------:|--------------------------:|-----------------------------:|---------------------------------:|----------------------:|:---------|:---------------------|
| CSV              | Python           |         1 |         66935021 |        0.747593  |                  192.344  |                     0.387474 |                         0.718487 |           nan         | success  | True                 |
| CSV              | C_serial         |         1 |         66935021 |        0.289673  |                  138.196  |                     1        |                         1        |           nan         | success  | True                 |
| CSV              | OpenMP           |         1 |         66935021 |        0.114872  |                  118.127  |                     2.52171  |                         1.1699   |             2.52171   | success  | True                 |
| CSV              | OpenMP           |         2 |         66935021 |        0.111313  |                  124.073  |                     2.60232  |                         1.11383  |             1.30116   | success  | True                 |
| CSV              | OpenMP           |         4 |         66935021 |        0.124855  |                  138.253  |                     2.32007  |                         0.99959  |             0.580017  | success  | True                 |
| CSV              | OpenMP           |         8 |         66935021 |        1.99546   |                  172.112  |                     0.145166 |                         0.802944 |             0.0181458 | success  | True                 |
| Parquet          | Python           |         1 |         66935021 |        0.637409  |                  117.037  |                     0.444032 |                         0.443889 |           nan         | success  | True                 |
| Parquet          | C_serial         |         1 |         66935021 |        0.28303   |                   51.9515 |                     1        |                         1        |           nan         | success  | True                 |
| Parquet          | OpenMP           |         1 |         66935021 |        0.100318  |                   52.8101 |                     2.82133  |                         0.983742 |             2.82133   | success  | True                 |
| Parquet          | OpenMP           |         2 |         66935021 |        0.0818056 |                   52.3717 |                     3.45978  |                         0.991977 |             1.72989   | success  | True                 |
| Parquet          | OpenMP           |         4 |         66935021 |        0.0749758 |                   52.4838 |                     3.77495  |                         0.989857 |             0.943737  | success  | True                 |
| Parquet          | OpenMP           |         8 |         66935021 |        1.06216   |                   50.8105 |                     0.266467 |                         1.02246  |             0.0333084 | success  | True                 |

## I/O and storage

| label                    | scan_scope                      |   rows_processed |   wall_seconds |   rows_per_second |   file_size_throughput_proxy_mib_s |   rss_peak_sampled_delta_bytes | rows_ok   | full_expected_rows   |
|:-------------------------|:--------------------------------|-----------------:|---------------:|------------------:|-----------------------------------:|-------------------------------:|:----------|:---------------------|
| CSV_all_columns          | all_columns                     |         66935021 |      553.611   |  120906           |                            24.1092 |                      283688960 | True      | True                 |
| CSV_selected_columns     | selected_columns                |         66935021 |      198.396   |  337380           |                            67.2749 |                       31141888 | True      | True                 |
| Parquet_all_columns      | all_columns_partition_wise      |         66935021 |      143.343   |  466957           |                            20.2285 |                      552026112 | True      | True                 |
| Parquet_selected_columns | selected_columns_partition_wise |         66935021 |        2.96364 |       2.25854e+07 |                           978.395  |                          16384 | True      | True                 |

## Amdahl/scaling analysis

| storage_format   |   threads |   c_serial_kernel_seconds |   openmp_kernel_seconds |   observed_kernel_speedup_vs_c_serial |   idealised_amdahl_serial_fraction_estimate | assumptions                                                                                 |
|:-----------------|----------:|--------------------------:|------------------------:|--------------------------------------:|--------------------------------------------:|:--------------------------------------------------------------------------------------------|
| CSV              |         1 |                  0.289673 |               0.114872  |                              2.52171  |                                 nan         | Same kernel and data; estimate only; overhead and scheduling can violate Amdahl assumptions |
| CSV              |         2 |                  0.289673 |               0.111313  |                              2.60232  |                                  -0.231456  | Same kernel and data; estimate only; overhead and scheduling can violate Amdahl assumptions |
| CSV              |         4 |                  0.289673 |               0.124855  |                              2.32007  |                                   0.241363  | Same kernel and data; estimate only; overhead and scheduling can violate Amdahl assumptions |
| CSV              |         8 |                  0.289673 |               1.99546   |                              0.145166 |                                 nan         | Same kernel and data; estimate only; overhead and scheduling can violate Amdahl assumptions |
| Parquet          |         1 |                  0.28303  |               0.100318  |                              2.82133  |                                 nan         | Same kernel and data; estimate only; overhead and scheduling can violate Amdahl assumptions |
| Parquet          |         2 |                  0.28303  |               0.0818056 |                              3.45978  |                                  -0.421929  | Same kernel and data; estimate only; overhead and scheduling can violate Amdahl assumptions |
| Parquet          |         4 |                  0.28303  |               0.0749758 |                              3.77495  |                                   0.0198724 | Same kernel and data; estimate only; overhead and scheduling can violate Amdahl assumptions |
| Parquet          |         8 |                  0.28303  |               1.06216   |                              0.266467 |                                 nan         | Same kernel and data; estimate only; overhead and scheduling can violate Amdahl assumptions |

## Interpretation and limitations

- Compare timings only when workload, input format, row coverage, and timing boundaries match.
- Do not call a run a cold-cache benchmark unless cache state was controlled and independently verified.
- RSS sampled at batch boundaries may miss transient peaks; describe it as sampled/observed RSS.
- File-size throughput proxies are not measured physical disk bandwidth, especially for projected Parquet scans.
- Matching schema and row counts do not prove CSV and Parquet records are identical row by row.
- Include unsuccessful or neutral optimisations; do not omit them merely because they did not improve performance.
- Report the Colab/runtime environment and rerun identifiers because virtualised CPU, storage and cache conditions vary.

### Findings to complete after reviewing the evidence

1. **Dominant bottleneck:** [State only what the stage timings support; distinguish read/parse from computation.]
2. **Most defensible optimisation:** [Cite comparable baseline and optimised measurements, correctness, and full row coverage.]
3. **Scaling behaviour:** [Discuss speedup, efficiency, overhead, and whether end-to-end results agree with kernel-only results.]
4. **Storage trade-off:** [Discuss scan time, projection, memory, file sizes, and workload dependence.]
5. **Failed/neutral attempts:** [Describe what did not help and plausible evidence-based reasons.]
6. **Limitations and next steps:** [Cache control, run-to-run variance, mixed Parquet types, sampled RSS, etc.]

## Reproducibility instructions

1. Mount Google Drive and confirm the project root is `/content/drive/MyDrive/BigFlow_NIDS_HPC`.
2. Execute notebooks in order: 00 environment setup, 01 validation, 02 baseline, 03 profiling, 04 vectorisation, 05 parallel processing, 06 I/O benchmarks, then 07 final analysis.
3. Save all notebook outputs and preserve generated JSON/CSV/PNG artifacts in `results/`.
4. Record the runtime timestamp, CPU affinity, Python/library versions, chunk/batch sizes, and any compiler/OpenMP limitations.
5. Rerun this notebook after all desired experiments have completed; check the artifact inventory and correctness gate before using the tables in a report.


## Course alignment and repeatability evidence

The professor's Week 12 guidance calls for a report and code that TAs can verify, and for thorough performance analysis rather than a list of timings. The lecture's four-person matrix-multiplication example includes dense/sparse inputs, cache-efficient serial execution, OpenMP scaling, vector extensions, GPU and MPI; this project is solo-scoped, so those example components are not automatically treated as universal requirements.

### Repeatability inventory

| experiment    | summary_found   | path                                                                                                |   minimum_repeats_in_any_group | repeatability_established   | note                                                                        |
|:--------------|:----------------|:----------------------------------------------------------------------------------------------------|-------------------------------:|:----------------------------|:----------------------------------------------------------------------------|
| baseline      | True            | /content/drive/MyDrive/BigFlow_NIDS_HPC/results/tables/baseline_repeat_summary_20261028T081359Z.csv |                              3 | True                        | Report median and spread; do not combine different runtime sessions blindly |
| vectorisation | False           |                                                                                                     |                            nan | False                       | Run the repeated benchmark cell                                             |
| parallel      | True            | /content/drive/MyDrive/BigFlow_NIDS_HPC/results/tables/parallel_repeat_summary_20261028T080037Z.csv |                              3 | True                        | Report median and spread; do not combine different runtime sessions blindly |
| io            | True            | /content/drive/MyDrive/BigFlow_NIDS_HPC/results/tables/io_repeat_summary_20261028_092958.csv        |                              3 | True                        | Report median and spread; do not combine different runtime sessions blindly |

### Correctness and full-data coverage gate

| experiment          | artifact_available   | all_rows_match_expected   | correctness_checks_pass   | eligible_for_performance_claim   | notes                             |
|:--------------------|:---------------------|:--------------------------|:--------------------------|:---------------------------------|:----------------------------------|
| Baseline            | True                 | True                      |                           | True                             | Coverage and required checks pass |
| Vectorisation       | True                 | True                      | True                      | True                             | Coverage and required checks pass |
| Parallel processing | True                 | True                      | True                      | True                             | Coverage and required checks pass |
| I/O benchmarks      | True                 | True                      |                           | True                             | Coverage and required checks pass |

### Interpretation limits

- Report means/medians and variability only from actual repeated observations.
- Cache efficiency, cache-miss rates and memory-bandwidth saturation were not directly measured unless separate counter evidence is available.
- CSV parsing and Parquet decoding are not identical operations.
- Distinguish kernel-only speedup from end-to-end pipeline speedup.
- Do not claim cold-cache measurements unless cache conditions were controlled and verified.

### Submission checklist

- [ ] Working code and reproducible execution instructions included.
- [ ] Report explains baseline, profiling, optimisations, speedup/scaling and limitations.
- [ ] Presentation reports saved experimental results; live execution is not required by the Week 12 transcript.
- [ ] Correctness and full-row coverage checks pass for every optimisation claim.
- [ ] Failed or neutral optimisations and runtime constraints are disclosed.
