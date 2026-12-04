"""Worker module for partition-parallel W2 analytics across Parquet partitions.

Kept in an importable module so ProcessPoolExecutor with the 'spawn' start
method can import the worker cleanly without fork-after-threads deadlocks.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def process_one_partition_w2(args):
    """Compute W2 numeric summaries over a single Parquet partition."""
    path_str, cols, batch_rows = args
    pf = pq.ParquetFile(path_str)
    acc = {c: [0, 0, 0, 0, 0, 0.0, None, None] for c in cols}
    rows_file = 0
    for batch in pf.iter_batches(batch_size=batch_rows, columns=cols, use_threads=False):
        rows_file += batch.num_rows
        frame = batch.to_pandas()
        for c in cols:
            a = pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            st = acc[c]
            st[0] += int(a.size)
            st[1] += int(np.isnan(a).sum())
            st[2] += int(np.isposinf(a).sum())
            st[3] += int(np.isneginf(a).sum())
            fin = a[np.isfinite(a)]
            if fin.size:
                st[4] += int(fin.size)
                st[5] += float(fin.sum(dtype=np.float64))
                mn, mx = float(fin.min()), float(fin.max())
                st[6] = mn if st[6] is None else min(st[6], mn)
                st[7] = mx if st[7] is None else max(st[7], mx)
        del frame, batch
    return rows_file, acc
