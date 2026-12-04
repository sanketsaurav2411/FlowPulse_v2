"""Correctness tests for the numeric summary workload and C/OpenMP kernels."""
from pathlib import Path
import ctypes
import math
import shutil
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
C_KERNEL = REPO_ROOT / "src" / "parallel_kernel.c"


def python_reference_summary(values):
    """Pure-Python reference matching the shared W1/W2/W3 summary semantics."""
    rows = len(values)
    nan_count = posinf_count = neginf_count = finite_count = 0
    finite_sum = 0.0
    finite_min = None
    finite_max = None
    for raw in values:
        x = float(raw)
        if math.isnan(x):
            nan_count += 1
        elif math.isinf(x):
            if x > 0:
                posinf_count += 1
            else:
                neginf_count += 1
        else:
            finite_count += 1
            finite_sum += x
            finite_min = x if finite_min is None else min(finite_min, x)
            finite_max = x if finite_max is None else max(finite_max, x)
    return {
        "rows": rows,
        "null_or_nan_count": nan_count,
        "positive_infinity_count": posinf_count,
        "negative_infinity_count": neginf_count,
        "finite_count": finite_count,
        "finite_sum": finite_sum,
        "finite_min": finite_min,
        "finite_max": finite_max,
    }


FIXTURES = [
    [0.0, 1.25, -2.5, 3.0, float("nan"), float("inf"), float("-inf")],
    [],
    [float("nan"), float("inf"), float("-inf")],
    [1e12, 1.0, -1e12, 0.25, 0.75],
]


class CSummary(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_uint64),
        ("nan_count", ctypes.c_uint64),
        ("posinf_count", ctypes.c_uint64),
        ("neginf_count", ctypes.c_uint64),
        ("finite_count", ctypes.c_uint64),
        ("sum", ctypes.c_double),
        ("min_value", ctypes.c_double),
        ("max_value", ctypes.c_double),
    ]


def _to_dict(c_sum: CSummary):
    return {
        "rows": int(c_sum.rows),
        "null_or_nan_count": int(c_sum.nan_count),
        "positive_infinity_count": int(c_sum.posinf_count),
        "negative_infinity_count": int(c_sum.neginf_count),
        "finite_count": int(c_sum.finite_count),
        "finite_sum": float(c_sum.sum),
        "finite_min": float(c_sum.min_value) if c_sum.finite_count else None,
        "finite_max": float(c_sum.max_value) if c_sum.finite_count else None,
    }


def _assert_summary_close(ref, cand, label):
    for k in ("rows", "null_or_nan_count", "positive_infinity_count", "negative_infinity_count", "finite_count", "finite_min", "finite_max"):
        assert ref[k] == cand[k], f"{label}: mismatch on {k}: {ref[k]} vs {cand[k]}"
    tol = max(1e-8, 1e-10 * max(abs(ref["finite_sum"]), abs(cand["finite_sum"]), 1.0))
    assert abs(ref["finite_sum"] - cand["finite_sum"]) <= tol, f"{label}: sum diff"


def test_python_reference_fixtures():
    assert python_reference_summary(FIXTURES[0])["finite_count"] == 4
    assert python_reference_summary(FIXTURES[1])["finite_min"] is None
    assert python_reference_summary(FIXTURES[2])["finite_count"] == 0
    assert python_reference_summary(FIXTURES[3])["finite_sum"] == 2.0


def test_c_and_openmp_kernels_when_gcc_available(tmp_path):
    assert C_KERNEL.is_file(), f"Missing C kernel: {C_KERNEL}"
    gcc = shutil.which("gcc") or shutil.which("cc")
    if gcc is None:
        return  # Skip native compile gracefully on environments without gcc

    serial_so = tmp_path / "libsummary_serial.so"
    omp_so = tmp_path / "libsummary_openmp.so"
    subprocess.run([gcc, "-O3", "-std=c11", "-fPIC", "-shared", str(C_KERNEL), "-o", str(serial_so), "-lm"], check=True)
    omp_build = subprocess.run([gcc, "-O3", "-std=c11", "-fPIC", "-shared", "-fopenmp", str(C_KERNEL), "-o", str(omp_so), "-lm"], check=False)

    lib_s = ctypes.CDLL(str(serial_so))
    for fn_name in ("summary_serial_aliasing_baseline", "summary_serial"):
        fn = getattr(lib_s, fn_name)
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t, ctypes.POINTER(CSummary)]
        for i, data in enumerate(FIXTURES):
            arr = (ctypes.c_double * len(data))(*data)
            out = CSummary()
            fn(arr, len(data), ctypes.byref(out))
            _assert_summary_close(python_reference_summary(data), _to_dict(out), f"{fn_name} fixture {i}")

    if omp_build.returncode == 0 and omp_so.exists():
        lib_omp = ctypes.CDLL(str(omp_so))
        fn_omp = lib_omp.summary_openmp
        fn_omp.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(CSummary)]
        for t in (1, 2, 4):
            for i, data in enumerate(FIXTURES):
                arr = (ctypes.c_double * len(data))(*data)
                out = CSummary()
                fn_omp(arr, len(data), t, ctypes.byref(out))
                _assert_summary_close(python_reference_summary(data), _to_dict(out), f"openmp t={t} fixture {i}")
