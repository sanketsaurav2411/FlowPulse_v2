#include <stddef.h>
#include <math.h>
#include <stdint.h>

typedef struct {
    uint64_t rows;
    uint64_t nan_count;
    uint64_t posinf_count;
    uint64_t neginf_count;
    uint64_t finite_count;
    double sum;
    double min_value;
    double max_value;
} Summary;

static void init_summary(Summary *s) {
    s->rows = 0;
    s->nan_count = 0;
    s->posinf_count = 0;
    s->neginf_count = 0;
    s->finite_count = 0;
    s->sum = 0.0;
    s->min_value = INFINITY;
    s->max_value = -INFINITY;
}

static void add_value(Summary *s, double x) {
    s->rows++;
    if (isnan(x)) { s->nan_count++; return; }
    if (isinf(x)) {
        if (x > 0) s->posinf_count++;
        else s->neginf_count++;
        return;
    }
    s->finite_count++;
    s->sum += x;
    if (x < s->min_value) s->min_value = x;
    if (x > s->max_value) s->max_value = x;
}

/* Preserved intentionally as a before/after compiler-aliasing diagnostic:
 * Updating struct fields through unqualified `Summary *out` on every element
 * prevents register promotion under C11 strict-aliasing rules. */
void summary_serial_aliasing_baseline(const double *x, size_t n, Summary *out) {
    init_summary(out);
    for (size_t i = 0; i < n; ++i) add_value(out, x[i]);
    if (out->finite_count == 0) { out->min_value = NAN; out->max_value = NAN; }
}

/* Fixed serial reference: accumulates into local stack scalars with restrict
 * qualifiers so GCC -O3 promotes accumulators to registers, matching OpenMP(t=1). */
void summary_serial(const double * restrict x, size_t n, Summary * restrict out) {
    uint64_t rows = 0, nan_count = 0, posinf_count = 0, neginf_count = 0, finite_count = 0;
    double sum = 0.0, min_value = INFINITY, max_value = -INFINITY;
    for (size_t i = 0; i < n; ++i) {
        double v = x[i];
        rows++;
        if (isnan(v)) nan_count++;
        else if (isinf(v)) {
            if (v > 0) posinf_count++;
            else neginf_count++;
        } else {
            finite_count++;
            sum += v;
            if (v < min_value) min_value = v;
            if (v > max_value) max_value = v;
        }
    }
    out->rows = rows;
    out->nan_count = nan_count;
    out->posinf_count = posinf_count;
    out->neginf_count = neginf_count;
    out->finite_count = finite_count;
    out->sum = sum;
    out->min_value = (finite_count == 0) ? NAN : min_value;
    out->max_value = (finite_count == 0) ? NAN : max_value;
}

#ifdef _OPENMP
#include <omp.h>
void summary_openmp(const double * restrict x, size_t n, int threads, Summary * restrict out) {
    int nt = threads > 0 ? threads : omp_get_max_threads();
    uint64_t rows = 0, nan_count = 0, posinf_count = 0, neginf_count = 0, finite_count = 0;
    double sum = 0.0, min_value = INFINITY, max_value = -INFINITY;
    #pragma omp parallel num_threads(nt) reduction(+:rows,nan_count,posinf_count,neginf_count,finite_count,sum) reduction(min:min_value) reduction(max:max_value)
    {
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            double v = x[i];
            rows++;
            if (isnan(v)) nan_count++;
            else if (isinf(v)) {
                if (v > 0) posinf_count++;
                else neginf_count++;
            } else {
                finite_count++;
                sum += v;
                if (v < min_value) min_value = v;
                if (v > max_value) max_value = v;
            }
        }
    }
    out->rows = rows;
    out->nan_count = nan_count;
    out->posinf_count = posinf_count;
    out->neginf_count = neginf_count;
    out->finite_count = finite_count;
    out->sum = sum;
    out->min_value = (finite_count == 0) ? NAN : min_value;
    out->max_value = (finite_count == 0) ? NAN : max_value;
}
#endif
