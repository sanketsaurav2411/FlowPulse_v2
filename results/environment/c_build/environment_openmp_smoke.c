#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
int main(int argc, char **argv) {
    long long n = (argc > 1) ? atoll(argv[1]) : 1000000LL;
    if (n < 0) { fprintf(stderr, "n must be non-negative\n"); return 2; }
    long long sum = 0;
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum) schedule(static)
    #endif
    for (long long i = 0; i < n; ++i) sum += (i % 97);
    #ifdef _OPENMP
    printf("mode=openmp\nopenmp_version=%d\nthreads=%d\n", _OPENMP, omp_get_max_threads());
    #else
    printf("mode=serial_fallback_no_openmp\nopenmp_version=unavailable\nthreads=1\n");
    #endif
    printf("n=%lld\nchecksum=%lld\n", n, sum);
    return 0;
}
