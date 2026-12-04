#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    long long n = (argc > 1) ? atoll(argv[1]) : 1000000LL;
    if (n < 0) { fprintf(stderr, "n must be non-negative\n"); return 2; }
    long long sum = 0;
    for (long long i = 0; i < n; ++i) sum += (i % 97);
    printf("mode=serial\nn=%lld\nchecksum=%lld\n", n, sum);
    return 0;
}
