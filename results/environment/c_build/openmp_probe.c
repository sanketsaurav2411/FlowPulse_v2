
#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
#endif
int main(void) {
#ifdef _OPENMP
  printf("OPENMP_SUPPORTED %d\n", _OPENMP);
  printf("MAX_THREADS %d\n", omp_get_max_threads());
#else
  printf("OPENMP_NOT_ENABLED\n");
#endif
  return 0;
}
