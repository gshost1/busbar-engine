// Build with -O3 -march=native -fopenmp. Count only the read traffic.
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__AVX512F__)
#define ISA "avx512"
typedef __m512i vec;
#define ADD _mm512_add_epi64
#elif defined(__AVX2__)
#define ISA "avx2"
typedef __m256i vec;
#define ADD _mm256_add_epi64
#else
#define ISA "plain"
typedef uint64_t vec;
#define ADD(a,b) ((a)+(b))
#endif

static uint64_t read_buffer(const vec *p, size_t n, int threads) {
    uint64_t sum = 0;
    #pragma omp parallel num_threads(threads) reduction(+:sum)
    {
        vec acc = {0};
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) acc = ADD(acc, p[i]);
        union { vec v; uint64_t lanes[sizeof(vec)/8]; } u = {acc};
        for (size_t i = 0; i < sizeof(vec)/8; i++) sum += u.lanes[i];
    }
    return sum;
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    size_t bytes = strtoull(argv[1], NULL, 10);
    omp_set_dynamic(0);
    for (int a = 2; a < argc; a++) {
        int threads = atoi(argv[a]);
        uint64_t *p = aligned_alloc(64, bytes);
        if (!p) return 2;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = 0; i < bytes/8; i++) p[i] = i+1;
        printf("{\"isa\":\"%s\",\"threads\":%d,\"passes_GBs\":[", ISA, threads);
        for (int pass = 0; pass < 5; pass++) {
            double start = omp_get_wtime();
            uint64_t sum = read_buffer((vec *)p, bytes/sizeof(vec), threads);
            double seconds = omp_get_wtime()-start;
            if (sum != (bytes/8)*(bytes/8+1)/2) return 3;
            printf("%s%.5f", pass ? "," : "", bytes/seconds/1e9);
        }
        puts("]}");
        fflush(stdout);
        free(p);
    }
    return 0;
}
