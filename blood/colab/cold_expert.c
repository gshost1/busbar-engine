// Cold experts of Mode B in host RAM: the r3 format (BITS3 of fast_pack3 in
// blood/engine/experts_fast.blood) with that file's arithmetic, one output vector per
// (token, expert) so that the caller can add hot and cold experts in one fixed order.
//
// AVX-512 VNNI, AVX2 and scalar give the same bits: the dot products are integers, and every
// float step is one IEEE operation per row in block order. Build with -ffp-contract=off.
// VBMI is not needed: the weight table has 8 entries, which the in-lane byte shuffle holds.
//
// A strip is 16 rows: blocks*192 bytes of codes (two vectors with the low 2 bits of the code, one
// with the high ones; row r in bytes 4r..4r+4), then 16 scale bytes a block.
// An expert is r3(gate) ++ r3(down) ++ r3(up).
#define _GNU_SOURCE
#include <math.h>
#include <omp.h>
#include <sched.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__x86_64__)
#include <immintrin.h>
#define X86 1
#endif

enum { SCALAR = 0, AVX2 = 1, AVX512 = 2 };
enum { E_ISA = -1, E_THREADS = -2, E_SHAPE = -3, E_NAN = -4, E_MEMORY = -5, E_INIT = -6 };
enum { MOST_ROWS = 64, BIAS = 12, AHEAD = 1024 };

static const int32_t LEVELS[8] = {1, 4, 7, 12, -1, -4, -7, -12};

typedef struct { const int8_t *q; const float *unit; const int32_t *sum; } Vec;
typedef void (*Strip)(int tn, const uint8_t *w, int blocks, const Vec *x, float (*y)[16]);

static inline float from_bits(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static inline uint32_t to_bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

static void strip_scalar(int tn, const uint8_t *w, int blocks, const Vec *x, float (*y)[16]) {
    const uint8_t *scales = w + 192 * (size_t)blocks;
    for (int t = 0; t < tn; t++) {
        for (int r = 0; r < 16; r++) {
            float acc = 0.0f;
            for (int k = 0; k < blocks; k++) {
                const uint8_t *b = w + 192 * (size_t)k + 4 * r;
                int32_t a = 0;
                for (int j = 0; j < 32; j++) {
                    int v = j / 4, c = j % 4;
                    int code = ((b[c + v / 4 * 64] >> (2 * (v % 4))) & 3) | (((b[c + 128] >> v) & 1) << 2);
                    a += LEVELS[code] * x[t].q[32 * k + j];
                }
                float s = from_bits(((uint32_t)scales[16 * k + r] << 20) + (96u << 23));
                acc = fmaf((float)a * x[t].unit[k], s, acc);
            }
            y[t][r] = acc;
        }
    }
}

#ifdef X86
#define T5 __attribute__((target("avx512f,avx512bw,avx512vnni")))
// Weights are stored one bias too large so that they are unsigned; sum takes the bias off again.
T5 static inline __attribute__((always_inline))
void strip512(const int tn, const uint8_t *w, int blocks, const Vec *x, float (*y)[16]) {
    const uint8_t *scales = w + 192 * (size_t)blocks;
    const __m512i table = _mm512_broadcast_i32x4(_mm_setr_epi8(13, 16, 19, 24, 11, 8, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    const __m512i three = _mm512_set1_epi8(3), four = _mm512_set1_epi8(4), base = _mm512_set1_epi32(96 << 23);
    __m512 acc[9];
    for (int t = 0; t < tn; t++) acc[t] = _mm512_setzero_ps();
    for (int k = 0; k < blocks; k++) {
        const uint8_t *b = w + 192 * (size_t)k;
        for (int i = 0; i < 3; i++) _mm_prefetch((const char *)b + AHEAD + 64 * i, _MM_HINT_T0);
        const __m512i two[2] = {_mm512_loadu_si512(b), _mm512_loadu_si512(b + 64)};
        const __m512i one = _mm512_loadu_si512(b + 128);
        __m512i a[9];
        for (int t = 0; t < tn; t++) a[t] = _mm512_set1_epi32(x[t].sum[k] * BIAS);
        #pragma GCC unroll 8
        for (int v = 0; v < 8; v++) {
            __m512i lo = _mm512_and_si512(_mm512_srl_epi32(two[v / 4], _mm_cvtsi32_si128(2 * (v % 4))), three);
            __m512i hi = v < 2 ? _mm512_sll_epi32(one, _mm_cvtsi32_si128(2 - v)) : _mm512_srl_epi32(one, _mm_cvtsi32_si128(v - 2));
            __m512i u = _mm512_shuffle_epi8(table, _mm512_or_si512(lo, _mm512_and_si512(hi, four)));
            #pragma GCC unroll 8
            for (int t = 0; t < tn; t++) {
                int32_t c; memcpy(&c, x[t].q + 32 * k + 4 * v, 4);
                a[t] = _mm512_dpbusd_epi32(a[t], u, _mm512_set1_epi32(c));
            }
        }
        __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(scales + 16 * k)));
        __m512 s = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(e, 20), base));
        #pragma GCC unroll 8
        for (int t = 0; t < tn; t++)
            acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(a[t]), _mm512_set1_ps(x[t].unit[k])), s, acc[t]);
    }
    for (int t = 0; t < tn; t++) _mm512_storeu_ps(y[t], acc[t]);
}

#define T2 __attribute__((target("avx2,fma")))
T2 static inline __attribute__((always_inline))
void strip256(const int tn, const uint8_t *w, int blocks, const Vec *x, float (*y)[16]) {
    const uint8_t *scales = w + 192 * (size_t)blocks;
    const __m256i table = _mm256_broadcastsi128_si256(_mm_setr_epi8(13, 16, 19, 24, 11, 8, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    const __m256i three = _mm256_set1_epi8(3), four = _mm256_set1_epi8(4), ones = _mm256_set1_epi16(1);
    const __m256i base = _mm256_set1_epi32(96 << 23);
    for (int h = 0; h < 2; h++) {           // rows 0..8, then 8..16
        __m256 acc[4];
        for (int t = 0; t < tn; t++) acc[t] = _mm256_setzero_ps();
        for (int k = 0; k < blocks; k++) {
            const uint8_t *b = w + 192 * (size_t)k + 32 * h;
            const __m256i two[2] = {_mm256_loadu_si256((const __m256i *)b), _mm256_loadu_si256((const __m256i *)(b + 64))};
            const __m256i one = _mm256_loadu_si256((const __m256i *)(b + 128));
            __m256i a[4];
            for (int t = 0; t < tn; t++) a[t] = _mm256_set1_epi32(x[t].sum[k] * BIAS);
            for (int v = 0; v < 8; v++) {
                __m256i lo = _mm256_and_si256(_mm256_srl_epi32(two[v / 4], _mm_cvtsi32_si128(2 * (v % 4))), three);
                __m256i hi = v < 2 ? _mm256_sll_epi32(one, _mm_cvtsi32_si128(2 - v)) : _mm256_srl_epi32(one, _mm_cvtsi32_si128(v - 2));
                __m256i u = _mm256_shuffle_epi8(table, _mm256_or_si256(lo, _mm256_and_si256(hi, four)));
                for (int t = 0; t < tn; t++) {
                    int32_t c; memcpy(&c, x[t].q + 32 * k + 4 * v, 4);
                    // Two products are at most 2*24*127, so the 16-bit sums never saturate.
                    __m256i p = _mm256_maddubs_epi16(u, _mm256_set1_epi32(c));
                    a[t] = _mm256_add_epi32(a[t], _mm256_madd_epi16(p, ones));
                }
            }
            __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(scales + 16 * k + 8 * h)));
            __m256 s = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(e, 20), base));
            for (int t = 0; t < tn; t++)
                acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(a[t]), _mm256_set1_ps(x[t].unit[k])), s, acc[t]);
        }
        for (int t = 0; t < tn; t++) _mm256_storeu_ps(y[t] + 8 * h, acc[t]);
    }
}

// tn is a constant of each call, so the loops over it unroll and all sums stay in registers.
T5 static void strip_avx512(int tn, const uint8_t *w, int blocks, const Vec *x, float (*y)[16]) {
    // One pass even for odd speculative batches. Larger legacy batches use tiles.
    switch (tn) {
#define TILE(N) case N: strip512(N, w, blocks, x, y); return
        TILE(3); TILE(5); TILE(6); TILE(7); TILE(9);
#undef TILE
    }
    while (tn >= 8) { strip512(8, w, blocks, x, y); tn -= 8; x += 8; y += 8; }
    if (tn >= 4) { strip512(4, w, blocks, x, y); tn -= 4; x += 4; y += 4; }
    if (tn >= 2) { strip512(2, w, blocks, x, y); tn -= 2; x += 2; y += 2; }
    if (tn) strip512(1, w, blocks, x, y);
}
T2 static void strip_avx2(int tn, const uint8_t *w, int blocks, const Vec *x, float (*y)[16]) {
    while (tn >= 4) { strip256(4, w, blocks, x, y); tn -= 4; x += 4; y += 4; }
    if (tn >= 2) { strip256(2, w, blocks, x, y); tn -= 2; x += 2; y += 2; }
    if (tn) strip256(1, w, blocks, x, y);
}
#endif

/// Whether this CPU, and its operating system, can run a path.
int cold_supports(int isa) {
    if (isa == SCALAR) return 1;
#ifdef X86
    __builtin_cpu_init();
    if (isa == AVX2) return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (isa == AVX512) return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                              __builtin_cpu_supports("avx512vnni");
#endif
    return 0;
}

static Strip strip_of(int isa) {
#ifdef X86
    if (isa == AVX512) return strip_avx512;
    if (isa == AVX2) return strip_avx2;
#endif
    return strip_scalar;
}

/// 32 values to signed bytes, 127 at the largest. False if one is not finite.
static int bytes_of(const float *v, int8_t *q, float *unit, int32_t *sum) {
    uint32_t peak = 0;
    for (int j = 0; j < 32; j++) { uint32_t b = to_bits(v[j]) & 0x7fffffff; peak = b > peak ? b : peak; }
    float top = from_bits(peak);
    float up = top < 1e-30f ? 0.0f : 127.0f / top;
    int32_t total = 0;
    for (int j = 0; j < 32; j++) {
        int32_t c = (int32_t)(to_bits(v[j] * up + 12582912.0f) & 255);
        c = ((c + 128) & 255) - 128;
        q[j] = (int8_t)c;
        total += c;
    }
    *unit = top * (1.0f / 127.0f);
    *sum = -total;
    return peak < 0x7f800000;
}

/// silu(min(gate,10)) * clamp(up,+-10) * weight, 32 values.
static void activate(const float *g, const float *u, float weight, float *out) {
    for (int i = 0; i < 32; i++) {
        float a = g[i] > 10.0f ? 10.0f : g[i];
        float b = u[i] > 10.0f ? 10.0f : u[i] < -10.0f ? -10.0f : u[i];
        float x = a < -80.0f ? 80.0f : -a;
        float t = x * 1.4426950408889634f + 12582912.0f;
        float k = t - 12582912.0f;
        float r = (x - k * 0.693359375f) + k * 2.12194440e-4f;
        float p = 1.0f / 720.0f;
        p = p * r + 1.0f / 120.0f;
        p = p * r + 1.0f / 24.0f;
        p = p * r + 1.0f / 6.0f;
        p = p * r + 0.5f;
        p = p * r + 1.0f;
        p = p * r + 1.0f;
        float e = from_bits(to_bits(p) + (to_bits(t) << 23));
        out[i] = a / (1.0f + e) * b * weight;
    }
}

static int g_isa = -1, g_threads = 0;
static _Thread_local uint8_t *g_room = NULL;
static _Thread_local size_t g_bytes = 0;

/// Starts the threads and pins thread i to cpus[i] for good, except thread 0: that is the caller,
/// whose affinity stays as it is. isa < 0 takes the best this CPU has; one it lacks is refused.
/// Returns the path in use or an error. Every cold_run must come from the thread that called this.
int cold_init(int threads, const int *cpus, int isa) {
    if (isa > AVX512 || (isa >= 0 && !cold_supports(isa))) return E_ISA;
    if (threads < 1 || threads > 1024) return E_THREADS;
    if (isa < 0) for (isa = AVX512; !cold_supports(isa); isa--) {}
    omp_set_dynamic(0);
    int got = 0, bad = 0;
    #pragma omp parallel num_threads(threads) reduction(+ : got, bad)
    {
        got += 1;
        int i = omp_get_thread_num();
#ifdef __linux__
        if (cpus && i > 0) {
            cpu_set_t *set = CPU_ALLOC(4096);
            size_t size = CPU_ALLOC_SIZE(4096);
            CPU_ZERO_S(size, set);
            CPU_SET_S(cpus[i], size, set);
            bad += sched_setaffinity(0, size, set) != 0;
            CPU_FREE(set);
        }
#else
        (void)i; (void)cpus;
#endif
    }
    if (got != threads || bad) return E_THREADS;
    g_isa = isa;
    g_threads = threads;
    return isa;
}

static int64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static size_t round64(size_t v) { return (v + 63) & ~(size_t)63; }

/// nu experts, each once, for all their tokens: use i in from[e]..from[e+1] is token who[i] with
/// weight weight[i], and out[i*n..] becomes its output. x is [tokens][n] BF16.
/// span receives the start and end on CLOCK_MONOTONIC in ns.
int cold_run(int nu, const uint8_t *const *expert, const int *from, const int *who, const float *weight,
             int tokens, int n, int ff, const uint16_t *x, float *out, int64_t *span) {
    span[0] = span[1] = now();
    if (g_isa < 0) return E_INIT;
    if (nu < 0 || tokens < 1 || tokens > MOST_ROWS || n < 32 || ff < 32 || n % 32 || ff % 32) return E_SHAPE;
    if (nu == 0) return 0;
    for (int e = 0; e < nu; e++) {
        if (from[e + 1] <= from[e] || from[e + 1] - from[e] > MOST_ROWS || !expert[e]) return E_SHAPE;
        for (int i = from[e]; i < from[e + 1]; i++) if (who[i] < 0 || who[i] >= tokens) return E_SHAPE;
    }
    const int nb = n / 32, mb = ff / 32, uses = from[nu];
    // Write quantized hidden blocks in their final layout. The barrier at
    // the end of gate/up publishes them directly to the down strips.
    size_t sizes[6] = {round64((size_t)tokens * n), round64((size_t)tokens * nb * 4), round64((size_t)tokens * nb * 4),
                       round64((size_t)uses * ff), round64((size_t)uses * mb * 4), round64((size_t)uses * mb * 4)};
    size_t need = 0;
    for (int i = 0; i < 6; i++) need += sizes[i];
    if (need > g_bytes) {
        free(g_room);
        g_bytes = 0;
        g_room = aligned_alloc(64, round64(need));
        if (!g_room) return E_MEMORY;
        g_bytes = need;
    }
    uint8_t *at[6], *p = g_room;
    for (int i = 0; i < 6; i++) { at[i] = p; p += sizes[i]; }
    int8_t *xq = (int8_t *)at[0]; float *xu = (float *)at[1]; int32_t *xs = (int32_t *)at[2];
    int8_t *yq = (int8_t *)at[3]; float *yu = (float *)at[4]; int32_t *ys = (int32_t *)at[5];

    const Strip strip = strip_of(g_isa);
    const size_t in_strip = 208 * (size_t)nb, out_strip = 208 * (size_t)mb;
    const size_t down = in_strip * (ff / 16), up = down + out_strip * (n / 16);
    int bad = 0;
    #pragma omp parallel num_threads(g_threads) reduction(| : bad)
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < tokens * nb; i++) {
            float v[32];
            for (int j = 0; j < 32; j++) v[j] = from_bits((uint32_t)x[32 * (size_t)i + j] << 16);
            bad |= !bytes_of(v, xq + 32 * (size_t)i, xu + i, xs + i);
        }
        // Gate and up of 32 rows.
        #pragma omp for schedule(dynamic, 1)
        for (int job = 0; job < nu * mb; job++) {
            int e = job / mb, a = job % mb, tn = from[e + 1] - from[e];
            Vec v[MOST_ROWS];
            float g[2][MOST_ROWS][16], u[2][MOST_ROWS][16];
            for (int t = 0; t < tn; t++) {
                size_t w = who[from[e] + t];
                v[t] = (Vec){xq + w * n, xu + w * nb, xs + w * nb};
            }
            for (int h = 0; h < 2; h++) strip(tn, expert[e] + (2 * a + h) * in_strip, nb, v, g[h]);
            for (int h = 0; h < 2; h++) strip(tn, expert[e] + up + (2 * a + h) * in_strip, nb, v, u[h]);
            for (int t = 0; t < tn; t++) {
                float gate[32], more[32], hid[32];
                for (int h = 0; h < 2; h++) { memcpy(gate + 16 * h, g[h][t], 64); memcpy(more + 16 * h, u[h][t], 64); }
                activate(gate, more, weight[from[e] + t], hid);
                size_t pos = (size_t)(from[e] + t) * mb + a;
                bad |= !bytes_of(hid, yq + 32 * pos, yu + pos, ys + pos);
            }
        }
        #pragma omp for schedule(dynamic, 1)
        for (int job = 0; job < nu * nb; job++) {
            int e = job / nb, a = job % nb, tn = from[e + 1] - from[e];
            Vec v[MOST_ROWS];
            float z[MOST_ROWS][16];
            for (int t = 0; t < tn; t++) {
                size_t w = from[e] + t;
                v[t] = (Vec){yq + w * ff, yu + w * mb, ys + w * mb};
            }
            for (int h = 0; h < 2; h++) {
                strip(tn, expert[e] + down + (2 * a + h) * out_strip, mb, v, z);
                for (int t = 0; t < tn; t++) {
                    for (int j = 0; j < 16; j++) bad |= !isfinite(z[t][j]);
                    memcpy(out + (size_t)(from[e] + t) * n + 32 * a + 16 * h, z[t], 64);
                }
            }
        }
    }
    span[1] = now();
    return bad ? E_NAN : 0;
}

/// Synthetic experts. Every code is a valid weight, so codes are random bits; scales are random in
/// two octaves that keep the activations near one. ids[i] is the seed of expert i.
int cold_fill(uint8_t *out, int count, const int64_t *ids, int n, int ff) {
    if (g_threads < 1) return E_INIT;
    if (n % 32 || ff % 32) return E_SHAPE;
    const int rows[3] = {ff, n, ff}, cols[3] = {n, ff, n};
    const size_t bytes = 208 * ((size_t)n / 32) * (ff / 16) * 2 + 208 * ((size_t)ff / 32) * (n / 16);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(g_threads)
    for (int i = 0; i < count; i++) {
        uint8_t *p = out + i * bytes;
        uint64_t s = ((uint64_t)ids[i] + 1) * 0x9e3779b97f4a7c15u;
        for (int m = 0; m < 3; m++) for (int j = 0; j < rows[m] / 16; j++) {
            size_t codes = 192 * (size_t)(cols[m] / 32), all = codes + cols[m] / 32 * 16;
            for (size_t b = 0; b < all; b += 8) {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                uint64_t v = s * 0x2545f4914f6cdd1du;
                if (b >= codes) v = ((v >> 4) & 0x0f0f0f0f0f0f0f0fu) + 0xa8a8a8a8a8a8a8a8u;
                memcpy(p + b, &v, 8);
            }
            p += all;
        }
    }
    return 0;
}

// One producer, one persistent OpenMP team. Jobs and their buffers belong to
// the caller through completion of the return DMA. The four cache lines are
// written respectively by the copy stream, the planner, the cold team and
// whoever copied the overflow.
//
// Overflow: the cores and PCIe read the same RAM, but each has a limit of its
// own. So the worker sends a few cold experts of a layer to spare slots of the
// device, which computes them, while the team computes the others.
#include <pthread.h>
#include <stdatomic.h>
#include <errno.h>
enum { TOP = 6, MAX_K = 9, PAIRS = TOP * MAX_K, TIMEOUT = -7, BAD_ID = -8, E_DRIVER = -9,
       MAX_OVER = 16, PLAN = 11 * PAIRS + 4 };
typedef struct Job {
    const int64_t *ids;
    const float *weights;
    const uint16_t *x;
    const int *slots;                 // hot row or ~cold row
    const uint8_t *base;
    int *plan;
    float *out;
    _Atomic int *flags;
    int k, experts, n, ff, unique, uses, error;
    int over, sent, layer;            // most experts that may overflow, and how many did
    int64_t submitted, waiting, ready, span[2];
    uint64_t mapped;                  // flags, as the device sees them
    struct Job *next;
} Job;

// The driver's calls, or none of them: then the spare slots are plain memory.
typedef struct {
    int (*attach)(void *context);
    int (*copy)(uint64_t to, const void *from, size_t bytes, void *stream);
    int (*write)(void *stream, uint64_t at, uint32_t value, unsigned flags);
    void *context, *stream;
    uint64_t slots;
    int64_t copy_ns, extra_ns;        // one expert over PCIe, and the device's work after the last
} Over;

// The hot set that follows the chat. A layer has H rows of VRAM, colds rows of RAM and `spares` more of RAM,
// so `spares` of its experts are in both. Only such a double gives up its row of VRAM: no copy back is
// needed, and at any moment every expert is whole in a row that vram or ram names. A row that is being
// written belongs to nobody there. An expert that overflows goes to the row of the double with the lowest
// rate and stays. After a layer's cold experts are done, its best cold ones are fetched, and the least of
// the hot ones are written back, over the rows of doubles that are worth more.
typedef struct { int out, expert, row; uint32_t ticket; int64_t end; } Move;
enum { MAX_MOVES = 32, USED = 1, COMING = 2, LEAVING = 4 };
typedef struct {
    int layers, experts, colds, fetch, back, queue;     // the last three: a layer's most copies in and out, and waiting ones
    int burst;                        // most copies each way behind the last layer of a pass
    int late;                         // they wait for moe_burst(): else what the host reads of the pass queues behind them
    float half_life, margin;          // tokens; least gain in the chance of a use by the next step, per token of it
    int *vram, *ram;                  // [layers][experts]: the row, or -1
    float *rate;                      // [layers][experts]: uses per token
    const uint64_t *hot;              // [layers]: first rows
    uint8_t *const *cold, *const *spare;
    const int *alias;                 // synthetic weights: the row of an expert on both sides, else NULL
    int (*copy)(void *to, uint64_t from, size_t bytes, void *stream);
    void *stream;                     // of the way back
    uint64_t mapped;
    _Atomic uint32_t *done;           // [0] in, [16] out: the last ticket whose copy has ended
    int64_t *stats;                   // uses, hot uses, cold on the CPU, overflow, fetched, written back
    Move *moves;                      // [layers][MAX_MOVES]
    int *count, *slots;               // [layers], [experts]
    uint8_t *busy, *used;             // [experts]: USED | COMING | LEAVING, of the layer at hand; USED alone
    uint32_t issued[2];
    int64_t free_at[2];               // when each way is expected to be free
    int replay;                       // no copies: they end when expected
} Follow;

typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t changed, alarm;
    pthread_t thread, timer;
    Job *head, *tail;
    int stop, error, armed, after, threads, cpus[1024];
    int owed, due, k;                 // a late burst: the last layer is done; the host has read; its tokens
    size_t bytes;
    int64_t timeout;
    Over over;
    Follow *follow;
    double cold_ns;                   // of one expert on the team, rolling median
    double cold_hist[15];
    int cold_pos, cold_count;
} Team;

#define COLD_HIST 15

double moe_cold_ns_observe(Team *t, double per_ns) {
    if (!(per_ns > 0.0) || !isfinite(per_ns)) return t->cold_ns;
    t->cold_hist[t->cold_pos] = per_ns;
    t->cold_pos = (t->cold_pos + 1) % COLD_HIST;
    if (t->cold_count < COLD_HIST) t->cold_count++;
    double tmp[COLD_HIST];
    int n = t->cold_count;
    for (int i = 0; i < n; i++) tmp[i] = t->cold_hist[i];
    for (int i = 1; i < n; i++) {
        double v = tmp[i];
        int j = i - 1;
        while (j >= 0 && tmp[j] > v) { tmp[j + 1] = tmp[j]; j--; }
        tmp[j + 1] = v;
    }
    t->cold_ns = (n & 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
    return t->cold_ns;
}

double moe_cold_ns_get(const Team *t) { return t->cold_ns; }

// Build the hot plan in route order and group the cold uses by expert.
// order is a stable sort by expert id within each token, including ties.
// The plan is rows, tokens, weights and order, then rows, tokens and weights
// of the overflow, each PAIRS long, then how many uses are hot and how many
// overflow. Outputs: hot, cold and overflow uses.
static const uint8_t *cold_at(const Follow *f, const Job *j, int64_t id, int row, size_t bytes) {
    if (!f) return j->base + bytes * (size_t)row;
    if (f->alias) return f->cold[j->layer] + bytes * (size_t)f->alias[j->layer * f->experts + id];
    return row < f->colds ? f->cold[j->layer] + bytes * (size_t)row
                          : f->spare[j->layer] + bytes * (size_t)(row - f->colds);
}

static int route(const Follow *f, Job *j, int *plan, const uint8_t **expert, int *name, int *from, int *who, float *weight) {
    int positions[PAIRS], row_of[PAIRS], count = j->k * TOP, hot = 0, hot_groups = 0;
    int *order = plan + 3 * PAIRS;
    int *hg_start = plan + 7 * PAIRS + 4;
    int *hg_cnt = plan + 8 * PAIRS + 4;
    size_t bytes = (size_t)j->n * j->ff / 512 * 208 * 3;
    for (int i = 0; i < count; i++) {
        int64_t id = j->ids[i];
        if (id < 0 || id >= j->experts) return BAD_ID;
        if (!isfinite(j->weights[i])) return E_NAN;
        row_of[i] = f ? f->slots[id] : j->slots[id];
        int at = i;
        while (at > i - i % TOP && j->ids[order[at-1]] > id) {
            order[at] = order[at-1];
            at--;
        }
        order[at] = i;
    }
    for (int i = 0; i < count; i++) {
        int64_t id = j->ids[i];
        int row = row_of[i];
        if (row >= 0) {
            int first = 1;
            for (int a = 0; a < i; a++) if (row_of[a] == row) first = 0;
            if (first) {
                int start = hot;
                for (int a = i; a < count; a++) if (row_of[a] == row) {
                    positions[a] = hot;
                    plan[hot] = row;
                    plan[PAIRS + hot] = a / TOP;
                    memcpy(plan + 2 * PAIRS + hot, j->weights + a, 4);
                    hot++;
                }
                hg_start[hot_groups] = start;
                hg_cnt[hot_groups] = hot - start;
                hot_groups++;
            }
        } else {
            int first = 1;
            for (int a = 0; a < i; a++) if (j->ids[a] == id) first = 0;
            if (first) {
                name[j->unique] = id;
                expert[j->unique++] = cold_at(f, j, id, ~row, bytes);
                for (int a = i; a < count; a++) if (j->ids[a] == id) {
                    positions[a] = PAIRS + j->uses;
                    who[j->uses] = a / TOP;
                    weight[j->uses++] = j->weights[a];
                }
                from[j->unique] = j->uses;
            }
        }
    }
    for (int i = 0; i < count; i++) order[i] = positions[order[i]];
    for (int i = hot; i < PAIRS; i++) plan[i] = -1;
    for (int i = 0; i < PAIRS; i++) plan[4 * PAIRS + i] = -1;
    plan[7 * PAIRS] = hot;
    plan[7 * PAIRS + 2] = hot_groups;
    return 0;
}

// How many of n cold experts to send so that both sides end together.
static int share(int64_t copy_ns, int64_t extra_ns, double cold_ns, int n, int most) {
    int best = 0;
    double least = n * cold_ns;
    for (int g = 1; g <= n && g <= most; g++) {
        double gpu = (double)g * copy_ns + extra_ns, cpu = (n - g) * cold_ns;
        double end = gpu > cpu ? gpu : cpu;
        if (end < least) { least = end; best = g; }
    }
    return best;
}

static int passed(const Follow *f, const Move *m, int64_t t) {
    if (f->replay) return m->end <= t;
    return (int32_t)(atomic_load_explicit(f->done + 16 * m->out, memory_order_acquire) - m->ticket) >= 0;
}

// Publish the rows whose copies have ended, and mark those that have not.
static void follow_reap(Follow *f, int L, int64_t t) {
    Move *m = f->moves + L * MAX_MOVES;
    int kept = 0;
    for (int i = 0; i < f->count[L]; i++) {
        if (passed(f, m + i, t))
            __atomic_store_n((m[i].out ? f->ram : f->vram) + L * f->experts + m[i].expert, m[i].row, __ATOMIC_RELEASE);
        else m[kept++] = m[i];
    }
    f->count[L] = kept;
    memset(f->busy, 0, f->experts);
    for (int i = 0; i < kept; i++) f->busy[m[i].expert] |= m[i].out ? LEAVING : COMING;
}

// Mark layer L for a choice in it. The experts of the job at hand, in layer `at`, are kept in used.
static void follow_mark(Follow *f, int L, int at) {
    const Move *m = f->moves + L * MAX_MOVES;
    if (L == at) memcpy(f->busy, f->used, f->experts);
    else memset(f->busy, 0, f->experts);
    for (int i = 0; i < f->count[L]; i++) f->busy[m[i].expert] |= m[i].out ? LEAVING : COMING;
}

static void follow_note(Follow *f, int L, int out, int expert, int row, int64_t copy_ns, int64_t t) {
    int64_t start = f->free_at[out] > t ? f->free_at[out] : t;
    f->free_at[out] = start + copy_ns;
    f->busy[expert] |= out ? LEAVING : COMING;
    f->moves[L * MAX_MOVES + f->count[L]++] = (Move){out, expert, row, ++f->issued[out], start + copy_ns};
}

// The double with the lowest rate that nothing uses now, or -1.
static int follow_double(const Follow *f, int L) {
    const int *v = f->vram + L * f->experts, *r = f->ram + L * f->experts;
    const float *rate = f->rate + L * f->experts;
    int best = -1;
    for (int e = 0; e < f->experts; e++)
        if (v[e] >= 0 && r[e] >= 0 && !f->busy[e] && (best < 0 || rate[e] < rate[best])) best = e;
    return best;
}

// How many of the n cold experts of a job could go to the device.
static int follow_room(const Follow *f, int L, const int *name, int n) {
    const int *v = f->vram + L * f->experts, *r = f->ram + L * f->experts;
    int doubles = 0, free = MAX_MOVES - 2 - f->count[L], come = 0;
    for (int e = 0; e < f->experts; e++) doubles += v[e] >= 0 && r[e] >= 0 && !f->busy[e];
    for (int i = 0; i < n; i++) come += !(f->busy[name[i]] & COMING);
    if (free < 0) free = 0;
    if (doubles < free) free = doubles;
    return come < free ? come : free;
}

// Give the row of a double to an expert that comes. Returns the row.
static int follow_take(Follow *f, int L, int expert, int64_t copy_ns, int64_t t) {
    int *v = f->vram + L * f->experts, old = follow_double(f, L), row = v[old];
    __atomic_store_n(v + old, -1, __ATOMIC_RELEASE);
    follow_note(f, L, 0, expert, row, copy_ns, t);
    return f->alias ? f->alias[L * f->experts + expert] : row;
}

// Which of the n cold experts of a job to send next: the one most likely to be used again.
static int follow_pick(const Follow *f, int L, const int *name, int n) {
    const float *rate = f->rate + L * f->experts;
    int pick = -1;
    for (int i = 0; i < n; i++)
        if (!(f->busy[name[i]] & COMING) && (pick < 0 || rate[name[i]] > rate[name[pick]])) pick = i;
    return pick;
}

static int follow_sign(Follow *f, const Over *o, int out) {
    if (!o->copy) atomic_store_explicit(f->done + 16 * out, f->issued[out], memory_order_release);
    else if (o->write(out ? f->stream : o->stream, f->mapped + 64 * out, f->issued[out], 0)) return E_DRIVER;
    return 0;
}

static int follow_in(const Over *o, uint64_t to, const uint8_t *from, size_t bytes) {
    if (o->copy) return o->copy(to, from, bytes, o->stream) ? E_DRIVER : 0;
    memcpy((void *)(uintptr_t)to, from, bytes);
    return 0;
}

// Count the uses and look up the rows. The ids are whole numbers of the layer, or this fails.
static int follow_observe(Follow *f, int L, const int64_t *ids, int count, int64_t t) {
    const int E = f->experts, *v = f->vram + L * E, *r = f->ram + L * E;
    float *rate = f->rate + L * E, k = (float)count / TOP, keep = exp2f(-k / f->half_life), add = (1 - keep) / k;
    for (int i = 0; i < count; i++) if (ids[i] < 0 || ids[i] >= E) return BAD_ID;
    follow_reap(f, L, t);
    memset(f->used, 0, E);
    for (int e = 0; e < E; e++) {
        rate[e] *= keep;
        f->slots[e] = v[e] < 0 ? ~r[e] : f->alias ? f->alias[L * E + e] : v[e];
    }
    for (int i = 0; i < count; i++) {
        rate[ids[i]] += add;
        f->busy[ids[i]] |= USED;
        f->used[ids[i]] = USED;
        f->stats[1] += v[ids[i]] >= 0;
    }
    f->stats[0] += count;
    return 0;
}

static float needed(float rate, int k) {
    float none = 1;
    for (int i = 0; i < k; i++) none *= rate < 1 ? 1 - rate : 0;
    return 1 - none;
}

// The best copy of a layer into VRAM (out 0) or back to RAM (out 1), and what it gains; expert < 0: none pays.
typedef struct { int expert; float gain; } Best;

static Best follow_best(const Follow *f, int L, int out, int k) {
    const int E = f->experts, *v = f->vram + L * E, *r = f->ram + L * E;
    const float *rate = f->rate + L * E;
    int a = -1, b = -1;
    if (f->count[L] >= MAX_MOVES - 1) return (Best){-1, 0};
    if (!out) {
        b = follow_double(f, L);
        for (int e = 0; e < E; e++)
            if (v[e] < 0 && !(f->busy[e] & COMING) && (a < 0 || rate[e] > rate[a])) a = e;
    } else {                    // the row of the most used double for the least used that is none
        for (int e = 0; e < E; e++) {
            if (v[e] < 0) continue;
            if (r[e] >= 0) { if (a < 0 || rate[e] > rate[a]) a = e; }
            else if (!(f->busy[e] & LEAVING) && (b < 0 || rate[e] < rate[b])) b = e;
        }
    }
    if (a < 0 || b < 0) return (Best){-1, 0};
    float gain = needed(rate[a], k) - needed(rate[b], k);
    return gain > f->margin * k ? (Best){out ? b : a, gain} : (Best){-1, 0};
}

static int follow_copy(Follow *f, const Over *o, int L, int out, int expert, size_t bytes, int64_t t) {
    const int E = f->experts;
    int *v = f->vram + L * E, *r = f->ram + L * E;
    Job j = {.layer = L};
    f->stats[4 + out]++;
    if (!out) {
        const uint8_t *from = f->replay ? NULL : cold_at(f, &j, expert, r[expert], bytes);
        int row = follow_take(f, L, expert, o->copy_ns, t);
        return f->replay ? 0 : follow_in(o, f->hot[L] + row * bytes, from, bytes);
    }
    int most = -1;
    for (int e = 0; e < E; e++) if (v[e] >= 0 && r[e] >= 0 && (most < 0 || f->rate[L * E + e] > f->rate[L * E + most])) most = e;
    int row = r[most];
    __atomic_store_n(r + most, -1, __ATOMIC_RELEASE);
    follow_note(f, L, 1, expert, row, o->copy_ns, t);
    if (f->replay) return 0;
    uint8_t *to = (uint8_t *)cold_at(f, &j, expert, row, bytes);
    uint64_t from = f->hot[L] + bytes * (size_t)(f->alias ? f->alias[L * E + expert] : v[expert]);
    if (o->copy) return f->copy(to, from, bytes, f->stream) ? E_DRIVER : 0;
    memcpy(to, (void *)(uintptr_t)from, bytes);
    return 0;
}

// The copies that need not end now. The device may still compute the job, so nothing it uses gives up its row.
static int follow_after(Follow *f, const Over *o, int L, int k, size_t bytes, int64_t t) {
    for (int out = 0; out < 2; out++) {
        int n = 0, most = out ? f->back : f->fetch, code;
        for (; n < most && f->free_at[out] - t <= f->queue * o->copy_ns; n++) {
            Best best = follow_best(f, L, out, k);
            if (best.expert < 0) break;
            if ((code = follow_copy(f, o, L, out, best.expert, bytes, t))) return code;
        }
        if (n && !f->replay && (code = follow_sign(f, o, out))) return code;
    }
    return 0;
}

// Behind the last layer the device drafts, or the host reads: the best copies of all layers, in that time.
// They slow the launches of a pass, so that there is a reason to make them here. All that the layers before
// the last one read has been read, or the last one would not have had its input; its own experts are marked.
static int follow_burst(Follow *f, const Over *o, int k, size_t bytes, int64_t t) {
    const int last = f->layers - 1;
    Best best[f->layers];
    int code;
    for (int out = 0; out < 2; out++) {
        int n = 0;
        for (int L = 0; L < f->layers; L++) {
            if (!out && L != last) follow_reap(f, L, t);
            follow_mark(f, L, last);
            best[L] = follow_best(f, L, out, k);
        }
        for (; n < f->burst; n++) {
            int at = 0;
            for (int L = 1; L < f->layers; L++) if (best[L].gain > best[at].gain) at = L;
            if (best[at].expert < 0) break;
            follow_mark(f, at, last);
            if ((code = follow_copy(f, o, at, out, best[at].expert, bytes, t))) return code;
            follow_mark(f, at, last);
            best[at] = follow_best(f, at, out, k);
        }
        if (n && !f->replay && (code = follow_sign(f, o, out))) return code;
    }
    return 0;
}

/// For a stopped team: publish what has ended, then one round of copies in every layer, as if
/// k tokens came next (0: no copies). Returns how many copies are on their way, or an error.
int follow_round(Follow *f, const Over *o, int k, size_t bytes) {
    int left = 0;
    for (int L = 0; L < f->layers; L++) {
        follow_reap(f, L, now());
        int code = k ? follow_after(f, o, L, k, bytes, now()) : 0;
        if (code) return code;
        left += f->count[L];
    }
    return left;
}

/// The decisions of the worker over a recorded trace [steps][layers][k][TOP], without weights. A layer
/// takes the device gpu_ns, or as long as its cold experts and its overflow. Returns the ns of all steps;
/// rest_ns: between two passes. alone gets the part that cold experts and overflow alone take.
double follow_replay(Follow *f, const Over *o, const int16_t *ids, int steps, int k, int most, double cold_ns,
                     int64_t gpu_ns, int64_t rest_ns, double *alone) {
    int64_t t = 0;
    *alone = 0;
    f->replay = 1;
    for (int s = 0; s < steps; s++) for (int L = 0; L < f->layers; L++, ids += k * TOP) {
        int64_t id[PAIRS];
        int name[PAIRS], n = 0;
        for (int i = 0; i < k * TOP; i++) id[i] = ids[i];
        if (follow_observe(f, L, id, k * TOP, t)) return -1;
        for (int i = 0; i < k * TOP; i++) {
            int fresh = f->slots[id[i]] < 0;
            for (int a = 0; a < n; a++) fresh &= name[a] != id[i];
            if (fresh) name[n++] = id[i];
        }
        int room = most ? follow_room(f, L, name, n) : 0;
        int64_t behind = f->free_at[0] > t ? f->free_at[0] - t : 0;
        int g = share(o->copy_ns, o->extra_ns + behind, cold_ns, n, most < room ? most : room);
        for (int s = 0; s < g; s++) {
            int pick = follow_pick(f, L, name, n);
            follow_take(f, L, name[pick], o->copy_ns, t);
        }
        f->stats[2] += n - g;
        f->stats[3] += g;
        int64_t cpu = (int64_t)((n - g) * cold_ns), over = g ? f->free_at[0] + o->extra_ns - t : 0;
        int64_t both = cpu > over ? cpu : over;
        *alone += both;
        if (follow_after(f, o, L, k, 0, t + cpu)) return -1;
        if (L == f->layers - 1 && follow_burst(f, o, k, 0, t + cpu)) return -1;
        t += both > gpu_ns ? both : gpu_ns;
        if (L == f->layers - 1) t += rest_ns;
    }
    return t;
}

// Move g experts from the team's list to the overflow: those with the fewest uses, as a use costs the
// device time, but the team next to nothing. With a hot set that follows they stay there, so those that
// are the most likely to be used again, each to the row of a double.
static void divide(Job *j, int g, int *plan, const uint8_t **expert, int *name, int *from, int *who, float *weight,
                   const uint8_t **sent, int *row, Follow *f, int64_t copy_ns) {
    int slot[PAIRS], moved[PAIRS], old = j->unique, uses = 0, over = 0, kept = 0;
    for (int e = 0; e < old; e++) slot[e] = -1;
    for (int s = 0; s < g; s++) {
        int pick = f ? follow_pick(f, j->layer, name, old) : -1;
        for (int e = 0; e < old && !f; e++)
            if (slot[e] < 0 && (pick < 0 || from[e+1] - from[e] < from[pick+1] - from[pick])) pick = e;
        slot[pick] = s;
        sent[s] = expert[pick];
        row[s] = f ? follow_take(f, j->layer, name[pick], copy_ns, j->ready) : s;
    }
    int *rows = plan + 4 * PAIRS;
    int *og_start = plan + 9 * PAIRS + 4;
    int *og_cnt = plan + 10 * PAIRS + 4;
    int over_groups = 0;
    for (int e = 0, start = 0; e < old; e++) {
        int end = from[e+1];
        int ostart = over;
        for (int i = start; i < end; i++) {
            if (slot[e] >= 0) {
                rows[over] = row[slot[e]];
                rows[PAIRS + over] = who[i];
                memcpy(rows + 2 * PAIRS + over, weight + i, 4);
                moved[i] = 2 * PAIRS + over++;
            } else {
                who[uses] = who[i];
                weight[uses] = weight[i];
                moved[i] = PAIRS + uses++;
            }
        }
        if (slot[e] >= 0) {
            og_start[over_groups] = ostart;
            og_cnt[over_groups] = over - ostart;
            over_groups++;
        } else {
            expert[kept++] = expert[e];
            from[kept] = uses;
        }
        start = end;
    }
    int *order = plan + 3 * PAIRS;
    for (int i = 0; i < j->k * TOP; i++) if (order[i] >= PAIRS) order[i] = moved[order[i] - PAIRS];
    j->unique = kept;
    j->uses = uses;
    j->sent = g;
    plan[7 * PAIRS + 1] = over;
    plan[7 * PAIRS + 3] = over_groups;
}

static int execute(Team *team, Job *j) {
    int plan[PLAN] = {0}, from[PAIRS+1] = {0}, who[PAIRS];
    float weight[PAIRS];
    const uint8_t *expert[PAIRS], *sent[MAX_OVER];
    int name[PAIRS], row[MAX_OVER];
    Over *o = &team->over;
    Follow *f = team->follow;
    j->waiting = now();
    while (!atomic_load_explicit(j->flags, memory_order_acquire)) {
        if (now() - j->submitted >= team->timeout) return TIMEOUT;
#ifdef X86
        _mm_pause();
#endif
    }
    j->ready = now();
    size_t bytes = (size_t)j->n * j->ff / 512 * 208 * 3;
    int code = f ? follow_observe(f, j->layer, j->ids, j->k * TOP, j->ready) : 0;
    if (code || (code = route(f, j, plan, expert, name, from, who, weight))) return code;
    int most = j->over;
    int64_t extra = o->extra_ns;
    if (f && most) {
        int room = follow_room(f, j->layer, name, j->unique);
        most = most < room ? most : room;
        extra += f->free_at[0] > j->ready ? f->free_at[0] - j->ready : 0;
    }
    if (most && (code = share(o->copy_ns, extra, team->cold_ns, j->unique, most)))
        divide(j, code, plan, expert, name, from, who, weight, sent, row, f, o->copy_ns);
    uint64_t slots = f ? f->hot[j->layer] : o->slots;
    if (f) {
        f->stats[2] += j->unique;
        f->stats[3] += j->sent;
    }
    // First the copies: they are the long way.
    if (o->copy) {
        for (int s = 0; s < j->sent; s++)
            if (o->copy(slots + row[s] * bytes, sent[s], bytes, o->stream)) return E_DRIVER;
        if (j->sent && f && follow_sign(f, o, 0)) return E_DRIVER;
        if (j->sent && o->write(o->stream, j->mapped + 48 * sizeof(int), 1, 0)) return E_DRIVER;
    } else {
        for (int s = 0; s < j->sent; s++) memcpy((uint8_t *)slots + row[s] * bytes, sent[s], bytes);
        if (j->sent && f) follow_sign(f, o, 0);
        if (j->sent) atomic_store_explicit(j->flags + 48, 1, memory_order_release);
    }
    pthread_mutex_lock(&team->lock);
    if (!team->error) {
        if (!j->sent) atomic_store_explicit(j->flags + 48, 1, memory_order_release);
        memcpy(j->plan, plan, sizeof(plan));
        atomic_store_explicit(j->flags + 16, 1, memory_order_release);
        pthread_cond_broadcast(&team->changed);
    }
    code = team->error;
    pthread_mutex_unlock(&team->lock);
    if (code) return code;
    if (!j->unique) {
        for (int i = 0; i < j->k * j->n; i++)
            if ((j->x[i] & 0x7f80) == 0x7f80) return E_NAN;
    }
    code = cold_run(j->unique, expert, from, who, weight, j->k, j->n, j->ff, j->x, j->out, j->span);
    if (!code && j->unique > 1)
        moe_cold_ns_observe(team, (double)(j->span[1] - j->span[0]) / j->unique);
    return code;
}

// A failed worker must never strand a CUDA stream on an unsignalled word.
// Fail closed, make even an unplanned launch safe, and reject further jobs.
static void fail(Team *team, int error) {
    team->error = error;
    for (Job *j = team->head; j; j = j->next) {
        j->error = error;
        if (!atomic_load(j->flags + 16)) {
            memset(j->plan, 0, PLAN * sizeof(int));
            memset(j->plan, 0xff, PAIRS * sizeof(int));
            memset(j->plan + 4 * PAIRS, 0xff, PAIRS * sizeof(int));
            atomic_store(j->flags + 16, 1);
        }
        atomic_store(j->flags + 32, 1);
        atomic_store(j->flags + 48, 1);
    }
    pthread_cond_broadcast(&team->changed);
}

static void *watchdog(void *arg) {
    Team *t = arg;
    pthread_mutex_lock(&t->lock);
    while (!t->stop && !t->error) {
        if (!t->head) {
            t->armed = 0;
            pthread_cond_wait(&t->alarm, &t->lock);
        } else {
            int64_t end = t->head->submitted + t->timeout;
            struct timespec until = {end / 1000000000, end % 1000000000};
            if (pthread_cond_timedwait(&t->alarm, &t->lock, &until) == ETIMEDOUT &&
                t->head && now() - t->head->submitted >= t->timeout) fail(t, TIMEOUT);
        }
    }
    pthread_mutex_unlock(&t->lock);
    return NULL;
}

static void *worker(void *arg) {
    Team *t = arg;
    // The initiating Python thread has restricted affinity. Give the new
    // team its own pins without changing that thread or torch's affinity.
    int bad = 0, got = 0;
    omp_set_dynamic(0);
    #pragma omp parallel num_threads(t->threads) reduction(+:bad,got)
    {
        got++;
#ifdef __linux__
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(t->cpus[omp_get_thread_num()], &set);
        bad += sched_setaffinity(0, sizeof(set), &set) != 0;
#endif
    }
    int driver = t->over.attach ? t->over.attach(t->over.context) : 0;
    pthread_mutex_lock(&t->lock);
    if (bad || got != t->threads) fail(t, E_THREADS);
    if (driver) fail(t, E_DRIVER);
    while (!t->error && !t->stop) {
        Job *j = t->head;
        if (!j && t->owed && t->due) {
            t->owed = t->due = 0;
            t->after = 1;
            pthread_mutex_unlock(&t->lock);
            int code = follow_burst(t->follow, &t->over, t->k, t->bytes, now());
            pthread_mutex_lock(&t->lock);
            t->after = 0;
            pthread_cond_broadcast(&t->changed);
            if (code) { fail(t, code); break; }
            continue;
        }
        if (!j) {
            pthread_cond_wait(&t->changed, &t->lock);
            continue;
        }
        t->owed = t->due = 0;               // too late: the device reads the layers of the next pass
        pthread_mutex_unlock(&t->lock);
        int code = execute(t, j);
        pthread_mutex_lock(&t->lock);
        if (t->error) break;
        if (code) { fail(t, code); break; }
        int layer = j->layer, k = j->k;     // the job may be reused as soon as it is done
        size_t bytes = (size_t)j->n * j->ff / 512 * 208 * 3;
        t->head = j->next;
        if (!t->head) t->tail = NULL;
        atomic_store_explicit(j->flags + 32, 1, memory_order_release);
        pthread_cond_broadcast(&t->changed);
        if (t->follow) {
            int last = layer == t->follow->layers - 1, late = last && t->follow->late;
            t->after = 1;
            t->owed = late;
            t->k = k;
            t->bytes = bytes;
            pthread_mutex_unlock(&t->lock);
            code = follow_after(t->follow, &t->over, layer, k, bytes, now());
            if (!code && last && !late) code = follow_burst(t->follow, &t->over, k, bytes, now());
            pthread_mutex_lock(&t->lock);
            t->after = 0;
            pthread_cond_broadcast(&t->changed);
            if (code) { fail(t, code); break; }
        }
    }
    pthread_mutex_unlock(&t->lock);
    free(g_room);
    return NULL;
}

Team *moe_open(int threads, const int *cpus, int timeout_ms, const Over *over, Follow *follow) {
    if (threads < 1 || threads != g_threads || timeout_ms < 1) return NULL;
    Team *t = calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->threads = threads;
    memcpy(t->cpus, cpus, threads * sizeof(int));
    t->timeout = (int64_t)timeout_ms * 1000000;
    if (over) t->over = *over;
    t->follow = follow;
    t->cold_ns = 100000;
    for (int i = 0; i < 3; i++) t->cold_hist[i] = t->cold_ns;
    t->cold_pos = 3;
    t->cold_count = 3;
    pthread_mutex_init(&t->lock, NULL);
    pthread_condattr_t attr;
    pthread_condattr_init(&attr);
    pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    pthread_cond_init(&t->changed, &attr);
    pthread_cond_init(&t->alarm, &attr);
    pthread_condattr_destroy(&attr);
    if (!pthread_create(&t->timer, NULL, watchdog, t)) {
        if (!pthread_create(&t->thread, NULL, worker, t)) return t;
        pthread_mutex_lock(&t->lock);
        t->stop = 1;
        pthread_cond_signal(&t->alarm);
        pthread_cond_broadcast(&t->changed);
        pthread_mutex_unlock(&t->lock);
        pthread_join(t->timer, NULL);
    }
    pthread_cond_destroy(&t->changed);
    pthread_cond_destroy(&t->alarm);
    pthread_mutex_destroy(&t->lock);
    free(t);
    return NULL;
}

int moe_submit(Team *t, Job *j) {
    if (j->k < 1 || j->k > MAX_K || j->over < 0 || j->over > MAX_OVER) return E_SHAPE;
    pthread_mutex_lock(&t->lock);
    int code = t->error;
    if (!code) {
        j->submitted = now();
        j->next = NULL;
        j->unique = j->uses = j->error = j->sent = 0;
        if (t->tail) t->tail->next = j;
        else {
            t->head = j;
            // An earlier alarm remains a safe lower bound for later jobs.
            if (!t->armed) pthread_cond_signal(&t->alarm);
            t->armed = 1;
        }
        t->tail = j;
        pthread_cond_broadcast(&t->changed);
    }
    pthread_mutex_unlock(&t->lock);
    return code;
}

int moe_wait(Team *t, Job *j, int line) {
    pthread_mutex_lock(&t->lock);
    while (!t->error && !atomic_load(j->flags + line))
        pthread_cond_wait(&t->changed, &t->lock);
    int code = t->error;
    pthread_mutex_unlock(&t->lock);
    return code;
}

/// Waits until all jobs are done, so that no stream waits for the worker. It may still issue copies of the hot set.
int moe_idle(Team *t) {
    pthread_mutex_lock(&t->lock);
    while (!t->error && t->head) pthread_cond_wait(&t->changed, &t->lock);
    int code = t->error;
    pthread_mutex_unlock(&t->lock);
    return code;
}

/// The host has read what it wants of the pass: a late burst may go. Nothing if none is owed.
void moe_burst(Team *t) {
    pthread_mutex_lock(&t->lock);
    t->due = t->owed;
    pthread_cond_broadcast(&t->changed);
    pthread_mutex_unlock(&t->lock);
}

/// Waits until the worker has nothing left to do and leaves the tables of the hot set alone. A burst that is
/// still owed is dropped: the tables may change before the next read.
int moe_rest(Team *t) {
    pthread_mutex_lock(&t->lock);
    while (!t->error && (t->head || t->after || t->due)) pthread_cond_wait(&t->changed, &t->lock);
    t->owed = t->due = 0;
    int code = t->error;
    pthread_mutex_unlock(&t->lock);
    return code;
}

int moe_close(Team *t) {
    pthread_mutex_lock(&t->lock);
    t->stop = 1;
    pthread_cond_signal(&t->alarm);
    pthread_cond_broadcast(&t->changed);
    pthread_mutex_unlock(&t->lock);
    pthread_join(t->timer, NULL);
    struct timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_sec++;
    if (pthread_timedjoin_np(t->thread, NULL, &until)) return TIMEOUT;
    pthread_cond_destroy(&t->changed);
    pthread_cond_destroy(&t->alarm);
    pthread_mutex_destroy(&t->lock);
    free(t);
    return 0;
}

typedef struct {
    int kind;             // 0 = cuLaunchKernel, 1 = write32, 2 = wait32, 3 = moe_submit
    unsigned gx, gy, gz, bx, by, bz;
    void *fn;             // CUfunction (kind=0) or Job* (kind=3)
    void **params;        // kernelParams (kind=0)
    uint64_t addr;        // device word addr (kind=1,2)
    uint32_t val;         // value (kind=1,2)
    unsigned flags;       // flags (kind=1,2)
} MoeOp;

int moe_exec_cuda(
    Team *team, void *stream,
    int (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **),
    int (*write32)(void *, uint64_t, uint32_t, unsigned),
    int (*wait32)(void *, uint64_t, uint32_t, unsigned),
    const MoeOp *ops, int count
) {
    for (int i = 0; i < count; i++) {
        const MoeOp *op = &ops[i];
        int rc = 0;
        if (op->kind == 0)
            rc = launch(op->fn, op->gx, op->gy, op->gz, op->bx, op->by, op->bz, 0u, stream, op->params, NULL);
        else if (op->kind == 1)
            rc = write32(stream, op->addr, op->val, op->flags);
        else if (op->kind == 2)
            rc = wait32(stream, op->addr, op->val, op->flags);
        else if (op->kind == 3)
            rc = moe_submit(team, (Job *)op->fn);
        if (rc) return op->kind == 3 ? rc : E_DRIVER;
    }
    return 0;
}
