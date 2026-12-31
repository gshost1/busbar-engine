/*
 * pack3.c - Lossy MXFP4 / FILE4 -> BITS3 (3.25 bits/weight) expert matrix packer.
 *
 * Byte-identical port of ds.moe.pack4 + experts.fast_pack3 from:
 *   blood/engine/layer/moe.blood
 *   blood/engine/experts_fast.blood
 *
 * NOTE: BITS3 (3.25 bits/weight) is LOSSY by design; only ENGRAM8 is lossless.
 *
 * Compile with:
 *   cc -O3 -ffp-contract=off -fopenmp -shared -fPIC pack3.c -o pack3.so
 * (Falls back cleanly to single-threaded build without -fopenmp.)
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

static const float SIZES[8] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f
};
static const int32_t LEVELS3[4] = {1, 4, 7, 12};
static const int32_t SCALE_BASE = 96;

static uint8_t g_code[256];
static float g_miss[256];

static inline float f32_from_bits(uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* Fills the tables. The loader calls it once, before any other function and any thread. */
void pack3_init(void) {
    const float pos_inf = f32_from_bits(0x7f800000u);
    for (int j = 0; j < 32; j++) {
        uint32_t exp_bits = ((uint32_t)(j / 8) + 125u) << 23;
        float s = ((float)(8 + (j % 8)) / 8.0f) * f32_from_bits(exp_bits);
        for (int i = 0; i < 8; i++) {
            float least = pos_inf;
            uint8_t best_c = 0;
            float best_miss = 0.0f;
            for (int c = 0; c < 4; c++) {
                float d = SIZES[i] - (float)LEVELS3[c] * s;
                float dd = d * d;
                if (dd < least) {
                    least = dd;
                    best_c = (uint8_t)c;
                    best_miss = dd;
                }
            }
            g_code[8 * j + i] = best_c;
            g_miss[8 * j + i] = best_miss;
        }
    }
}

int pack3_has_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

static inline void pack3_block_row(
    const uint8_t c[32],
    uint8_t raw_scale,
    uint8_t *z,
    uint64_t blocks,
    uint64_t k,
    uint64_t r
) {
    float count[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = 0; j < 16; j++) {
        count[c[j] & 7u] += 1.0f;
        count[c[16 + j] & 7u] += 1.0f;
    }

    uint32_t best = 0;
    float least = f32_from_bits(0x7f800000u);
    for (uint32_t j = 0; j < 32u; j++) {
        const float *m = g_miss + 8u * j;
        float sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            sum += count[i] * m[i];
        }
        if (sum < least) {
            least = sum;
            best = j;
        }
    }

    /* Scale of file is 2^(e-127) and its units are halves. */
    int32_t e = (int32_t)raw_scale - 1 + (int32_t)(best >> 3) - 2 - SCALE_BASE;
    uint8_t out_scale;
    if (e < 0) {
        out_scale = 0u;
    } else {
        int32_t sv = e * 8 + (int32_t)(best & 7u);
        out_scale = (uint8_t)(sv > 255 ? 255 : sv);
    }
    z[blocks * 192u + 16u * k + r] = out_scale;

    const uint8_t *code_row = g_code + 8u * best;
    uint8_t *dst_base = z + k * 192u + 4u * r;
    for (int lane = 0; lane < 4; lane++) {
        uint8_t lo0 = 0u;
        uint8_t lo1 = 0u;
        uint8_t hi = 0u;
        for (int v4 = 0; v4 < 4; v4++) {
            uint8_t v = c[v4 * 4 + lane];
            uint8_t q = (uint8_t)(code_row[v & 7u] | (v >= 8u ? 4u : 0u));
            lo0 |= (uint8_t)((q & 3u) << (2 * v4));
            hi |= (uint8_t)((q >> 2) << v4);
        }
        for (int v4 = 4; v4 < 8; v4++) {
            uint8_t v = c[v4 * 4 + lane];
            uint8_t q = (uint8_t)(code_row[v & 7u] | (v >= 8u ? 4u : 0u));
            lo1 |= (uint8_t)((q & 3u) << (2 * (v4 - 4)));
            hi |= (uint8_t)((q >> 2) << v4);
        }
        dst_base[lane] = lo0;
        dst_base[lane + 64] = lo1;
        dst_base[lane + 128] = hi;
    }
}

/*
 * Pack raw GGUF MXFP4 matrix [rows, cols] (size = rows * (cols/32) * 17)
 * directly into BITS3 layout (size = (rows/16) * (cols/32) * 208).
 * Byte-identical to experts.fast_pack3(ds.moe.pack4(src), rows, cols).
 * Returns 0 on success, -1 on invalid dimensions.
 */
int pack3_from_mxfp4(
    const uint8_t *src,
    uint64_t rows,
    uint64_t cols,
    uint8_t *out,
    int threads
) {
    if (!src || !out || (rows & 15u) != 0u || (cols & 31u) != 0u) {
        return -1;
    }
    const uint64_t strips = rows / 16u;
    const uint64_t blocks = cols / 32u;
    const uint64_t to_strip = 208u * blocks;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(threads) if (strips >= 2 && threads > 1)
#else
    (void)threads;
#endif
    for (int64_t s = 0; s < (int64_t)strips; s++) {
        uint8_t *z = out + (uint64_t)s * to_strip;
        for (uint64_t k = 0; k < blocks; k++) {
            for (uint64_t r = 0; r < 16u; r++) {
                uint64_t row = (uint64_t)s * 16u + r;
                const uint8_t *blk = src + (row * blocks + k) * 17u;
                uint8_t c[32];
                for (int j = 0; j < 16; j++) {
                    uint8_t v = blk[1 + j];
                    c[j] = v & 15u;
                    c[16 + j] = v >> 4;
                }
                pack3_block_row(c, blk[0], z, blocks, k, r);
            }
        }
    }
    return 0;
}

/*
 * Pack FILE4 (output of ds.moe.pack4) matrix [rows, cols] into BITS3.
 * Direct translation of experts.fast_pack3 for verification against Blood.
 */
int pack3_from_file4(
    const uint8_t *w,
    uint64_t rows,
    uint64_t cols,
    uint8_t *out,
    int threads
) {
    if (!w || !out || (rows & 15u) != 0u || (cols & 31u) != 0u) {
        return -1;
    }
    const uint64_t strips = rows / 16u;
    const uint64_t blocks = cols / 32u;
    const uint64_t from_strip = 272u * blocks;
    const uint64_t to_strip = 208u * blocks;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(threads) if (strips >= 2 && threads > 1)
#else
    (void)threads;
#endif
    for (int64_t s = 0; s < (int64_t)strips; s++) {
        const uint8_t *a = w + (uint64_t)s * from_strip;
        uint8_t *z = out + (uint64_t)s * to_strip;
        for (uint64_t k = 0; k < blocks; k++) {
            for (uint64_t r = 0; r < 16u; r++) {
                uint8_t c[32];
                for (int j = 0; j < 16; j++) {
                    uint8_t v = a[k * 256u + (uint64_t)(j / 4) * 64u + 4u * r + (uint64_t)(j % 4)];
                    c[j] = v & 15u;
                    c[16 + j] = v >> 4;
                }
                uint8_t raw_scale = a[blocks * 256u + 16u * k + r];
                pack3_block_row(c, raw_scale, z, blocks, k, r);
            }
        }
    }
    return 0;
}
