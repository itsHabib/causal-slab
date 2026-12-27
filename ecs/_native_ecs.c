/*
 * ecs/_native_ecs.c — High-Throughput Native C Acceleration Kernel for ECS
 *
 * Compile (macOS):
 *   clang -O3 -mcpu=native -shared -fPIC ecs/_native_ecs.c -o ecs/libecs_native.dylib
 * Compile (Linux):
 *   clang -O3 -mcpu=native -shared -fPIC ecs/_native_ecs.c -o ecs/libecs_native.so
 *
 * Hot compute loops accelerated:
 *   1. ecs_stale_cone_bitset:
 *      64-bit bitset transitive stale-cone propagation + exact topological order +
 *      parallel speculative verification wave frontiers using hardware popcount/ctz.
 *   2. ecs_plan_kv_blocks_u32 / ecs_plan_kv_blocks_utf8:
 *      SIMD-widened chained SHA-256 KV block-table planner (100% bit-exact with
 *      Python/Node KVBlockTablePlanner), longest-common-prefix KV reuse scorer,
 *      64-bit rolling block-boundary fingerprint, and paged fragmentation ratio.
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#undef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define ECS_HAS_NEON 1
#else
#define ECS_HAS_NEON 0
#endif

#define ECS_MAX_NODES 4096u
#define ECS_MAX_WORDS (ECS_MAX_NODES / 64u)
#define ECS_MAX_BLOCK_SIZE 65536u

static inline uint32_t ecs_popcount64(uint64_t x) {
    return (uint32_t)__builtin_popcountll(x);
}

static inline uint32_t ecs_ctz64(uint64_t x) {
    return (uint32_t)__builtin_ctzll(x);
}

/* -------------------------------------------------------------------------
 * Portable RFC 6234 SHA-256 (used on Linux/non-Apple and parity self-tests)
 * ------------------------------------------------------------------------- */

typedef struct {
    uint32_t state[8];
    uint64_t bitcount;
    uint8_t  buffer[64];
} ecs_sha256_ctx_t;

static const uint32_t ECS_SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t ecs_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void ecs_sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24)
             | ((uint32_t)block[i * 4 + 1] << 16)
             | ((uint32_t)block[i * 4 + 2] << 8)
             | ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = ecs_rotr32(w[i - 15], 7) ^ ecs_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ecs_rotr32(w[i - 2], 17) ^ ecs_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = ecs_rotr32(e, 6) ^ ecs_rotr32(e, 11) ^ ecs_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + ECS_SHA256_K[i] + w[i];
        uint32_t S0 = ecs_rotr32(a, 2) ^ ecs_rotr32(a, 13) ^ ecs_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void ecs_sha256_portable(const uint8_t *data, size_t len, uint8_t out_digest[32]) {
    ecs_sha256_ctx_t ctx;
    ctx.state[0] = 0x6a09e667u; ctx.state[1] = 0xbb67ae85u;
    ctx.state[2] = 0x3c6ef372u; ctx.state[3] = 0xa54ff53au;
    ctx.state[4] = 0x510e527fu; ctx.state[5] = 0x9b05688cu;
    ctx.state[6] = 0x1f83d9abu; ctx.state[7] = 0x5be0cd19u;
    ctx.bitcount = (uint64_t)len * 8ULL;

    size_t offset = 0;
    while (len - offset >= 64u) {
        ecs_sha256_transform(ctx.state, data + offset);
        offset += 64u;
    }
    size_t rem = len - offset;
    if (rem > 0u) {
        memcpy(ctx.buffer, data + offset, rem);
    }
    ctx.buffer[rem++] = 0x80u;
    if (rem > 56u) {
        memset(ctx.buffer + rem, 0, 64u - rem);
        ecs_sha256_transform(ctx.state, ctx.buffer);
        rem = 0u;
    }
    memset(ctx.buffer + rem, 0, 56u - rem);
    for (int i = 0; i < 8; ++i) {
        ctx.buffer[56 + i] = (uint8_t)(ctx.bitcount >> (56 - i * 8));
    }
    ecs_sha256_transform(ctx.state, ctx.buffer);
    for (int i = 0; i < 8; ++i) {
        out_digest[i * 4]     = (uint8_t)(ctx.state[i] >> 24);
        out_digest[i * 4 + 1] = (uint8_t)(ctx.state[i] >> 16);
        out_digest[i * 4 + 2] = (uint8_t)(ctx.state[i] >> 8);
        out_digest[i * 4 + 3] = (uint8_t)(ctx.state[i]);
    }
}

static inline void ecs_sha256_fast(const uint8_t *data, size_t len, uint8_t out_digest[32]) {
#if defined(__APPLE__)
    if (len <= (size_t)UINT32_MAX) {
        CC_SHA256(data, (CC_LONG)len, out_digest);
        return;
    }
#endif
    ecs_sha256_portable(data, len, out_digest);
}

static inline void ecs_bytes32_to_hex64(const uint8_t digest[32], char out_hex[64]) {
    static const char HEX[17] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        uint8_t b = digest[i];
        out_hex[i * 2]     = HEX[b >> 4];
        out_hex[i * 2 + 1] = HEX[b & 0x0Fu];
    }
}

/* -------------------------------------------------------------------------
 * 1. 64-bit Bitset Transitive Stale-Cone Propagation & Wave Frontiers
 * ------------------------------------------------------------------------- */

int ecs_stale_cone_bitset(
    uint32_t n_nodes,
    const uint64_t *out_adj,
    const uint64_t *in_adj,
    const uint64_t *claim_mask,
    const uint64_t *mutated_mask,
    const uint64_t *initial_stale_mask,
    uint64_t *out_stale_mask,
    uint16_t *out_topo_cone,
    uint16_t *out_cone_len,
    uint16_t *out_wave_nodes,
    uint16_t *out_wave_offsets,
    uint16_t *out_num_waves
) {
    if (n_nodes > ECS_MAX_NODES || !out_cone_len || !out_num_waves || !out_wave_offsets) {
        return -1;
    }
    if (n_nodes == 0u) {
        *out_cone_len = 0u;
        *out_num_waves = 0u;
        out_wave_offsets[0] = 0u;
        return 0;
    }
    if (!out_adj || !in_adj || !claim_mask || !mutated_mask || !initial_stale_mask ||
        !out_stale_mask || !out_topo_cone || !out_wave_nodes) {
        return -1;
    }

    const uint32_t n_words = (n_nodes + 63u) >> 6;
    const uint32_t tail_bits = n_nodes & 63u;
    const uint64_t last_word_mask = (tail_bits == 0u) ? ~0ULL : ((1ULL << tail_bits) - 1ULL);

    uint64_t stale[ECS_MAX_WORDS];
    uint64_t frontier[ECS_MAX_WORDS];
    uint64_t valid_claims[ECS_MAX_WORDS];

    for (uint32_t w = 0; w < n_words; ++w) {
        uint64_t wm = (w + 1u == n_words) ? last_word_mask : ~0ULL;
        valid_claims[w] = claim_mask[w] & wm;
        uint64_t init_s = (initial_stale_mask[w] | mutated_mask[w]) & valid_claims[w];
        stale[w] = init_s;
        frontier[w] = (mutated_mask[w] & wm) | init_s;
    }

    /* Hardware-ctz bitset BFS propagation across packed 64-bit adjacency rows */
    for (;;) {
        int any_frontier = 0;
        for (uint32_t w = 0; w < n_words; ++w) {
            uint64_t fword = frontier[w];
            if (fword == 0ULL) {
                continue;
            }
            frontier[w] = 0ULL;
            any_frontier = 1;
            while (fword != 0ULL) {
                uint32_t bit = ecs_ctz64(fword);
                fword &= (fword - 1ULL);
                uint32_t u = (w << 6) + bit;
                const uint64_t *row = out_adj + ((size_t)u * n_words);
                for (uint32_t dw = 0; dw < n_words; ++dw) {
                    uint64_t newly = row[dw] & valid_claims[dw] & ~stale[dw];
                    if (newly != 0ULL) {
                        stale[dw] |= newly;
                        frontier[dw] |= newly;
                    }
                }
            }
        }
        if (!any_frontier) {
            break;
        }
    }

    uint32_t total_stale = 0u;
    for (uint32_t w = 0; w < n_words; ++w) {
        out_stale_mask[w] = stale[w];
        total_stale += ecs_popcount64(stale[w]);
    }
    if (total_stale == 0u) {
        *out_cone_len = 0u;
        *out_num_waves = 0u;
        out_wave_offsets[0] = 0u;
        return 0;
    }

    /* Compute exact stale-induced in-degrees ONLY for active stale nodes */
    uint16_t deg_cone[ECS_MAX_NODES];
    uint16_t deg_wave[ECS_MAX_NODES];
    for (uint32_t w = 0; w < n_words; ++w) {
        uint64_t sword = stale[w];
        while (sword != 0ULL) {
            uint32_t bit = ecs_ctz64(sword);
            sword &= (sword - 1ULL);
            uint32_t v = (w << 6) + bit;
            const uint64_t *in_row = in_adj + ((size_t)v * n_words);
            uint32_t d = 0u;
            for (uint32_t iw = 0; iw < n_words; ++iw) {
                d += ecs_popcount64(in_row[iw] & stale[iw]);
            }
            deg_cone[v] = (uint16_t)d;
            deg_wave[v] = (uint16_t)d;
        }
    }

    /* Pass 1: Exact topological stale_cone order (immediate placement parity) */
    uint64_t rem_cone[ECS_MAX_WORDS];
    memcpy(rem_cone, stale, n_words * sizeof(uint64_t));
    uint32_t cone_pos = 0u;
    while (cone_pos < total_stale) {
        int progressed = 0;
        for (uint32_t w = 0; w < n_words; ++w) {
            uint64_t word = rem_cone[w];
            while (word != 0ULL) {
                uint32_t bit = ecs_ctz64(word);
                uint64_t mask = 1ULL << bit;
                word &= ~mask;
                uint32_t u = (w << 6) + bit;
                if (deg_cone[u] == 0u) {
                    rem_cone[w] &= ~mask;
                    out_topo_cone[cone_pos++] = (uint16_t)u;
                    progressed = 1;
                    const uint64_t *u_out = out_adj + ((size_t)u * n_words);
                    for (uint32_t dw = 0; dw < n_words; ++dw) {
                        uint64_t dep_word = u_out[dw] & rem_cone[dw];
                        while (dep_word != 0ULL) {
                            uint32_t dbit = ecs_ctz64(dep_word);
                            dep_word &= (dep_word - 1ULL);
                            deg_cone[(dw << 6) + dbit]--;
                        }
                    }
                }
            }
        }
        if (!progressed) {
            return -2; /* Cycle among stale claims */
        }
    }
    *out_cone_len = (uint16_t)cone_pos;

    /* Pass 2: Exact parallel speculative verification waves (Kahn frontiers) */
    uint64_t cur_wave[ECS_MAX_WORDS];
    memset(cur_wave, 0, n_words * sizeof(uint64_t));
    for (uint32_t w = 0; w < n_words; ++w) {
        uint64_t sword = stale[w];
        while (sword != 0ULL) {
            uint32_t bit = ecs_ctz64(sword);
            sword &= (sword - 1ULL);
            uint32_t u = (w << 6) + bit;
            if (deg_wave[u] == 0u) {
                cur_wave[w] |= (1ULL << bit);
            }
        }
    }

    uint32_t wave_pos = 0u;
    uint32_t num_waves = 0u;
    out_wave_offsets[0] = 0u;
    while (wave_pos < total_stale) {
        uint64_t next_wave[ECS_MAX_WORDS];
        memset(next_wave, 0, n_words * sizeof(uint64_t));
        uint32_t wave_count = 0u;
        for (uint32_t w = 0; w < n_words; ++w) {
            uint64_t word = cur_wave[w];
            while (word != 0ULL) {
                uint32_t bit = ecs_ctz64(word);
                word &= (word - 1ULL);
                uint32_t u = (w << 6) + bit;
                out_wave_nodes[wave_pos++] = (uint16_t)u;
                wave_count++;
                const uint64_t *u_out = out_adj + ((size_t)u * n_words);
                for (uint32_t dw = 0; dw < n_words; ++dw) {
                    uint64_t dep_word = u_out[dw] & stale[dw];
                    while (dep_word != 0ULL) {
                        uint32_t dbit = ecs_ctz64(dep_word);
                        dep_word &= (dep_word - 1ULL);
                        uint32_t v = (dw << 6) + dbit;
                        if (--deg_wave[v] == 0u) {
                            next_wave[dw] |= (1ULL << dbit);
                        }
                    }
                }
            }
        }
        if (wave_count == 0u) {
            return -2;
        }
        num_waves++;
        out_wave_offsets[num_waves] = (uint16_t)wave_pos;
        memcpy(cur_wave, next_wave, n_words * sizeof(uint64_t));
    }
    *out_num_waves = (uint16_t)num_waves;
    return 0;
}

int64_t ecs_bench_stale_cone_batch_ns(
    uint32_t iterations,
    uint32_t n_nodes,
    const uint64_t *out_adj,
    const uint64_t *in_adj,
    const uint64_t *claim_mask,
    const uint64_t *mutated_masks_flat,
    const uint64_t *initial_stale_flat,
    uint32_t *out_total_stale_acc
) {
    if (iterations == 0u || n_nodes > ECS_MAX_NODES || !out_total_stale_acc) {
        return -1;
    }
    const uint32_t n_words = (n_nodes + 63u) >> 6;
    uint64_t out_stale[ECS_MAX_WORDS];
    uint16_t topo[ECS_MAX_NODES];
    uint16_t waves[ECS_MAX_NODES];
    uint16_t offsets[ECS_MAX_NODES + 1u];
    uint16_t cone_len = 0u;
    uint16_t num_waves = 0u;
    uint32_t acc = 0u;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint32_t i = 0u; i < iterations; ++i) {
        const uint64_t *mut = mutated_masks_flat + ((size_t)i * n_words);
        const uint64_t *ini = initial_stale_flat + ((size_t)i * n_words);
        int rc = ecs_stale_cone_bitset(
            n_nodes, out_adj, in_adj, claim_mask, mut, ini,
            out_stale, topo, &cone_len, waves, offsets, &num_waves
        );
        if (rc != 0) {
            return -2;
        }
        acc += (uint32_t)cone_len + (uint32_t)num_waves;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    *out_total_stale_acc = acc;
    int64_t sec_ns = (int64_t)(t1.tv_sec - t0.tv_sec) * 1000000000LL;
    int64_t rem_ns = (int64_t)t1.tv_nsec - (int64_t)t0.tv_nsec;
    return sec_ns + rem_ns;
}

/* -------------------------------------------------------------------------
 * 2. SIMD/Fast Chained KV Block-Boundary Hasher & Prefix Reuse Scorer
 * ------------------------------------------------------------------------- */

typedef struct {
    uint32_t block_size;
    uint32_t total_tokens;
    uint32_t full_blocks;
    uint32_t total_blocks;
    uint32_t partial_tail_tokens;
    uint32_t pinned_vram_blocks;
    uint32_t reused_vram_blocks;
    uint32_t newly_allocated_blocks;
    uint64_t rolling_fingerprint;
    double   reuse_pct;
    double   fragmentation_ratio;
} ecs_kv_plan_metrics_t;

static int ecs_compute_root_hex(const uint8_t *salt, size_t salt_len, char out_root_hex[64]) {
    static const char PREFIX[] = "ecs-kv-root";
    const size_t prefix_len = 11u;
    if (salt_len > 0u && !salt) {
        return -1;
    }
    if (salt_len > SIZE_MAX - prefix_len) {
        return -1;
    }
    uint8_t stack_buf[256];
    uint8_t *buf = stack_buf;
    size_t total = prefix_len + salt_len;
    if (total > sizeof(stack_buf)) {
        buf = (uint8_t *)malloc(total);
        if (!buf) {
            return -1;
        }
    }
    memcpy(buf, PREFIX, prefix_len);
    if (salt_len > 0u) {
        memcpy(buf + prefix_len, salt, salt_len);
    }
    uint8_t digest[32];
    ecs_sha256_fast(buf, total, digest);
    ecs_bytes32_to_hex64(digest, out_root_hex);
    if (buf != stack_buf) {
        free(buf);
    }
    return 0;
}

static inline void ecs_pack_u32_le(const uint32_t *src, size_t count, uint8_t *dst) {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    memcpy(dst, src, count * sizeof(uint32_t));
#else
    for (size_t i = 0; i < count; ++i) {
        uint32_t v = src[i];
        dst[i * 4]     = (uint8_t)(v & 0xFFu);
        dst[i * 4 + 1] = (uint8_t)((v >> 8) & 0xFFu);
        dst[i * 4 + 2] = (uint8_t)((v >> 16) & 0xFFu);
        dst[i * 4 + 3] = (uint8_t)((v >> 24) & 0xFFu);
    }
#endif
}

static inline void ecs_widen_utf8_to_u32_le(const uint8_t *src, size_t count, uint8_t *dst) {
    size_t i = 0u;
#if ECS_HAS_NEON && defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    uint32_t *dst32 = (uint32_t *)dst;
    for (; i + 16u <= count; i += 16u) {
        uint8x16_t b = vld1q_u8(src + i);
        uint16x8_t lo16 = vmovl_u8(vget_low_u8(b));
        uint16x8_t hi16 = vmovl_u8(vget_high_u8(b));
        vst1q_u32(dst32 + i,       vmovl_u16(vget_low_u16(lo16)));
        vst1q_u32(dst32 + i + 4u,  vmovl_u16(vget_high_u16(lo16)));
        vst1q_u32(dst32 + i + 8u,  vmovl_u16(vget_low_u16(hi16)));
        vst1q_u32(dst32 + i + 12u, vmovl_u16(vget_high_u16(hi16)));
    }
#endif
    for (; i < count; ++i) {
        dst[i * 4]     = src[i];
        dst[i * 4 + 1] = 0u;
        dst[i * 4 + 2] = 0u;
        dst[i * 4 + 3] = 0u;
    }
}

static void ecs_finalize_kv_metrics(
    uint32_t block_size,
    size_t n_tokens,
    size_t full_blocks,
    uint32_t reused,
    size_t n_prev_blocks,
    uint32_t frozen_prefix_tokens,
    uint64_t rolling_fp,
    ecs_kv_plan_metrics_t *out_metrics
) {
    uint32_t tail = (uint32_t)(n_tokens - full_blocks * (size_t)block_size);
    uint32_t total_blocks = (uint32_t)full_blocks + (tail > 0u ? 1u : 0u);
    uint32_t frozen_blocks = frozen_prefix_tokens / block_size;
    uint32_t pinned = (reused < frozen_blocks) ? reused : frozen_blocks;
    uint32_t newly_alloc = total_blocks - reused;

    double reuse_pct = 0.0;
    if (total_blocks > 0u) {
        /* Exact round(100.0 * reused / total_blocks, 2) */
        double raw = (10000.0 * (double)reused) / (double)total_blocks;
        reuse_pct = ((double)(uint64_t)(raw + 0.5)) / 100.0;
    }

    double frag_ratio = 0.0;
    uint64_t broken_prior = (n_prev_blocks > (size_t)reused) ? (uint64_t)(n_prev_blocks - (size_t)reused) : 0ULL;
    uint64_t alloc_tokens = (uint64_t)total_blocks * (uint64_t)block_size;
    uint64_t denom_tokens = ((uint64_t)total_blocks + broken_prior) * (uint64_t)block_size;
    if (denom_tokens > 0ULL && alloc_tokens >= (uint64_t)n_tokens) {
        uint64_t internal_slack = alloc_tokens - (uint64_t)n_tokens;
        uint64_t wasted_tokens = internal_slack + broken_prior * (uint64_t)block_size;
        double raw_frag = (10000.0 * (double)wasted_tokens) / (double)denom_tokens;
        frag_ratio = ((double)(uint64_t)(raw_frag + 0.5)) / 10000.0;
    }

    out_metrics->block_size = block_size;
    out_metrics->total_tokens = (uint32_t)n_tokens;
    out_metrics->full_blocks = (uint32_t)full_blocks;
    out_metrics->total_blocks = total_blocks;
    out_metrics->partial_tail_tokens = tail;
    out_metrics->pinned_vram_blocks = pinned;
    out_metrics->reused_vram_blocks = reused;
    out_metrics->newly_allocated_blocks = newly_alloc;
    out_metrics->rolling_fingerprint = rolling_fp;
    out_metrics->reuse_pct = reuse_pct;
    out_metrics->fragmentation_ratio = frag_ratio;
}

int ecs_plan_kv_blocks_u32(
    const uint32_t *tokens,
    size_t n_tokens,
    uint32_t block_size,
    const uint8_t *salt,
    size_t salt_len,
    const char *prev_hashes_hex,
    size_t n_prev_blocks,
    uint32_t frozen_prefix_tokens,
    char *out_hashes_hex,
    size_t out_hashes_cap,
    ecs_kv_plan_metrics_t *out_metrics
) {
    if (block_size == 0u || block_size > ECS_MAX_BLOCK_SIZE || !out_metrics) {
        return -1;
    }
    if (n_tokens > (size_t)UINT32_MAX || (n_tokens > 0u && !tokens)) {
        return -1;
    }
    if (n_prev_blocks > (size_t)UINT32_MAX || (n_prev_blocks > 0u && !prev_hashes_hex)) {
        return -1;
    }
    const size_t full_blocks = n_tokens / (size_t)block_size;
    if (full_blocks > 0u && (!out_hashes_hex || full_blocks > out_hashes_cap / 64u)) {
        return -1;
    }

    const size_t msg_len = 64u + (size_t)block_size * 4u;
    _Alignas(16) uint8_t stack_msg[64u + 512u * 4u];
    uint8_t *msg = (msg_len <= sizeof(stack_msg)) ? stack_msg : (uint8_t *)malloc(msg_len);
    if (!msg) {
        return -1;
    }

    if (ecs_compute_root_hex(salt, salt_len, (char *)msg) != 0) {
        if (msg != stack_msg) {
            free(msg);
        }
        return -1;
    }

    uint32_t reused = 0u;
    int lcp_open = (prev_hashes_hex != NULL && n_prev_blocks > 0u);
    uint64_t rolling_fp = 0xcbf29ce484222325ULL;
    uint8_t digest[32];

    for (size_t i = 0u; i < full_blocks; ++i) {
        ecs_pack_u32_le(tokens + i * (size_t)block_size, (size_t)block_size, msg + 64u);
        ecs_sha256_fast(msg, msg_len, digest);
        ecs_bytes32_to_hex64(digest, (char *)msg);
        char *dst_hex = out_hashes_hex + i * 64u;
        memcpy(dst_hex, msg, 64u);

        uint64_t d64 = 0ULL;
        memcpy(&d64, digest, sizeof(uint64_t));
        rolling_fp = (rolling_fp ^ d64) * 0x100000001b3ULL;

        if (lcp_open) {
            if (i < n_prev_blocks && memcmp(dst_hex, prev_hashes_hex + i * 64u, 64u) == 0) {
                reused++;
            } else {
                lcp_open = 0;
            }
        }
    }

    if (msg != stack_msg) {
        free(msg);
    }

    ecs_finalize_kv_metrics(
        block_size, n_tokens, full_blocks, reused, n_prev_blocks,
        frozen_prefix_tokens, rolling_fp, out_metrics
    );
    return 0;
}

int ecs_plan_kv_blocks_utf8(
    const uint8_t *utf8,
    size_t n_bytes,
    uint32_t block_size,
    const uint8_t *salt,
    size_t salt_len,
    const char *prev_hashes_hex,
    size_t n_prev_blocks,
    uint32_t frozen_prefix_tokens,
    char *out_hashes_hex,
    size_t out_hashes_cap,
    ecs_kv_plan_metrics_t *out_metrics
) {
    if (block_size == 0u || block_size > ECS_MAX_BLOCK_SIZE || !out_metrics) {
        return -1;
    }
    if (n_bytes > (size_t)UINT32_MAX || (n_bytes > 0u && !utf8)) {
        return -1;
    }
    if (n_prev_blocks > (size_t)UINT32_MAX || (n_prev_blocks > 0u && !prev_hashes_hex)) {
        return -1;
    }
    const size_t full_blocks = n_bytes / (size_t)block_size;
    if (full_blocks > 0u && (!out_hashes_hex || full_blocks > out_hashes_cap / 64u)) {
        return -1;
    }

    const size_t msg_len = 64u + (size_t)block_size * 4u;
    _Alignas(16) uint8_t stack_msg[64u + 512u * 4u];
    uint8_t *msg = (msg_len <= sizeof(stack_msg)) ? stack_msg : (uint8_t *)malloc(msg_len);
    if (!msg) {
        return -1;
    }

    if (ecs_compute_root_hex(salt, salt_len, (char *)msg) != 0) {
        if (msg != stack_msg) {
            free(msg);
        }
        return -1;
    }

    uint32_t reused = 0u;
    int lcp_open = (prev_hashes_hex != NULL && n_prev_blocks > 0u);
    uint64_t rolling_fp = 0xcbf29ce484222325ULL;
    uint8_t digest[32];

    for (size_t i = 0u; i < full_blocks; ++i) {
        ecs_widen_utf8_to_u32_le(utf8 + i * (size_t)block_size, (size_t)block_size, msg + 64u);
        ecs_sha256_fast(msg, msg_len, digest);
        ecs_bytes32_to_hex64(digest, (char *)msg);
        char *dst_hex = out_hashes_hex + i * 64u;
        memcpy(dst_hex, msg, 64u);

        uint64_t d64 = 0ULL;
        memcpy(&d64, digest, sizeof(uint64_t));
        rolling_fp = (rolling_fp ^ d64) * 0x100000001b3ULL;

        if (lcp_open) {
            if (i < n_prev_blocks && memcmp(dst_hex, prev_hashes_hex + i * 64u, 64u) == 0) {
                reused++;
            } else {
                lcp_open = 0;
            }
        }
    }

    if (msg != stack_msg) {
        free(msg);
    }

    ecs_finalize_kv_metrics(
        block_size, n_bytes, full_blocks, reused, n_prev_blocks,
        frozen_prefix_tokens, rolling_fp, out_metrics
    );
    return 0;
}
