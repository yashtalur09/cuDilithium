/*
 * CPU reference implementation of CRYSTALS-Dilithium (Round 3 / ML-DSA modes 2,3,5)
 * Adapted from pq-crystals/dilithium (Apache 2.0 License) and cuDilithium params.
 * Uses src/fips202/fips202.c (CPU SHAKE128/SHAKE256) so CPU vs GPU comparisons
 * are cryptographically identical and cross-verified by GPU crypto_sign_verify.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "params.h"

extern "C" {
#include "fips202/fips202.h"
}

#define CPU_QINV 58728449

static const int32_t cpu_zetas[DILITHIUM_N] = {
        0, 25847, -2608894, -518909, 237124, -777960, -876248, 466468,
        1826347, 2353451, -359251, -2091905, 3119733, -2884855, 3111497, 2680103,
        2725464, 1024112, -1079900, 3585928, -549488, -1119584, 2619752, -2108549,
        -2118186, -3859737, -1399561, -3277672, 1757237, -19422, 4010497, 280005,
        2706023, 95776, 3077325, 3530437, -1661693, -3592148, -2537516, 3915439,
        -3861115, -3043716, 3574422, -2867647, 3539968, -300467, 2348700, -539299,
        -1699267, -1643818, 3505694, -3821735, 3507263, -2140649, -1600420, 3699596,
        811944, 531354, 954230, 3881043, 3900724, -2556880, 2071892, -2797779,
        -3930395, -1528703, -3677745, -3041255, -1452451, 3475950, 2176455, -1585221,
        -1257611, 1939314, -4083598, -1000202, -3190144, -3157330, -3632928, 126922,
        3412210, -983419, 2147896, 2715295, -2967645, -3693493, -411027, -2477047,
        -671102, -1228525, -22981, -1308169, -381987, 1349076, 1852771, -1430430,
        -3343383, 264944, 508951, 3097992, 44288, -1100098, 904516, 3958618,
        -3724342, -8578, 1653064, -3249728, 2389356, -210977, 759969, -1316856,
        189548, -3553272, 3159746, -1851402, -2409325, -177440, 1315589, 1341330,
        1285669, -1584928, -812732, -1439742, -3019102, -3881060, -3628969, 3839961,
        2091667, 3407706, 2316500, 3817976, -3342478, 2244091, -2446433, -3562462,
        266997, 2434439, -1235728, 3513181, -3520352, -3759364, -1197226, -3193378,
        900702, 1859098, 909542, 819034, 495491, -1613174, -43260, -522500,
        -655327, -3122442, 2031748, 3207046, -3556995, -525098, -768622, -3595838,
        342297, 286988, -2437823, 4108315, 3437287, -3342277, 1735879, 203044,
        2842341, 2691481, -2590150, 1265009, 4055324, 1247620, 2486353, 1595974,
        -3767016, 1250494, 2635921, -3548272, -2994039, 1869119, 1903435, -1050970,
        -1333058, 1237275, -3318210, -1430225, -451100, 1312455, 3306115, -1962642,
        -1279661, 1917081, -2546312, -1374803, 1500165, 777191, 2235880, 3406031,
        -542412, -2831860, -1671176, -1846953, -2584293, -3724270, 594136, -3776993,
        -2013608, 2432395, 2454455, -164721, 1957272, 3369112, 185531, -1207385,
        -3183426, 162844, 1616392, 3014001, 810149, 1652634, -3694233, -1799107,
        -3038916, 3523897, 3866901, 269760, 2213111, -975884, 1717735, 472078,
        -426683, 1723600, -1803090, 1910376, -1667432, -1104333, -260646, -3833893,
        -2939036, -2235985, -420899, -2286327, 183443, -976891, 1612842, -3545687,
        -554416, 3919660, -48306, -1362209, 3937738, 1400424, -846154, 1976782};

struct cpu_poly {
    int32_t coeffs[DILITHIUM_N];
};

static inline int32_t cpu_montgomery_reduce(int64_t a) {
    int32_t t = static_cast<int32_t>(static_cast<uint64_t>(a) * static_cast<uint32_t>(CPU_QINV));
    t = static_cast<int32_t>((a - static_cast<int64_t>(t) * DILITHIUM_Q) >> 32);
    return t;
}

static inline int32_t cpu_reduce32(int32_t a) {
    int32_t t = (a + (1 << 22)) >> 23;
    return a - t * DILITHIUM_Q;
}

static inline int32_t cpu_caddq(int32_t a) {
    a += (a >> 31) & DILITHIUM_Q;
    return a;
}

static inline void cpu_ntt(int32_t a[DILITHIUM_N]) {
    unsigned int k = 0;
    for (unsigned int len = 128; len > 0; len >>= 1) {
        for (unsigned int start = 0; start < DILITHIUM_N; start += 2 * len) {
            int32_t zeta = cpu_zetas[++k];
            for (unsigned int j = start; j < start + len; ++j) {
                int32_t t = cpu_montgomery_reduce(static_cast<int64_t>(zeta) * a[j + len]);
                a[j + len] = a[j] - t;
                a[j] = a[j] + t;
            }
        }
    }
}

static inline void cpu_invntt_tomont(int32_t a[DILITHIUM_N]) {
    unsigned int k = 256;
    const int32_t f = 41978; // mont^2 / 256
    for (unsigned int len = 1; len < DILITHIUM_N; len <<= 1) {
        for (unsigned int start = 0; start < DILITHIUM_N; start += 2 * len) {
            int32_t zeta = -cpu_zetas[--k];
            for (unsigned int j = start; j < start + len; ++j) {
                int32_t t = a[j];
                a[j] = t + a[j + len];
                a[j + len] = t - a[j + len];
                a[j + len] = cpu_montgomery_reduce(static_cast<int64_t>(zeta) * a[j + len]);
            }
        }
    }
    for (unsigned int j = 0; j < DILITHIUM_N; ++j) {
        a[j] = cpu_montgomery_reduce(static_cast<int64_t>(f) * a[j]);
    }
}

static inline void cpu_poly_reduce(cpu_poly *a) {
    for (unsigned int i = 0; i < DILITHIUM_N; ++i) a->coeffs[i] = cpu_reduce32(a->coeffs[i]);
}

static inline void cpu_poly_caddq(cpu_poly *a) {
    for (unsigned int i = 0; i < DILITHIUM_N; ++i) a->coeffs[i] = cpu_caddq(a->coeffs[i]);
}

static inline void cpu_poly_pointwise_montgomery(cpu_poly *c, const cpu_poly *a, const cpu_poly *b) {
    for (unsigned int i = 0; i < DILITHIUM_N; ++i) {
        c->coeffs[i] = cpu_montgomery_reduce(static_cast<int64_t>(a->coeffs[i]) * b->coeffs[i]);
    }
}

static inline int cpu_poly_chknorm(const cpu_poly *a, int32_t B) {
    if (B > (DILITHIUM_Q - 1) / 8) return 1;
    for (unsigned int i = 0; i < DILITHIUM_N; ++i) {
        int32_t t = a->coeffs[i] >> 31;
        t = a->coeffs[i] - (t & (2 * a->coeffs[i]));
        if (t >= B) return 1;
    }
    return 0;
}

static inline int32_t cpu_decompose(int32_t *a0, int32_t a) {
    int32_t a1 = (a + 127) >> 7;
#if GAMMA2 == (DILITHIUM_Q - 1) / 32
    a1 = (a1 * 1025 + (1 << 21)) >> 22;
    a1 &= 15;
#elif GAMMA2 == (DILITHIUM_Q - 1) / 88
    a1 = (a1 * 11275 + (1 << 23)) >> 24;
    a1 ^= ((43 - a1) >> 31) & a1;
#endif
    *a0 = a - a1 * 2 * GAMMA2;
    *a0 -= (((DILITHIUM_Q - 1) / 2 - *a0) >> 31) & DILITHIUM_Q;
    return a1;
}

static inline unsigned int cpu_make_hint(int32_t a0, int32_t a1) {
    if (a0 > GAMMA2 || a0 < -GAMMA2 || (a0 == -GAMMA2 && a1 != 0)) return 1;
    return 0;
}

static inline void cpu_poly_uniform(cpu_poly *a, const uint8_t seed[SEEDBYTES], uint16_t nonce) {
    uint8_t in[SEEDBYTES + 2];
    std::memcpy(in, seed, SEEDBYTES);
    in[SEEDBYTES] = static_cast<uint8_t>(nonce & 0xFF);
    in[SEEDBYTES + 1] = static_cast<uint8_t>(nonce >> 8);
    uint8_t buf[6 * SHAKE128_RATE];
    shake128(buf, sizeof(buf), in, sizeof(in));
    unsigned int ctr = 0, pos = 0;
    while (ctr < DILITHIUM_N && pos + 3 <= sizeof(buf)) {
        uint32_t t = buf[pos] | (static_cast<uint32_t>(buf[pos + 1]) << 8) |
                     ((static_cast<uint32_t>(buf[pos + 2]) & 0x7F) << 16);
        pos += 3;
        if (t < DILITHIUM_Q) a->coeffs[ctr++] = static_cast<int32_t>(t);
    }
}

static inline void cpu_poly_uniform_gamma1(cpu_poly *a, const uint8_t seed[CRHBYTES], uint16_t nonce) {
    uint8_t in[CRHBYTES + 2];
    std::memcpy(in, seed, CRHBYTES);
    in[CRHBYTES] = static_cast<uint8_t>(nonce & 0xFF);
    in[CRHBYTES + 1] = static_cast<uint8_t>(nonce >> 8);
    uint8_t buf[POLYZ_PACKEDBYTES];
    shake256(buf, sizeof(buf), in, sizeof(in));
#if GAMMA1 == (1 << 17)
    for (unsigned int i = 0; i < DILITHIUM_N / 4; ++i) {
        uint32_t t0 = buf[9 * i + 0] | (static_cast<uint32_t>(buf[9 * i + 1]) << 8) | (static_cast<uint32_t>(buf[9 * i + 2]) << 16);
        uint32_t t1 = (buf[9 * i + 2] >> 2) | (static_cast<uint32_t>(buf[9 * i + 3]) << 6) | (static_cast<uint32_t>(buf[9 * i + 4]) << 14);
        uint32_t t2 = (buf[9 * i + 4] >> 4) | (static_cast<uint32_t>(buf[9 * i + 5]) << 4) | (static_cast<uint32_t>(buf[9 * i + 6]) << 12);
        uint32_t t3 = (buf[9 * i + 6] >> 6) | (static_cast<uint32_t>(buf[9 * i + 7]) << 2) | (static_cast<uint32_t>(buf[9 * i + 8]) << 10);
        a->coeffs[4 * i + 0] = GAMMA1 - static_cast<int32_t>(t0 & 0x3FFFF);
        a->coeffs[4 * i + 1] = GAMMA1 - static_cast<int32_t>(t1 & 0x3FFFF);
        a->coeffs[4 * i + 2] = GAMMA1 - static_cast<int32_t>(t2 & 0x3FFFF);
        a->coeffs[4 * i + 3] = GAMMA1 - static_cast<int32_t>(t3 & 0x3FFFF);
    }
#elif GAMMA1 == (1 << 19)
    for (unsigned int i = 0; i < DILITHIUM_N / 2; ++i) {
        uint32_t t0 = buf[5 * i + 0] | (static_cast<uint32_t>(buf[5 * i + 1]) << 8) | (static_cast<uint32_t>(buf[5 * i + 2]) << 16);
        uint32_t t1 = (buf[5 * i + 2] >> 4) | (static_cast<uint32_t>(buf[5 * i + 3]) << 4) | (static_cast<uint32_t>(buf[5 * i + 4]) << 12);
        a->coeffs[2 * i + 0] = GAMMA1 - static_cast<int32_t>(t0 & 0xFFFFF);
        a->coeffs[2 * i + 1] = GAMMA1 - static_cast<int32_t>(t1 & 0xFFFFF);
    }
#endif
}

static inline void cpu_polyeta_unpack(cpu_poly *r, const uint8_t *a) {
#if ETA == 2
    for (unsigned int i = 0; i < DILITHIUM_N / 8; ++i) {
        r->coeffs[8 * i + 0] = (a[3 * i + 0] >> 0) & 7;
        r->coeffs[8 * i + 1] = (a[3 * i + 0] >> 3) & 7;
        r->coeffs[8 * i + 2] = ((a[3 * i + 0] >> 6) | (a[3 * i + 1] << 2)) & 7;
        r->coeffs[8 * i + 3] = (a[3 * i + 1] >> 1) & 7;
        r->coeffs[8 * i + 4] = (a[3 * i + 1] >> 4) & 7;
        r->coeffs[8 * i + 5] = ((a[3 * i + 1] >> 7) | (a[3 * i + 2] << 1)) & 7;
        r->coeffs[8 * i + 6] = (a[3 * i + 2] >> 2) & 7;
        r->coeffs[8 * i + 7] = (a[3 * i + 2] >> 5) & 7;
        for (int k = 0; k < 8; ++k) r->coeffs[8 * i + k] = ETA - r->coeffs[8 * i + k];
    }
#elif ETA == 4
    for (unsigned int i = 0; i < DILITHIUM_N / 2; ++i) {
        r->coeffs[2 * i + 0] = ETA - (a[i] & 0x0F);
        r->coeffs[2 * i + 1] = ETA - (a[i] >> 4);
    }
#endif
}

static inline void cpu_polyt0_unpack(cpu_poly *r, const uint8_t *a) {
    for (unsigned int i = 0; i < DILITHIUM_N / 8; ++i) {
        r->coeffs[8 * i + 0] = (a[13 * i + 0] | (static_cast<uint32_t>(a[13 * i + 1]) << 8)) & 0x1FFF;
        r->coeffs[8 * i + 1] = ((a[13 * i + 1] >> 5) | (static_cast<uint32_t>(a[13 * i + 2]) << 3) | (static_cast<uint32_t>(a[13 * i + 3]) << 11)) & 0x1FFF;
        r->coeffs[8 * i + 2] = ((a[13 * i + 3] >> 2) | (static_cast<uint32_t>(a[13 * i + 4]) << 6)) & 0x1FFF;
        r->coeffs[8 * i + 3] = ((a[13 * i + 4] >> 7) | (static_cast<uint32_t>(a[13 * i + 5]) << 1) | (static_cast<uint32_t>(a[13 * i + 6]) << 9)) & 0x1FFF;
        r->coeffs[8 * i + 4] = ((a[13 * i + 6] >> 4) | (static_cast<uint32_t>(a[13 * i + 7]) << 4) | (static_cast<uint32_t>(a[13 * i + 8]) << 12)) & 0x1FFF;
        r->coeffs[8 * i + 5] = ((a[13 * i + 8] >> 1) | (static_cast<uint32_t>(a[13 * i + 9]) << 7)) & 0x1FFF;
        r->coeffs[8 * i + 6] = ((a[13 * i + 9] >> 6) | (static_cast<uint32_t>(a[13 * i + 10]) << 2) | (static_cast<uint32_t>(a[13 * i + 11]) << 10)) & 0x1FFF;
        r->coeffs[8 * i + 7] = ((a[13 * i + 11] >> 3) | (static_cast<uint32_t>(a[13 * i + 12]) << 5)) & 0x1FFF;
        for (int k = 0; k < 8; ++k) r->coeffs[8 * i + k] = (1 << (DILITHIUM_D - 1)) - r->coeffs[8 * i + k];
    }
}

static inline void cpu_polyw1_pack(uint8_t *r, const cpu_poly *a) {
#if GAMMA2 == (DILITHIUM_Q - 1) / 88
    for (unsigned int i = 0; i < DILITHIUM_N / 4; ++i) {
        r[3 * i + 0] = static_cast<uint8_t>(a->coeffs[4 * i + 0] | (a->coeffs[4 * i + 1] << 6));
        r[3 * i + 1] = static_cast<uint8_t>((a->coeffs[4 * i + 1] >> 2) | (a->coeffs[4 * i + 2] << 4));
        r[3 * i + 2] = static_cast<uint8_t>((a->coeffs[4 * i + 2] >> 4) | (a->coeffs[4 * i + 3] << 2));
    }
#elif GAMMA2 == (DILITHIUM_Q - 1) / 32
    for (unsigned int i = 0; i < DILITHIUM_N / 2; ++i) {
        r[i] = static_cast<uint8_t>(a->coeffs[2 * i + 0] | (a->coeffs[2 * i + 1] << 4));
    }
#endif
}

static inline void cpu_polyz_pack(uint8_t *r, const cpu_poly *a) {
#if GAMMA1 == (1 << 17)
    for (unsigned int i = 0; i < DILITHIUM_N / 4; ++i) {
        uint32_t t0 = static_cast<uint32_t>(GAMMA1 - a->coeffs[4 * i + 0]);
        uint32_t t1 = static_cast<uint32_t>(GAMMA1 - a->coeffs[4 * i + 1]);
        uint32_t t2 = static_cast<uint32_t>(GAMMA1 - a->coeffs[4 * i + 2]);
        uint32_t t3 = static_cast<uint32_t>(GAMMA1 - a->coeffs[4 * i + 3]);
        r[9 * i + 0] = static_cast<uint8_t>(t0);
        r[9 * i + 1] = static_cast<uint8_t>(t0 >> 8);
        r[9 * i + 2] = static_cast<uint8_t>((t0 >> 16) | (t1 << 2));
        r[9 * i + 3] = static_cast<uint8_t>(t1 >> 6);
        r[9 * i + 4] = static_cast<uint8_t>((t1 >> 14) | (t2 << 4));
        r[9 * i + 5] = static_cast<uint8_t>(t2 >> 4);
        r[9 * i + 6] = static_cast<uint8_t>((t2 >> 12) | (t3 << 6));
        r[9 * i + 7] = static_cast<uint8_t>(t3 >> 2);
        r[9 * i + 8] = static_cast<uint8_t>(t3 >> 10);
    }
#elif GAMMA1 == (1 << 19)
    for (unsigned int i = 0; i < DILITHIUM_N / 2; ++i) {
        uint32_t t0 = static_cast<uint32_t>(GAMMA1 - a->coeffs[2 * i + 0]);
        uint32_t t1 = static_cast<uint32_t>(GAMMA1 - a->coeffs[2 * i + 1]);
        r[5 * i + 0] = static_cast<uint8_t>(t0);
        r[5 * i + 1] = static_cast<uint8_t>(t0 >> 8);
        r[5 * i + 2] = static_cast<uint8_t>((t0 >> 16) | (t1 << 4));
        r[5 * i + 3] = static_cast<uint8_t>(t1 >> 4);
        r[5 * i + 4] = static_cast<uint8_t>(t1 >> 12);
    }
#endif
}

static inline void cpu_poly_challenge(cpu_poly *c, const uint8_t seed[SEEDBYTES]) {
    uint8_t buf[SHAKE256_RATE];
    shake256(buf, SHAKE256_RATE, seed, SEEDBYTES);
    uint64_t signs = 0;
    for (int i = 0; i < 8; ++i) signs |= static_cast<uint64_t>(buf[i]) << (8 * i);
    std::memset(c->coeffs, 0, sizeof(c->coeffs));
    unsigned int pos = 8;
    for (unsigned int i = DILITHIUM_N - TAU; i < DILITHIUM_N; ++i) {
        unsigned int b;
        do {
            b = buf[pos++];
        } while (b > i);
        c->coeffs[i] = c->coeffs[b];
        c->coeffs[b] = 1 - 2 * static_cast<int32_t>(signs & 1);
        signs >>= 1;
    }
}

static inline int cpu_crypto_sign_signature(uint8_t *sig, size_t *siglen,
                                            const uint8_t *m, size_t mlen,
                                            const uint8_t *sk) {
    uint8_t seedbuf[3 * SEEDBYTES + 2 * CRHBYTES];
    uint8_t *rho = seedbuf;
    uint8_t *tr = rho + SEEDBYTES;
    uint8_t *key = tr + SEEDBYTES;
    uint8_t *mu = key + SEEDBYTES;
    uint8_t *rhoprime = mu + CRHBYTES;

    std::memcpy(rho, sk, SEEDBYTES);
    std::memcpy(key, sk + SEEDBYTES, SEEDBYTES);
    std::memcpy(tr, sk + 2 * SEEDBYTES, SEEDBYTES);
    const uint8_t *sk_ptr = sk + 3 * SEEDBYTES;

    cpu_poly s1[DILITHIUM_L], s2[DILITHIUM_K], t0[DILITHIUM_K];
    for (unsigned int i = 0; i < DILITHIUM_L; ++i) {
        cpu_polyeta_unpack(&s1[i], sk_ptr + i * POLYETA_PACKEDBYTES);
        cpu_ntt(s1[i].coeffs);
    }
    sk_ptr += DILITHIUM_L * POLYETA_PACKEDBYTES;
    for (unsigned int i = 0; i < DILITHIUM_K; ++i) {
        cpu_polyeta_unpack(&s2[i], sk_ptr + i * POLYETA_PACKEDBYTES);
        cpu_ntt(s2[i].coeffs);
    }
    sk_ptr += DILITHIUM_K * POLYETA_PACKEDBYTES;
    for (unsigned int i = 0; i < DILITHIUM_K; ++i) {
        cpu_polyt0_unpack(&t0[i], sk_ptr + i * POLYT0_PACKEDBYTES);
        cpu_ntt(t0[i].coeffs);
    }

    // mu = CRH(tr || m)
    keccak_state state;
    shake256_init(&state);
    shake256_absorb(&state, tr, SEEDBYTES);
    shake256_absorb(&state, m, mlen);
    shake256_finalize(&state);
    shake256_squeeze(mu, CRHBYTES, &state);

    // rhoprime = CRH(key || mu)
    shake256(rhoprime, CRHBYTES, key, SEEDBYTES + CRHBYTES);

    cpu_poly mat[DILITHIUM_K][DILITHIUM_L];
    for (unsigned int i = 0; i < DILITHIUM_K; ++i) {
        for (unsigned int j = 0; j < DILITHIUM_L; ++j) {
            cpu_poly_uniform(&mat[i][j], rho, static_cast<uint16_t>((i << 8) + j));
        }
    }

    uint16_t nonce = 0;
    cpu_poly y[DILITHIUM_L], z[DILITHIUM_L], w1[DILITHIUM_K], w0[DILITHIUM_K], h[DILITHIUM_K], cp;
    uint8_t mu_w1[CRHBYTES + DILITHIUM_K * POLYW1_PACKEDBYTES];
    std::memcpy(mu_w1, mu, CRHBYTES);

    while (true) {
        for (unsigned int i = 0; i < DILITHIUM_L; ++i) {
            cpu_poly_uniform_gamma1(&y[i], rhoprime, static_cast<uint16_t>(DILITHIUM_L * nonce + i));
        }
        ++nonce;

        cpu_poly yhat[DILITHIUM_L];
        for (unsigned int i = 0; i < DILITHIUM_L; ++i) {
            yhat[i] = y[i];
            cpu_ntt(yhat[i].coeffs);
        }

        for (unsigned int i = 0; i < DILITHIUM_K; ++i) {
            cpu_poly acc{}, tmp;
            for (unsigned int j = 0; j < DILITHIUM_L; ++j) {
                cpu_poly_pointwise_montgomery(&tmp, &mat[i][j], &yhat[j]);
                for (unsigned int n = 0; n < DILITHIUM_N; ++n) acc.coeffs[n] += tmp.coeffs[n];
            }
            cpu_poly_reduce(&acc);
            cpu_invntt_tomont(acc.coeffs);
            cpu_poly_caddq(&acc);
            for (unsigned int n = 0; n < DILITHIUM_N; ++n) {
                w1[i].coeffs[n] = cpu_decompose(&w0[i].coeffs[n], acc.coeffs[n]);
            }
            cpu_polyw1_pack(mu_w1 + CRHBYTES + i * POLYW1_PACKEDBYTES, &w1[i]);
        }

        shake256(sig, SEEDBYTES, mu_w1, sizeof(mu_w1));
        cpu_poly_challenge(&cp, sig);
        cpu_ntt(cp.coeffs);

        int rej = 0;
        for (unsigned int i = 0; i < DILITHIUM_L; ++i) {
            cpu_poly_pointwise_montgomery(&z[i], &cp, &s1[i]);
            cpu_invntt_tomont(z[i].coeffs);
            for (unsigned int n = 0; n < DILITHIUM_N; ++n) z[i].coeffs[n] += y[i].coeffs[n];
            cpu_poly_reduce(&z[i]);
            if (cpu_poly_chknorm(&z[i], GAMMA1 - BETA)) { rej = 1; break; }
        }
        if (rej) continue;

        unsigned int hint_cnt = 0;
        for (unsigned int i = 0; i < DILITHIUM_K; ++i) {
            cpu_poly tmp;
            cpu_poly_pointwise_montgomery(&tmp, &cp, &s2[i]);
            cpu_invntt_tomont(tmp.coeffs);
            for (unsigned int n = 0; n < DILITHIUM_N; ++n) w0[i].coeffs[n] -= tmp.coeffs[n];
            cpu_poly_reduce(&w0[i]);
            if (cpu_poly_chknorm(&w0[i], GAMMA2 - BETA)) { rej = 1; break; }

            cpu_poly_pointwise_montgomery(&tmp, &cp, &t0[i]);
            cpu_invntt_tomont(tmp.coeffs);
            cpu_poly_reduce(&tmp);
            if (cpu_poly_chknorm(&tmp, GAMMA2)) { rej = 1; break; }

            for (unsigned int n = 0; n < DILITHIUM_N; ++n) {
                w0[i].coeffs[n] += tmp.coeffs[n];
                h[i].coeffs[n] = static_cast<int32_t>(cpu_make_hint(w0[i].coeffs[n], w1[i].coeffs[n]));
                hint_cnt += static_cast<unsigned int>(h[i].coeffs[n]);
            }
        }
        if (rej || hint_cnt > OMEGA) continue;

        // Pack signature: c_tilde (SEEDBYTES) || z || h
        uint8_t *sig_z = sig + SEEDBYTES;
        for (unsigned int i = 0; i < DILITHIUM_L; ++i) {
            cpu_polyz_pack(sig_z + i * POLYZ_PACKEDBYTES, &z[i]);
        }
        uint8_t *sig_h = sig_z + DILITHIUM_L * POLYZ_PACKEDBYTES;
        std::memset(sig_h, 0, POLYVECH_PACKEDBYTES);
        unsigned int k_pos = 0;
        for (unsigned int i = 0; i < DILITHIUM_K; ++i) {
            for (unsigned int n = 0; n < DILITHIUM_N; ++n) {
                if (h[i].coeffs[n]) sig_h[k_pos++] = static_cast<uint8_t>(n);
            }
            sig_h[OMEGA + i] = static_cast<uint8_t>(k_pos);
        }
        *siglen = CRYPTO_BYTES;
        return 0;
    }
}
