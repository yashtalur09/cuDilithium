/*
 * ============================================================================
 * FILE 1 of 3: cpu_baseline.hpp  (CPU COMPUTATION)
 * ============================================================================
 * Purpose:
 *   Demonstrates SEQUENTIAL CPU EXECUTION for CRYSTALS-Dilithium (ML-DSA-44).
 *   Every signature is computed one-by-one on a single CPU thread so we can
 *   measure a fair baseline against the parallel GPU implementation.
 * ============================================================================
 */

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>

#include "params.h"
#include "../studio/runner/cpu_dilithium.hpp"

extern "C" {
#include "randombytes.h"
}

struct CpuBenchResult {
    double elapsed_ms;
    double sigs_per_sec;
};

/*
 * [CPU COMPUTATION] Generate random input messages on the host CPU.
 * Uses the OS cryptographic random source (Windows CryptGenRandom / /dev/urandom).
 */
inline void cpu_prepare_messages(uint8_t *h_messages, size_t batch_size, size_t msg_len) {
    for (size_t i = 0; i < batch_size; ++i) {
        randombytes(h_messages + i * msg_len, msg_len);
    }
}

/*
 * [CPU COMPUTATION] Sequential Dilithium Signing on 1 CPU Core.
 *
 * For each message i = 0 .. batch_size - 1:
 *   1. Absorb public-key hash & message using CPU Keccak (SHAKE-256 in fips202.c)
 *   2. Expand public matrix A over ring Z_q[X]/(X^256 + 1)
 *   3. Perform CPU Number Theoretic Transform (NTT) & inverse NTT
 *   4. Run rejection sampling loop until ||z||_inf < gamma1 - beta
 *
 * Notice there is NO GPU parallelism here: message (i+1) waits until
 * message (i) completely finishes.
 */
inline CpuBenchResult cpu_sign_batch_sequential(
        uint8_t *h_signatures,
        const uint8_t *h_messages,
        const uint8_t *h_secret_keys,
        size_t batch_size,
        size_t msg_len) {
    size_t siglen = 0;

    auto t_start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < batch_size; ++i) {
        // [CPU WORK] Compute one Dilithium signature sequentially on the host
        cpu_crypto_sign_signature(
                h_signatures + i * CRYPTO_BYTES,
                &siglen,
                h_messages + i * msg_len,
                msg_len,
                h_secret_keys + i * CRYPTO_SECRETKEYBYTES);
    }

    auto t_end = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    double tp = (ms > 0.0) ? (batch_size / (ms / 1000.0)) : 0.0;
    return {ms, tp};
}
