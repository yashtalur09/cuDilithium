/*
 * ============================================================================
 * FILE 2 of 3: gpu_parallel.cuh  (GPU COMPUTATION & PARALLELISM)
 * ============================================================================
 * Purpose:
 *   Demonstrates the THREE LEVELS OF PARALLELISM used by cuDilithium on GPU:
 *     1. HOST MULTI-THREADING (OpenMP): Multiple CPU threads dispatch work
 *        concurrently without blocking each other.
 *     2. STREAM CONCURRENCY (CUDA Streams): The batch is split across N
 *        independent cudaStream_t pipelines so H2D transfers and kernels overlap.
 *     3. MASSIVE SIMT GPU PARALLELISM (CUDA Blocks, Warps & Threads):
 *        Inside each kernel, thousands of GPU threads process all 256
 *        polynomial coefficients, Keccak lanes, and rejection checks in parallel.
 * ============================================================================
 */

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <omp.h>

#include "api.cuh"
#include "params.h"
#include "util.cuh"

struct GpuBenchResult {
    double elapsed_ms;
    double ops_per_sec;
};

/*
 * [GPU MEMORY SETUP] Holds pinned host buffers and pitched GPU device memory pools.
 * - Pinned host memory (cudaMallocHost) enables fast DMA transfers over PCIe.
 * - Pitched GPU memory (cudaMallocPitch) aligns rows to 256 bytes for coalesced
 *   GPU global memory access across CUDA warps.
 */
struct GpuWorkspace {
    size_t batch_size = 0;
    size_t msg_len = 0;
    size_t exec_threshold = 2048;

    // Pinned Host Buffers (CPU <-> GPU fast PCIe DMA)
    uint8_t *h_pk = nullptr;
    uint8_t *h_sk = nullptr;
    uint8_t *h_msg = nullptr;
    uint8_t *h_sig_cpu = nullptr;
    uint8_t *h_sig_gpu = nullptr;
    int *h_verify_ret = nullptr;

    // GPU Device Memory Pools
    uint8_t *d_kp_pool = nullptr;    size_t kp_pitch = 0;
    uint8_t *d_sign_pool = nullptr;  size_t sign_pitch = 0;
    uint8_t *d_temp_pool = nullptr;  size_t temp_pitch = 0;
    uint8_t *d_ver_pool = nullptr;   size_t ver_pitch = 0;

    // Lookup Table (LUT) pool used by cuDilithium to keep GPU SMs busy
    // even when some signatures fail rejection sampling and must retry.
    task_lut lut{};
};

inline void gpu_workspace_init(GpuWorkspace &ws, size_t batch_size, size_t msg_len) {
    ws.batch_size = batch_size;
    ws.msg_len = msg_len;
    ws.exec_threshold = (batch_size < 2048) ? batch_size : 2048;

    CHECK_CUDA_ERROR(cudaMallocHost(&ws.h_pk, batch_size * CRYPTO_PUBLICKEYBYTES));
    CHECK_CUDA_ERROR(cudaMallocHost(&ws.h_sk, batch_size * CRYPTO_SECRETKEYBYTES));
    CHECK_CUDA_ERROR(cudaMallocHost(&ws.h_msg, batch_size * msg_len));
    CHECK_CUDA_ERROR(cudaMallocHost(&ws.h_sig_cpu, batch_size * CRYPTO_BYTES));
    CHECK_CUDA_ERROR(cudaMallocHost(&ws.h_sig_gpu, batch_size * CRYPTO_BYTES));
    CHECK_CUDA_ERROR(cudaMallocHost(&ws.h_verify_ret, batch_size * sizeof(int)));

    size_t mem_kp = ALIGN_TO_256_BYTES(CRYPTO_PUBLICKEYBYTES) +
                    ALIGN_TO_256_BYTES(CRYPTO_SECRETKEYBYTES) +
                    DILITHIUM_K * DILITHIUM_N * sizeof(int32_t);
    CHECK_CUDA_ERROR(cudaMallocPitch(&ws.d_kp_pool, &ws.kp_pitch, mem_kp, batch_size));

    size_t mem_sign = ALIGN_TO_256_BYTES(CRYPTO_BYTES) +
                      ALIGN_TO_256_BYTES(CRYPTO_SECRETKEYBYTES) +
                      ALIGN_TO_256_BYTES(SEEDBYTES) +
                      ALIGN_TO_256_BYTES(SEEDBYTES + msg_len) +
                      ALIGN_TO_256_BYTES(SEEDBYTES + CRHBYTES + DILITHIUM_K * POLYW1_PACKEDBYTES) +
                      ALIGN_TO_256_BYTES(CRHBYTES) +
                      (DILITHIUM_K * DILITHIUM_L + 3 * DILITHIUM_L + 4 * DILITHIUM_K + 1) * DILITHIUM_N * sizeof(int32_t);
    CHECK_CUDA_ERROR(cudaMallocPitch(&ws.d_sign_pool, &ws.sign_pitch, mem_sign, batch_size));

    ws.lut.sign_lut.resize(batch_size);
    CHECK_CUDA_ERROR(cudaMallocHost(&ws.lut.h_exec_lut, sizeof(uint32_t) * ws.exec_threshold));
    CHECK_CUDA_ERROR(cudaMallocHost(&ws.lut.h_done_lut, sizeof(uint8_t) * ws.exec_threshold));
    CHECK_CUDA_ERROR(cudaMallocHost(&ws.lut.h_copy_lut, sizeof(copy_lut_element) * ws.exec_threshold));
    CHECK_CUDA_ERROR(cudaMalloc(&ws.lut.d_exec_lut, sizeof(uint32_t) * ws.exec_threshold));
    CHECK_CUDA_ERROR(cudaMalloc(&ws.lut.d_done_lut, sizeof(uint8_t) * ws.exec_threshold));
    CHECK_CUDA_ERROR(cudaMalloc(&ws.lut.d_copy_lut, sizeof(copy_lut_element) * ws.exec_threshold));

    size_t mem_temp = ALIGN_TO_256_BYTES(CRYPTO_BYTES) +
                      ALIGN_TO_256_BYTES(CRHBYTES + DILITHIUM_K * POLYW1_PACKEDBYTES) +
                      (2 * DILITHIUM_L + 3 * DILITHIUM_K) * DILITHIUM_N * sizeof(int32_t);
    CHECK_CUDA_ERROR(cudaMallocPitch(&ws.d_temp_pool, &ws.temp_pitch, mem_temp, ws.exec_threshold));

    size_t mem_ver = ALIGN_TO_256_BYTES(CRYPTO_BYTES) +
                     ALIGN_TO_256_BYTES(CRYPTO_PUBLICKEYBYTES) +
                     ALIGN_TO_256_BYTES(SEEDBYTES + msg_len) +
                     ALIGN_TO_256_BYTES(CRHBYTES + DILITHIUM_K * POLYW1_PACKEDBYTES) +
                     ALIGN_TO_256_BYTES(SEEDBYTES) +
                     (DILITHIUM_K * DILITHIUM_L + DILITHIUM_L + 3 * DILITHIUM_K + 1) * DILITHIUM_N * sizeof(int32_t) +
                     sizeof(int);
    CHECK_CUDA_ERROR(cudaMallocPitch(&ws.d_ver_pool, &ws.ver_pitch, mem_ver, batch_size));
}

/*
 * [GPU PARALLELISM] Generate all (pk, sk) keypairs in parallel on CUDA.
 * Inside crypto_sign_keypair:
 *   - Grid dimension = batch_size CUDA blocks (1 block per keypair)
 *   - 32 warp threads cooperate per block on Keccak SHAKE + NTT + rounding
 */
inline GpuBenchResult gpu_keypair_parallel(GpuWorkspace &ws, const std::vector<cudaStream_t> &streams) {
    size_t n_streams = streams.size();
    auto t0 = std::chrono::steady_clock::now();

    for (size_t s = 0; s < n_streams; ++s) {
        size_t chunk = ws.batch_size / n_streams;
        size_t count = chunk + ((s == n_streams - 1) ? (ws.batch_size % n_streams) : 0);
        // [CUDA KERNEL LAUNCH] Asynchronous launch onto CUDA stream s
        crypto_sign_keypair(
                ws.h_pk + s * chunk * CRYPTO_PUBLICKEYBYTES,
                ws.h_sk + s * chunk * CRYPTO_SECRETKEYBYTES,
                ws.d_kp_pool + s * chunk * ws.kp_pitch,
                ws.kp_pitch, count, streams[s]);
    }
    cudaDeviceSynchronize(); // Wait for all GPU streams to finish

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {ms, (ms > 0.0) ? (ws.batch_size / (ms / 1000.0)) : 0.0};
}

/*
 * [HYBRID CPU-OPENMP + GPU-CUDA PARALLELISM] Batched Dilithium Signing.
 *
 * Parallelism breakdown:
 *   1. "#pragma omp parallel for" spawns N_STREAMS CPU worker threads.
 *   2. Each CPU thread drives one dedicated CUDA stream (streams[s]).
 *   3. Inside each stream, cuDilithium launches CUDA kernels for:
 *      - SHAKE-256 / SHAKE-128 (warp-level register shuffles)
 *      - Matrix A expansion + Radix-2/8 NTT (shared-memory butterflies)
 *      - Lookup-table rejection sampling (keeps GPU SMs saturated)
 */
inline GpuBenchResult gpu_sign_parallel(GpuWorkspace &ws, const std::vector<cudaStream_t> &streams) {
    size_t n_streams = streams.size();
    size_t smlen = 0;
    auto t0 = std::chrono::steady_clock::now();

#pragma omp parallel for default(none) shared(ws, streams, n_streams, smlen)
    for (ptrdiff_t s = 0; s < static_cast<ptrdiff_t>(n_streams); ++s) {
        size_t chunk = ws.batch_size / n_streams;
        size_t count = chunk + ((static_cast<size_t>(s) == n_streams - 1) ? (ws.batch_size % n_streams) : 0);
        size_t th = ws.exec_threshold / n_streams;
        if (th < 1) th = 1;
        size_t lth = th + ((static_cast<size_t>(s) == n_streams - 1) ? (ws.exec_threshold % n_streams) : 0);
        if (lth > ws.exec_threshold) lth = ws.exec_threshold;

        // Per-stream slice of the lookup-table (LUT) buffers
        task_lut lut_s = {};
        lut_s.sign_lut.resize(count);
        lut_s.h_exec_lut = ws.lut.h_exec_lut + s * th;
        lut_s.h_done_lut = ws.lut.h_done_lut + s * th;
        lut_s.h_copy_lut = ws.lut.h_copy_lut + s * th;
        lut_s.d_exec_lut = ws.lut.d_exec_lut + s * th;
        lut_s.d_done_lut = ws.lut.d_done_lut + s * th;
        lut_s.d_copy_lut = ws.lut.d_copy_lut + s * th;

        // [GPU PARALLEL SIGNING] Executes H2D copy, CUDA kernels, and D2H copy on streams[s]
        crypto_sign_signature(
                ws.h_sig_gpu + s * chunk * CRYPTO_BYTES, CRYPTO_BYTES, &smlen,
                ws.h_msg + s * chunk * ws.msg_len, ws.msg_len, ws.msg_len,
                ws.h_sk + s * chunk * CRYPTO_SECRETKEYBYTES,
                ws.d_sign_pool + s * chunk * ws.sign_pitch, ws.sign_pitch,
                ws.d_temp_pool + s * th * ws.temp_pitch, ws.temp_pitch,
                lut_s, lth, count, streams[s]);
    }
    cudaDeviceSynchronize(); // Synchronize all GPU streams back to host

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {ms, (ms > 0.0) ? (ws.batch_size / (ms / 1000.0)) : 0.0};
}

/*
 * [GPU PARALLELISM] Verify a full batch of signatures in parallel on the GPU.
 * Returns {elapsed_ms, ops_per_sec} and sets out_errors to total failed checks.
 */
inline GpuBenchResult gpu_verify_parallel(
        GpuWorkspace &ws,
        const uint8_t *h_signatures,
        const std::vector<cudaStream_t> &streams,
        size_t &out_errors) {
    size_t n_streams = streams.size();
    auto t0 = std::chrono::steady_clock::now();

    for (size_t s = 0; s < n_streams; ++s) {
        size_t chunk = ws.batch_size / n_streams;
        size_t count = chunk + ((s == n_streams - 1) ? (ws.batch_size % n_streams) : 0);
        // [CUDA VERIFY KERNEL] One CUDA block per signature check in parallel
        crypto_sign_verify(
                ws.h_verify_ret + s * chunk,
                h_signatures + s * chunk * CRYPTO_BYTES, CRYPTO_BYTES, CRYPTO_BYTES,
                ws.h_msg + s * chunk * ws.msg_len, ws.msg_len, ws.msg_len,
                ws.h_pk + s * chunk * CRYPTO_PUBLICKEYBYTES,
                ws.d_ver_pool + s * chunk * ws.ver_pitch, ws.ver_pitch,
                count, streams[s]);
    }
    cudaDeviceSynchronize();

    auto t1 = std::chrono::steady_clock::now();
    out_errors = 0;
    for (size_t i = 0; i < ws.batch_size; ++i) {
        if (ws.h_verify_ret[i] != 0) ++out_errors;
    }
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {ms, (ms > 0.0) ? (ws.batch_size / (ms / 1000.0)) : 0.0};
}

inline void gpu_workspace_free(GpuWorkspace &ws) {
    cudaFree(ws.d_kp_pool);
    cudaFree(ws.d_sign_pool);
    cudaFree(ws.d_temp_pool);
    cudaFree(ws.d_ver_pool);
    cudaFree(ws.lut.d_exec_lut);
    cudaFree(ws.lut.d_done_lut);
    cudaFree(ws.lut.d_copy_lut);
    cudaFreeHost(ws.lut.h_exec_lut);
    cudaFreeHost(ws.lut.h_done_lut);
    cudaFreeHost(ws.lut.h_copy_lut);
    cudaFreeHost(ws.h_pk);
    cudaFreeHost(ws.h_sk);
    cudaFreeHost(ws.h_msg);
    cudaFreeHost(ws.h_sig_cpu);
    cudaFreeHost(ws.h_sig_gpu);
    cudaFreeHost(ws.h_verify_ret);
}
