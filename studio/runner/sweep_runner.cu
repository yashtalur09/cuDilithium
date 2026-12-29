/*
 * Configurable chunked GPU & CPU-FIPS202 sweep runner for cuDilithium Studio.
 * Supports arbitrary batch sizes (including 100K, 1M, 10M+) on 6 GB GPUs via
 * VRAM-safe chunked streaming and prints live progress to stderr.
 * Links against unmodified cuDilithium{2,3,5}.lib and fips202.lib.
 */

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#include "api.cuh"
#include "cpu_dilithium.hpp"
#include "fips202/fips202.cuh"
#include "util.cuh"

extern "C" {
#include "fips202/fips202.h"
#include "randombytes.h"
}

static void print_double_array(const char *name, const std::vector<double> &vals) {
    std::printf("\"%s\":[", name);
    for (size_t i = 0; i < vals.size(); ++i) {
        std::printf("%.3f%s", vals[i], (i + 1 < vals.size()) ? "," : "");
    }
    std::printf("]");
}

int main(int argc, char **argv) {
    // Args: batch_size mlen exec_threshold n_streams trials run_cpu_shake run_cpu_dsa
    size_t batch_size = (argc > 1) ? static_cast<size_t>(std::strtoull(argv[1], nullptr, 10)) : 1000;
    size_t mlen = (argc > 2) ? static_cast<size_t>(std::strtoull(argv[2], nullptr, 10)) : 32;
    size_t exec_threshold = (argc > 3) ? static_cast<size_t>(std::strtoull(argv[3], nullptr, 10)) : 2048;
    size_t n_streams = (argc > 4) ? static_cast<size_t>(std::strtoull(argv[4], nullptr, 10)) : 4;
    size_t trials = (argc > 5) ? static_cast<size_t>(std::strtoull(argv[5], nullptr, 10)) : 4;
    int run_cpu_shake = (argc > 6) ? std::atoi(argv[6]) : 1;
    int run_cpu_dsa = (argc > 7) ? std::atoi(argv[7]) : ((batch_size <= 10000) ? 1 : 0);

    if (batch_size < 1) batch_size = 1;
    if (mlen < 8) mlen = 8;
    if (n_streams < 1) n_streams = 1;

    size_t free_bytes_init = 0, total_bytes_init = 0;
    cudaError_t mem_err = cudaMemGetInfo(&free_bytes_init, &total_bytes_init);
    if (mem_err != cudaSuccess) {
        std::printf("{\"ok\":false,\"error\":\"%s\"}\n", cudaGetErrorString(mem_err));
        return 1;
    }

    size_t mem_kp = ALIGN_TO_256_BYTES(CRYPTO_PUBLICKEYBYTES) +
                    ALIGN_TO_256_BYTES(CRYPTO_SECRETKEYBYTES) +
                    DILITHIUM_K * DILITHIUM_N * sizeof(int32_t);
    size_t mem_sign = ALIGN_TO_256_BYTES(CRYPTO_BYTES) +
                      ALIGN_TO_256_BYTES(CRYPTO_SECRETKEYBYTES) +
                      ALIGN_TO_256_BYTES(SEEDBYTES) +
                      ALIGN_TO_256_BYTES(SEEDBYTES + mlen) +
                      ALIGN_TO_256_BYTES(SEEDBYTES + CRHBYTES + DILITHIUM_K * POLYW1_PACKEDBYTES) +
                      ALIGN_TO_256_BYTES(CRHBYTES) +
                      DILITHIUM_K * DILITHIUM_L * DILITHIUM_N * sizeof(int32_t) +
                      3 * DILITHIUM_L * DILITHIUM_N * sizeof(int32_t) +
                      4 * DILITHIUM_K * DILITHIUM_N * sizeof(int32_t) +
                      DILITHIUM_N * sizeof(int32_t);
    size_t mem_ver = ALIGN_TO_256_BYTES(CRYPTO_BYTES) +
                     ALIGN_TO_256_BYTES(CRYPTO_PUBLICKEYBYTES) +
                     ALIGN_TO_256_BYTES(SEEDBYTES + mlen) +
                     ALIGN_TO_256_BYTES(CRHBYTES + DILITHIUM_K * POLYW1_PACKEDBYTES) +
                     ALIGN_TO_256_BYTES(SEEDBYTES) +
                     DILITHIUM_K * DILITHIUM_L * DILITHIUM_N * sizeof(int32_t) +
                     DILITHIUM_L * DILITHIUM_N * sizeof(int32_t) +
                     3 * DILITHIUM_K * DILITHIUM_N * sizeof(int32_t) +
                     DILITHIUM_N * sizeof(int32_t) +
                     sizeof(int);

    size_t bytes_per_item = mem_kp + mem_sign + mem_ver;
    size_t max_safe_chunk = static_cast<size_t>((free_bytes_init * 0.68) / std::max<size_t>(bytes_per_item, 1));
    if (max_safe_chunk > 10000) max_safe_chunk = 10000;
    if (max_safe_chunk < 1) max_safe_chunk = 1;

    size_t chunk_cap = std::min(batch_size, max_safe_chunk);
    size_t num_chunks = (batch_size + chunk_cap - 1) / chunk_cap;

    if (n_streams > chunk_cap) n_streams = chunk_cap;
    if (exec_threshold > chunk_cap) exec_threshold = chunk_cap;
    if (exec_threshold < n_streams) exec_threshold = n_streams;
    if (trials < 1) trials = 1;

    std::fprintf(stderr, "[GPU INIT] mode=%d batch=%zu chunk_cap=%zu chunks=%zu mlen=%zu streams=%zu trials=%zu\n",
                 DILITHIUM_MODE, batch_size, chunk_cap, num_chunks, mlen, n_streams, trials);
    std::fflush(stderr);

    size_t smlen = 0;
    uint8_t *h_pk = nullptr, *h_sk = nullptr, *h_m = nullptr, *h_sm = nullptr;
    int *h_ret = nullptr;
    CHECK_CUDA_ERROR(cudaMallocHost(&h_pk, chunk_cap * CRYPTO_PUBLICKEYBYTES));
    CHECK_CUDA_ERROR(cudaMallocHost(&h_sk, chunk_cap * CRYPTO_SECRETKEYBYTES));
    CHECK_CUDA_ERROR(cudaMallocHost(&h_m, chunk_cap * mlen));
    CHECK_CUDA_ERROR(cudaMallocHost(&h_sm, chunk_cap * CRYPTO_BYTES));
    CHECK_CUDA_ERROR(cudaMallocHost(&h_ret, chunk_cap * sizeof(int)));

    std::fprintf(stderr, "[CPU PREP] Generating %zu random %zu-byte message(s) on host...\n", chunk_cap, mlen);
    std::fflush(stderr);
    auto prep_t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < chunk_cap; ++i) {
        randombytes(h_m + i * mlen, mlen);
    }
    auto prep_t1 = std::chrono::steady_clock::now();
    double prep_us = std::chrono::duration<double, std::micro>(prep_t1 - prep_t0).count() * static_cast<double>(num_chunks);
    std::fprintf(stderr, "[CPU PREP DONE] Host message prep=%.2f ms (OpenMP threads=%d)\n", prep_us / 1000.0, omp_get_max_threads());
    std::fflush(stderr);

    uint8_t *d_keypair_mem_pool = nullptr;
    size_t d_keypair_pitch = 0;
    CHECK_CUDA_ERROR(cudaMallocPitch(&d_keypair_mem_pool, &d_keypair_pitch, mem_kp, chunk_cap));

    uint8_t *d_sign_mem_pool = nullptr;
    size_t d_sign_pitch = 0;
    CHECK_CUDA_ERROR(cudaMallocPitch(&d_sign_mem_pool, &d_sign_pitch, mem_sign, chunk_cap));

    task_lut lut{};
    lut.sign_lut.resize(chunk_cap);
    CHECK_CUDA_ERROR(cudaMallocHost(&lut.h_exec_lut, sizeof(uint32_t) * exec_threshold));
    CHECK_CUDA_ERROR(cudaMallocHost(&lut.h_done_lut, sizeof(uint8_t) * exec_threshold));
    CHECK_CUDA_ERROR(cudaMallocHost(&lut.h_copy_lut, sizeof(copy_lut_element) * exec_threshold));
    CHECK_CUDA_ERROR(cudaMalloc(&lut.d_exec_lut, sizeof(uint32_t) * exec_threshold));
    CHECK_CUDA_ERROR(cudaMalloc(&lut.d_done_lut, sizeof(uint8_t) * exec_threshold));
    CHECK_CUDA_ERROR(cudaMalloc(&lut.d_copy_lut, sizeof(copy_lut_element) * exec_threshold));

    uint8_t *d_temp_mem_pool = nullptr;
    size_t d_temp_pitch = 0;
    size_t mem_temp = ALIGN_TO_256_BYTES(CRYPTO_BYTES) +
                      ALIGN_TO_256_BYTES(CRHBYTES + DILITHIUM_K * POLYW1_PACKEDBYTES) +
                      2 * DILITHIUM_L * DILITHIUM_N * sizeof(int32_t) +
                      3 * DILITHIUM_K * DILITHIUM_N * sizeof(int32_t);
    CHECK_CUDA_ERROR(cudaMallocPitch(&d_temp_mem_pool, &d_temp_pitch, mem_temp, exec_threshold));

    uint8_t *d_verify_mem_pool = nullptr;
    size_t d_verify_pitch = 0;
    CHECK_CUDA_ERROR(cudaMallocPitch(&d_verify_mem_pool, &d_verify_pitch, mem_ver, chunk_cap));

    size_t free_bytes_alloc = 0, total_bytes_alloc = 0;
    cudaMemGetInfo(&free_bytes_alloc, &total_bytes_alloc);
    double vram_alloc_mib = (free_bytes_init > free_bytes_alloc)
        ? static_cast<double>(free_bytes_init - free_bytes_alloc) / (1024.0 * 1024.0)
        : 0.0;
    double vram_total_used_mib = static_cast<double>(total_bytes_alloc - free_bytes_alloc) / (1024.0 * 1024.0);

    std::vector<cudaStream_t> streams(n_streams);
    for (auto &s : streams) {
        CHECK_CUDA_ERROR(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    }

    std::vector<double> kp_us, sign_us, verify_us;
    size_t verify_errors = 0;
    size_t log_step = std::max<size_t>(1, num_chunks / 5);

    // 1 warmup (1 chunk) + trials full-batch runs
    for (size_t t = 0; t <= trials; ++t) {
        double trial_kp = 0.0, trial_sign = 0.0, trial_ver = 0.0;
        size_t chunks_this_trial = (t == 0) ? 1 : num_chunks;
        size_t done_sigs = 0;

        for (size_t c = 0; c < chunks_this_trial; ++c) {
            size_t cur_batch = (t == 0) ? chunk_cap : std::min(chunk_cap, batch_size - c * chunk_cap);
            size_t cur_streams = std::min(n_streams, cur_batch);
            size_t cur_thresh = std::min(exec_threshold, cur_batch);
            if (cur_thresh < cur_streams) cur_thresh = cur_streams;

            auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < cur_streams; ++i) {
                size_t b = cur_batch / cur_streams;
                size_t lb = b + ((i == cur_streams - 1) ? (cur_batch % cur_streams) : 0);
                crypto_sign_keypair(h_pk + i * b * CRYPTO_PUBLICKEYBYTES,
                                    h_sk + i * b * CRYPTO_SECRETKEYBYTES,
                                    d_keypair_mem_pool + i * b * d_keypair_pitch,
                                    d_keypair_pitch, lb, streams[i]);
            }
            cudaDeviceSynchronize();
            auto t1 = std::chrono::steady_clock::now();

            auto t2 = std::chrono::steady_clock::now();
#pragma omp parallel for default(none) shared(h_sm, smlen, h_m, mlen, h_sk, d_sign_mem_pool, d_sign_pitch, d_temp_mem_pool, d_temp_pitch, lut, streams, cur_batch, cur_thresh, cur_streams)
            for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(cur_streams); ++i) {
                size_t b = cur_batch / cur_streams;
                size_t lb = b + ((static_cast<size_t>(i) == cur_streams - 1) ? (cur_batch % cur_streams) : 0);
                size_t th = cur_thresh / cur_streams;
                if (th < 1) th = 1;
                size_t lth = th + ((static_cast<size_t>(i) == cur_streams - 1) ? (cur_thresh % cur_streams) : 0);
                if (lth > cur_thresh) lth = cur_thresh;
                task_lut lut_i = {};
                lut_i.sign_lut.resize(lb);
                lut_i.h_exec_lut = lut.h_exec_lut + i * th;
                lut_i.h_done_lut = lut.h_done_lut + i * th;
                lut_i.h_copy_lut = lut.h_copy_lut + i * th;
                lut_i.d_exec_lut = lut.d_exec_lut + i * th;
                lut_i.d_done_lut = lut.d_done_lut + i * th;
                lut_i.d_copy_lut = lut.d_copy_lut + i * th;
                crypto_sign_signature(
                    h_sm + i * b * CRYPTO_BYTES, CRYPTO_BYTES, &smlen,
                    h_m + i * b * mlen, mlen, mlen,
                    h_sk + i * b * CRYPTO_SECRETKEYBYTES,
                    d_sign_mem_pool + i * b * d_sign_pitch, d_sign_pitch,
                    d_temp_mem_pool + i * th * d_temp_pitch, d_temp_pitch,
                    lut_i, lth, lb, streams[i]);
            }
            cudaDeviceSynchronize();
            auto t3 = std::chrono::steady_clock::now();

            auto t4 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < cur_streams; ++i) {
                size_t b = cur_batch / cur_streams;
                size_t lb = b + ((i == cur_streams - 1) ? (cur_batch % cur_streams) : 0);
                crypto_sign_verify(
                    h_ret + i * b,
                    h_sm + i * b * CRYPTO_BYTES, CRYPTO_BYTES, CRYPTO_BYTES,
                    h_m + i * b * mlen, mlen, mlen,
                    h_pk + i * b * CRYPTO_PUBLICKEYBYTES,
                    d_verify_mem_pool + i * b * d_verify_pitch, d_verify_pitch,
                    lb, streams[i]);
            }
            cudaDeviceSynchronize();
            auto t5 = std::chrono::steady_clock::now();

            if (t > 0) {
                for (size_t i = 0; i < cur_batch; ++i) {
                    if (h_ret[i]) ++verify_errors;
                }
                trial_kp += std::chrono::duration<double, std::micro>(t1 - t0).count();
                trial_sign += std::chrono::duration<double, std::micro>(t3 - t2).count();
                trial_ver += std::chrono::duration<double, std::micro>(t5 - t4).count();
                done_sigs += cur_batch;

                if (num_chunks > 1 && ((c + 1) % log_step == 0 || c + 1 == chunks_this_trial)) {
                    double cur_tp = (trial_sign > 0) ? (done_sigs / (trial_sign / 1e6)) : 0.0;
                    std::fprintf(stderr, "[GPU COMPUTING] mode=%d trial=%zu/%zu chunk=%zu/%zu sigs=%zu/%zu sign_tp=%.0f sig/s errors=%zu\n",
                                 DILITHIUM_MODE, t, trials, c + 1, num_chunks, done_sigs, batch_size, cur_tp, verify_errors);
                    std::fflush(stderr);
                }
            }
        }

        if (t > 0) {
            kp_us.push_back(trial_kp);
            sign_us.push_back(trial_sign);
            verify_us.push_back(trial_ver);
            double tp = (trial_sign > 0) ? (batch_size / (trial_sign / 1e6)) : 0.0;
            std::fprintf(stderr, "[GPU TRIAL DONE] mode=%d batch=%zu trial=%zu/%zu kp=%.2fms sign=%.2fms ver=%.2fms sign_tp=%.0f sig/s verified=%s\n",
                         DILITHIUM_MODE, batch_size, t, trials, trial_kp / 1000.0, trial_sign / 1000.0, trial_ver / 1000.0, tp,
                         verify_errors == 0 ? "PASS" : "FAIL");
            std::fflush(stderr);
        }
    }

    // CPU ML-DSA Signing benchmark (single-thread reference, cross-verified on GPU)
    std::vector<double> cpu_sign_us;
    if (run_cpu_dsa) {
        std::fprintf(stderr, "[CPU ML-DSA-%d] Signing %zu message(s) on CPU (fips202.c + NTT)...\n", DILITHIUM_MODE, batch_size);
        std::fflush(stderr);
        for (size_t t = 0; t <= trials; ++t) {
            double c_sign_us = 0.0;
            size_t chunks_this = (t == 0) ? 1 : num_chunks;
            size_t cpu_siglen = 0;
            size_t cpu_errs = 0;
            for (size_t c = 0; c < chunks_this; ++c) {
                size_t cur_batch = (t == 0) ? std::min<size_t>(chunk_cap, 16) : std::min(chunk_cap, batch_size - c * chunk_cap);
                auto cs0 = std::chrono::steady_clock::now();
                for (size_t i = 0; i < cur_batch; ++i) {
                    cpu_crypto_sign_signature(h_sm + i * CRYPTO_BYTES, &cpu_siglen,
                                              h_m + i * mlen, mlen,
                                              h_sk + i * CRYPTO_SECRETKEYBYTES);
                }
                auto cs1 = std::chrono::steady_clock::now();
                if (t > 0) {
                    c_sign_us += std::chrono::duration<double, std::micro>(cs1 - cs0).count();
                    // Cross-verify CPU signatures using GPU verifier
                    crypto_sign_verify(h_ret, h_sm, CRYPTO_BYTES, CRYPTO_BYTES,
                                       h_m, mlen, mlen, h_pk,
                                       d_verify_mem_pool, d_verify_pitch, cur_batch, streams[0]);
                    cudaStreamSynchronize(streams[0]);
                    for (size_t i = 0; i < cur_batch; ++i) {
                        if (h_ret[i]) ++cpu_errs;
                    }
                }
            }
            if (t > 0) {
                verify_errors += cpu_errs;
                cpu_sign_us.push_back(c_sign_us);
                double c_tp = (c_sign_us > 0) ? (batch_size / (c_sign_us / 1e6)) : 0.0;
                std::fprintf(stderr, "[CPU ML-DSA-%d] trial=%zu/%zu cpu_sign=%.2fms (%.0f sig/s) | gpu_verify=%s\n",
                             DILITHIUM_MODE, t, trials, c_sign_us / 1000.0, c_tp, cpu_errs == 0 ? "PASS" : "FAIL");
                std::fflush(stderr);
            }
        }
    }

    // Chunked CPU vs GPU FIPS-202 SHAKE-256 apples-to-apples benchmark
    std::vector<double> cpu_shake_us, gpu_shake_h2d_us, gpu_shake_kernel_us, gpu_shake_d2h_us, gpu_shake_e2e_us;
    if (run_cpu_shake) {
        size_t in_pitch = ALIGN_TO_256_BYTES(mlen);
        size_t out_pitch = ALIGN_TO_256_BYTES(CRHBYTES);
        uint8_t *h_shake_out_cpu = nullptr, *h_shake_out_gpu = nullptr;
        uint8_t *d_shake_in = nullptr, *d_shake_out = nullptr;
        size_t d_in_pitch = 0, d_out_pitch = 0;
        CHECK_CUDA_ERROR(cudaMallocHost(&h_shake_out_cpu, chunk_cap * CRHBYTES));
        CHECK_CUDA_ERROR(cudaMallocHost(&h_shake_out_gpu, chunk_cap * CRHBYTES));
        CHECK_CUDA_ERROR(cudaMallocPitch(&d_shake_in, &d_in_pitch, in_pitch, chunk_cap));
        CHECK_CUDA_ERROR(cudaMallocPitch(&d_shake_out, &d_out_pitch, out_pitch, chunk_cap));

        cudaEvent_t ev0, ev1, ev2, ev3;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventCreate(&ev2);
        cudaEventCreate(&ev3);

        for (size_t t = 0; t <= trials; ++t) {
            double c_us = 0, h2d_us = 0, kern_us = 0, d2h_us = 0, e2e_us = 0;
            size_t chunks_this = (t == 0) ? 1 : num_chunks;
            if (t == 1) {
                std::fprintf(stderr, "[CPU+GPU SHAKE-256] Comparing CPU fips202.c vs GPU kernel across %zu messages (%zu bytes)...\n", batch_size, mlen);
                std::fflush(stderr);
            }
            for (size_t c = 0; c < chunks_this; ++c) {
                size_t cur_batch = (t == 0) ? chunk_cap : std::min(chunk_cap, batch_size - c * chunk_cap);
                auto c0 = std::chrono::steady_clock::now();
                for (size_t i = 0; i < cur_batch; ++i) {
                    shake256(h_shake_out_cpu + i * CRHBYTES, CRHBYTES, h_m + i * mlen, mlen);
                }
                auto c1 = std::chrono::steady_clock::now();

                cudaEventRecord(ev0);
                cudaMemcpy2DAsync(d_shake_in, d_in_pitch, h_m, mlen, mlen, cur_batch, cudaMemcpyHostToDevice);
                cudaEventRecord(ev1);
                notmp_shake_new_kernel<SHAKE256_RATE, 0x1f><<<(cur_batch + 3) / 4, dim3(32, 4), SHAKE256_RATE>>>(
                    d_shake_out, d_out_pitch, CRHBYTES, d_shake_in, d_in_pitch, mlen, static_cast<unsigned>(cur_batch));
                cudaEventRecord(ev2);
                cudaMemcpy2DAsync(h_shake_out_gpu, CRHBYTES, d_shake_out, d_out_pitch, CRHBYTES, cur_batch, cudaMemcpyDeviceToHost);
                cudaEventRecord(ev3);
                cudaEventSynchronize(ev3);

                float h2d_ms = 0, kern_ms = 0, d2h_ms = 0, e2e_ms = 0;
                cudaEventElapsedTime(&h2d_ms, ev0, ev1);
                cudaEventElapsedTime(&kern_ms, ev1, ev2);
                cudaEventElapsedTime(&d2h_ms, ev2, ev3);
                cudaEventElapsedTime(&e2e_ms, ev0, ev3);

                if (t > 0) {
                    for (size_t i = 0; i < cur_batch; ++i) {
                        if (std::memcmp(h_shake_out_cpu + i * CRHBYTES, h_shake_out_gpu + i * CRHBYTES, CRHBYTES) != 0) {
                            ++verify_errors;
                            break;
                        }
                    }
                    c_us += std::chrono::duration<double, std::micro>(c1 - c0).count();
                    h2d_us += h2d_ms * 1000.0;
                    kern_us += kern_ms * 1000.0;
                    d2h_us += d2h_ms * 1000.0;
                    e2e_us += e2e_ms * 1000.0;
                }
            }
            if (t > 0) {
                cpu_shake_us.push_back(c_us);
                gpu_shake_h2d_us.push_back(h2d_us);
                gpu_shake_kernel_us.push_back(kern_us);
                gpu_shake_d2h_us.push_back(d2h_us);
                gpu_shake_e2e_us.push_back(e2e_us);
                double cpu_tp = (c_us > 0) ? (batch_size / (c_us / 1e6)) : 0.0;
                double gpu_tp = (e2e_us > 0) ? (batch_size / (e2e_us / 1e6)) : 0.0;
                std::fprintf(stderr, "[CPU SHAKE-256] trial=%zu/%zu cpu=%.3fms (%.0f H/s) | [GPU SHAKE-256] e2e=%.3fms (%.0f H/s, kernel=%.3fms) | match=%s\n",
                             t, trials, c_us / 1000.0, cpu_tp, e2e_us / 1000.0, gpu_tp, kern_us / 1000.0,
                             verify_errors == 0 ? "OK" : "MISMATCH");
                std::fflush(stderr);
            }
        }

        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaEventDestroy(ev2);
        cudaEventDestroy(ev3);
        cudaFree(d_shake_in);
        cudaFree(d_shake_out);
        cudaFreeHost(h_shake_out_cpu);
        cudaFreeHost(h_shake_out_gpu);
    }

    std::printf("{");
    std::printf("\"ok\":true,");
    std::printf("\"mode\":%d,\"batch\":%zu,\"chunk_cap\":%zu,\"chunks\":%zu,\"mlen\":%zu,\"streams\":%zu,\"trials\":%zu,",
                DILITHIUM_MODE, batch_size, chunk_cap, num_chunks, mlen, n_streams, trials);
    std::printf("\"prep_us\":%.3f,\"vram_alloc_mib\":%.2f,\"vram_used_mib\":%.2f,\"errors\":%zu,",
                prep_us, vram_alloc_mib, vram_total_used_mib, verify_errors);
    print_double_array("keypair_us", kp_us); std::printf(",");
    print_double_array("sign_us", sign_us); std::printf(",");
    print_double_array("verify_us", verify_us); std::printf(",");
    print_double_array("cpu_sign_us", cpu_sign_us); std::printf(",");
    print_double_array("cpu_shake_us", cpu_shake_us); std::printf(",");
    print_double_array("gpu_shake_h2d_us", gpu_shake_h2d_us); std::printf(",");
    print_double_array("gpu_shake_kernel_us", gpu_shake_kernel_us); std::printf(",");
    print_double_array("gpu_shake_d2h_us", gpu_shake_d2h_us); std::printf(",");
    print_double_array("gpu_shake_e2e_us", gpu_shake_e2e_us);
    std::printf("}\n");

    for (auto &s : streams) cudaStreamDestroy(s);
    cudaFree(d_keypair_mem_pool);
    cudaFree(d_sign_mem_pool);
    cudaFree(d_temp_mem_pool);
    cudaFreeHost(lut.h_exec_lut);
    cudaFreeHost(lut.h_done_lut);
    cudaFreeHost(lut.h_copy_lut);
    cudaFree(lut.d_exec_lut);
    cudaFree(lut.d_done_lut);
    cudaFree(lut.d_copy_lut);
    cudaFree(d_verify_mem_pool);
    cudaFreeHost(h_pk);
    cudaFreeHost(h_sk);
    cudaFreeHost(h_m);
    cudaFreeHost(h_sm);
    cudaFreeHost(h_ret);
    return verify_errors == 0 ? 0 : 1;
}
