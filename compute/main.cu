/*
 * ============================================================================
 * FILE 3 of 3: main.cu  (END-TO-END DEMO & PROFESSOR EXPLANATION DRIVER)
 * ============================================================================
 * Purpose:
 *   Cleanly orchestrates and compares CPU vs. GPU CRYSTALS-Dilithium (ML-DSA-44):
 *     Step 1 [CPU]        : Prepare N random messages on the host CPU
 *     Step 2 [GPU]        : Generate N keypairs in parallel on CUDA streams
 *     Step 3 [CPU]        : Sign N messages sequentially on 1 CPU core
 *     Step 4 [CPU+GPU]    : Sign the same N messages in parallel (OpenMP + CUDA)
 *     Step 5 [GPU]        : Verify BOTH CPU and GPU signatures in parallel on GPU
 *     Step 6 [SUMMARY]    : Print latency, throughput, speedup, and PASS/FAIL
 * ============================================================================
 */

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cpu_baseline.hpp"
#include "gpu_parallel.cuh"

int main(int argc, char **argv) {
    size_t batch_size = (argc > 1) ? static_cast<size_t>(std::strtoull(argv[1], nullptr, 10)) : 1000;
    size_t n_streams = (argc > 2) ? static_cast<size_t>(std::strtoull(argv[2], nullptr, 10)) : 4;
    const size_t msg_len = 32;

    if (batch_size < 1) batch_size = 1;
    if (n_streams < 1) n_streams = 1;
    if (n_streams > batch_size) n_streams = batch_size;

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);

    std::printf("==================================================================\n");
    std::printf(" cuDilithium Simple 3-File Demo (ML-DSA-44 / Dilithium-2)\n");
    std::printf(" GPU: %s (%d SMs) | Batch: %zu | Streams: %zu\n",
                prop.name, prop.multiProcessorCount, batch_size, n_streams);
    std::printf("==================================================================\n\n");

    // Initialize pinned CPU buffers + pitched GPU device memory pools
    GpuWorkspace ws;
    gpu_workspace_init(ws, batch_size, msg_len);

    std::vector<cudaStream_t> streams(n_streams);
    for (auto &st : streams) {
        CHECK_CUDA_ERROR(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    }

    // [STEP 1 - CPU] Create random messages on host
    std::printf("[Step 1 - CPU] Preparing %zu random %zu-byte messages...\n", batch_size, msg_len);
    cpu_prepare_messages(ws.h_msg, batch_size, msg_len);

    // [STEP 2 - GPU PARALLEL] Generate (pk, sk) keypairs across CUDA blocks & streams
    GpuBenchResult kp_res = gpu_keypair_parallel(ws, streams);
    std::printf("[Step 2 - GPU] Keypair Gen (parallel): %8.2f ms | %10.0f keys/s\n",
                kp_res.elapsed_ms, kp_res.ops_per_sec);

    // Warmup 1 small GPU pass so CUDA context & caches are initialized before timing
    gpu_sign_parallel(ws, streams);

    // [STEP 3 - CPU SEQUENTIAL] Sign all messages one-by-one on 1 CPU thread
    std::printf("[Step 3 - CPU] Signing %zu messages sequentially on 1 CPU thread...\n", batch_size);
    CpuBenchResult cpu_sign = cpu_sign_batch_sequential(ws.h_sig_cpu, ws.h_msg, ws.h_sk, batch_size, msg_len);
    std::printf("   -> CPU Sign Time : %8.2f ms | %10.0f sig/s\n",
                cpu_sign.elapsed_ms, cpu_sign.sigs_per_sec);

    // [STEP 4 - HYBRID OPENMP + CUDA PARALLEL] Sign all messages on GPU streams
    std::printf("[Step 4 - GPU] Signing %zu messages in parallel (%zu OpenMP threads + CUDA streams)...\n",
                batch_size, n_streams);
    GpuBenchResult gpu_sign = gpu_sign_parallel(ws, streams);
    std::printf("   -> GPU Sign Time : %8.2f ms | %10.0f sig/s\n",
                gpu_sign.elapsed_ms, gpu_sign.ops_per_sec);

    // [STEP 5 - GPU PARALLEL VERIFICATION] Verify both CPU & GPU signatures on GPU
    size_t cpu_sig_errors = 0;
    size_t gpu_sig_errors = 0;
    gpu_verify_parallel(ws, ws.h_sig_cpu, streams, cpu_sig_errors);
    GpuBenchResult gpu_ver = gpu_verify_parallel(ws, ws.h_sig_gpu, streams, gpu_sig_errors);

    // [STEP 6 - RESULTS SUMMARY]
    double speedup = (gpu_sign.elapsed_ms > 0.0) ? (cpu_sign.elapsed_ms / gpu_sign.elapsed_ms) : 0.0;
    std::printf("\n====================== COMPARISON SUMMARY ========================\n");
    std::printf(" CPU Sequential Sign : %8.2f ms (%9.0f sig/s) | Errors: %zu\n",
                cpu_sign.elapsed_ms, cpu_sign.sigs_per_sec, cpu_sig_errors);
    std::printf(" GPU Parallel Sign   : %8.2f ms (%9.0f sig/s) | Errors: %zu\n",
                gpu_sign.elapsed_ms, gpu_sign.ops_per_sec, gpu_sig_errors);
    std::printf(" GPU Verify (Parallel): %7.2f ms (%9.0f ver/s)\n",
                gpu_ver.elapsed_ms, gpu_ver.ops_per_sec);
    std::printf(" Signing Speedup     : %7.2fx faster on GPU\n", speedup);
    std::printf(" Correctness Check   : %s\n",
                (cpu_sig_errors == 0 && gpu_sig_errors == 0) ? "PASS (All signatures verified)" : "FAIL");
    std::printf("==================================================================\n");

    for (auto &st : streams) cudaStreamDestroy(st);
    gpu_workspace_free(ws);
    return (cpu_sig_errors == 0 && gpu_sig_errors == 0) ? 0 : 1;
}
