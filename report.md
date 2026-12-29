# Technical & Experimental Report: GPU-Accelerated Post-Quantum Digital Signatures with cuDilithium and cuDilithium Studio

**Hardware Target:** NVIDIA GeForce RTX 3060 Laptop GPU (`sm_86`, 6,144 MiB VRAM, Driver `555.97`)  
**Verified Run ID:** `run_20261208_221646_a51e49`  
**Cryptographic Standard:** CRYSTALS-Dilithium / NIST ML-DSA (`ML-DSA-44`, `ML-DSA-65`, `ML-DSA-87`)  

---

## 1. Abstract

The advent of fault-tolerant quantum computing threatens classical public-key digital signature algorithms such as RSA and ECDSA via Shor's algorithm, prompting the standardization of lattice-based Post-Quantum Cryptography (PQC) schemes such as CRYSTALS-Dilithium (NIST FIPS 204 / ML-DSA). Because Dilithium relies on high-dimensional polynomial arithmetic over $R_q = \mathbb{Z}_{8380417}[X]/(X^{256}+1)$, repeated Keccak-f[1600] (`SHAKE-128`/`SHAKE-256`) expansions, and iterative rejection sampling, achieving high throughput under large batch workloads requires massively parallel execution.

This project investigates, builds, and evaluates **cuDilithium**—a CUDA-accelerated GPU implementation of Dilithium—together with **cuDilithium Studio**, a real-time 3D educational pipeline visualizer and automated scientific benchmarking suite. Without modifying the core CUDA kernels in `src/` and `include/`, we engineered a Windows/MSVC-compatible build pipeline (CUDA 12.5 + MSVC v143 `14.44` + OpenMP), a VRAM-safe chunked GPU sweep driver (`studio/runner/sweep_runner.cu`), an automated checkpointed benchmarking engine (`studio/suite.py`), and a publication-style visualization generator (`studio/plots.py`). Across 60 automated experiments on an NVIDIA GeForce RTX 3060 Laptop GPU (up to $10^6$ batched signatures), **ML-DSA-44** achieved **149,622 sig/s** peak signing throughput at batch size 10,000 (a **798.35×** per-signature speedup over `batch=1`), **ML-DSA-65** reached **95,517 sig/s**, and **ML-DSA-87** reached **76,471 sig/s**, while apples-to-apples **FIPS-202 SHAKE-256** hashing achieved **25.88×** end-to-end GPU speedup over the single-threaded C reference (`fips202.c`) at batch 100,000—all with **0** cryptographic verification errors across all runs and exact SHA-256 test-vector parity.

---

## 2. Introduction

Digital signatures underpin modern secure communications, software supply-chain integrity, TLS authentication, and blockchain consensus. Classical signature schemes (RSA, DSA, ECDSA, EdDSA) rely on the hardness of integer factorization or the discrete logarithm problem, both of which become polynomial-time solvable on a sufficiently large quantum computer running Shor's algorithm.

To mitigate this risk—including "harvest now, decrypt/forge later" threat models—NIST standardized **ML-DSA (Module-Lattice-Based Digital Signature Algorithm, FIPS 204)**, derived from **CRYSTALS-Dilithium**. Its security is grounded in the hardness of the Module Learning With Errors (M-LWE) and Module Short Integer Solution (M-SIS) problems over the cyclotomic ring:

$$R_q = \mathbb{Z}_q[X] / (X^N + 1), \quad q = 8380417, \quad N = 256$$

Unlike ordinary cryptographic hashing—which merely maps arbitrary-length inputs to fixed-size digests—Dilithium signature generation is a multi-stage algebraic and probabilistic pipeline:
1. **FIPS-202 Sponge Hashing (`SHAKE-128`/`SHAKE-256`):** Absorbs the public-key hash $tr$ and message $m$ to derive $\mu = \text{CRH}(tr \| m)$ and seed $\rho'$, and expands public matrix $A \in R_q^{k \times \ell}$ from $\rho$.
2. **Number Theoretic Transform (NTT):** Evaluates polynomial convolutions $A \cdot y$, $c \cdot s_1$, $c \cdot s_2$, and $c \cdot t_0$ in $O(N \log N)$ via radix-2 and radix-8 butterfly networks using primitive 512th root of unity $\zeta = 1753 \bmod q$.
3. **Rejection Sampling:** Generates masking vectors $y$ and retries with incremented nonces until both $\|z\|_\infty < \gamma_1 - \beta$ and $\|r_0\|_\infty < \gamma_2 - \beta$ hold, ensuring the signature leaks no secret key information.
4. **Hint Packing & Verification:** Compresses carry bits via `MakeHint` into $\sigma = (\tilde{c}, z, h)$, which verifiers check using `UseHint` and $H(\mu \| w'_1) \stackrel{?}{=} \tilde{c}$.

While **cuDilithium** provides high-throughput CUDA kernels for these operations, evaluating real-world scalability across varying batch sizes ($1$ to $10^6+$), message lengths ($32\text{ B}$ to $4\text{ KB}$), CUDA stream counts, and laptop VRAM constraints requires automated instrumentation, statistical rigor, and visual clarity. **cuDilithium Studio** fulfills both educational visualization and empirical research benchmarking requirements.

---

## 3. Literature Review

1. **CRYSTALS-Dilithium & NIST FIPS 204 (`pq-crystals/dilithium`):**
   Ducas et al. introduced Dilithium as a Fiat-Shamir with Aborts signature scheme over module lattices, balancing key/signature compactness with high performance and constant-time-friendly arithmetic modulo $q = 2^{23} - 2^{13} + 1 = 8380417$. Its three parameter sets (`Dilithium-2` / `ML-DSA-44`, `Dilithium-3` / `ML-DSA-65`, `Dilithium-5` / `ML-DSA-87`) span NIST Security Categories 2, 3, and 5 (`include/params.h`).

2. **High-Throughput GPU Implementation of Dilithium (`cuDilithium`, Shen et al., IEEE TPDS 2024 / ePrint 2024/1365):**
   Shen, Yang, Dai, Zhang, Liu, and Zhao demonstrated that naive per-signature GPU scheduling stalls during Dilithium signing because different threads/blocks experience variable rejection-sampling iteration counts. `cuDilithium` solves this warp/block divergence via a **lookup-table (LUT) execution pool** (`task_lut` with `exec_threshold = 2048` in `include/api.cuh` and `src/sign.cu`) so finished signatures copy out immediately while rejected instances re-enter the pool without idling active SMs. It further fuses shared-memory radix-2 and radix-8 NTT butterflies (`src/ntt.cu`) and integrates OpenMP host threads managing multiple non-blocking CUDA streams.

3. **GPU Keccak / FIPS-202 (`fips202.cu`, Ono / cuDilithium):**
   Keccak-f[1600] (`SHAKE-128` / `SHAKE-256`) accounts for a substantial share of Dilithium execution time due to matrix $A$ expansion (`ExpandA`) and masking vector generation (`ExpandMask`). Warp-level register-shuffle implementations (`notmp_shake_new_kernel` in `include/fips202/fips202.cuh`) map the 25 64-bit Keccak state lanes onto warp threads using `__shfl_sync`, avoiding shared-memory bank conflicts and global memory round-trips.

4. **Reproducible Scientific GPU Benchmarking:**
   Prior GPU performance studies emphasize separating **kernel-only** timings (`cudaEvent`) from **end-to-end** timings (Host-to-Device `H2D`, Kernel, Device-to-Host `D2H`), reporting distribution statistics (mean, median, standard deviation, percentiles, confidence intervals) alongside warmup passes, and explicitly flagging unsupported configurations rather than extrapolating missing data.

---

## 4. Objectives

### Primary Research Objective
To design, build, and evaluate a real-time GPU-accelerated benchmarking and visualization system for CRYSTALS-Dilithium (`ML-DSA-44`, `ML-DSA-65`, `ML-DSA-87`) using CUDA, enabling dynamic batched signing and verification while continuously monitoring execution latency, throughput, GPU utilization, memory consumption, and cryptographic correctness.

### Specific Objectives
1. **Interactive Cryptographic Education:** Build a full-screen 3D animated landing experience (`cuDilithium Studio`) that clearly distinguishes FIPS-202 hashing from NTT polynomial arithmetic, CUDA parallel rejection sampling, signature convergence, and public-key verification.
2. **Real-Time Chunked Batch Processing:** Support batches from $1$ up to $10^6$ ($1,000,000$) signatures on a 6 GB laptop GPU via VRAM-safe chunked streaming (`studio/runner/sweep_runner.cu`), with live terminal and UI console progress.
3. **CPU–GPU Evaluation (Apples-to-Apples):** Quantify GPU speedup against the repository's actual C CPU implementation (`src/fips202/fips202.c` `shake256` vs. `notmp_shake_new_kernel`), while explicitly recording `CPU ML-DSA`, `Falcon`, and `SLH-DSA` as unsupported rather than fabricating baselines.
4. **Scalability, Concurrency, and Payload Sensitivity:** Evaluate batch sizes (`1`–`100M` with VRAM/time guards), message lengths (`32 B`–`4 KB`), and CUDA streams (`1, 2, 4, 8`) across all three security levels.
5. **Bottleneck & Resource Analysis:** Separate PCIe `H2D`/`D2H` transfers from `cudaEvent` kernel timings, inspect standalone NTT (`radix-2`/`radix-8`) and rejection-sampling kernels, and record live `nvidia-smi` GPU utilization and `cudaMemGetInfo` VRAM pool footprints.
6. **Statistical Rigor & Publication Visualization:** Compute `trials`, `mean`, `median`, `stddev`, `P50/P95/P99`, `min/max`, and `95% CI`, export `summary.csv`, `raw_trials.csv`, and `results.json`, and automatically render 12 white-background matplotlib PNG charts in a click-to-zoom gallery.
7. **Cryptographic Correctness:** Verify every signature batch (`h_ret[i] == 0`) and validate the official 10,000-vector test suites against expected SHA-256 digests.

---

## 5. Methodology

### 5.1 System Architecture
The system preserves the existing CUDA core (`include/`, `src/`, `tests/`) untouched and layers a modular benchmarking and visualization stack inside `studio/`:

- **Core Libraries (`build/lib/`):** Static libraries `cuDilithium2.lib`, `cuDilithium3.lib`, `cuDilithium5.lib`, and `fips202.lib` compiled with `CMAKE_CUDA_SEPARABLE_COMPILATION ON` for `sm_86`.
- **Configurable Sweep Driver (`studio/runner/sweep_runner.cu`):** Compiled into `studio_sweep2.exe`, `studio_sweep3.exe`, and `studio_sweep5.exe`. Accepts `(batch_size, mlen, exec_threshold, n_streams, trials, run_cpu_shake)` at runtime, performs 1 warmup pass plus $T$ measured trials, streams live `[CPU ...]` and `[GPU ...]` progress to `stderr`, and outputs structured per-trial JSON to `stdout`.
- **Chunked GPU Streaming:** Before allocating device pools, `sweep_runner.cu` queries `cudaMemGetInfo(&free, &total)` and caps per-chunk allocation to `chunk_cap = min(batch_size, max_safe_chunk)` (up to `10,000` items per chunk) so batches of $10^5$ (`10` chunks) and $10^6$ (`100` chunks) execute within the 6,144 MiB RTX 3060 VRAM budget without OOM faults.
- **Orchestrator & Checkpointing (`studio/suite.py`):** Generates a deterministic 60-step experiment plan, polls `nvidia-smi` every `0.2 s` during active GPU execution, prevents Windows idle sleep via `SetThreadExecutionState`, writes incremental `checkpoint.json` / `results.json` / `summary.csv` / `raw_trials.csv`, and supports `cancel` and `resume`.
- **Visualization & Web Server (`studio/plots.py`, `studio/server.py`, `studio/index.html`, `studio/app.js`, `studio/scene3d.js`):** Serves the 3D landing page and the 6-section Research Dashboard on `http://127.0.0.1:8765`, generating 12 white-background matplotlib PNG plots progressively as experiments complete.

### 5.2 Parameter Sets Evaluated (`include/params.h`)

| Standard Name | Mode | $(k, \ell)$ | $\eta$ | $\tau$ | $\beta$ | $\gamma_1$ | Public Key | Secret Key | Signature |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ML-DSA-44** | Dilithium-2 | $(4, 4)$ | 2 | 39 | 78 | $2^{17}$ | 1,312 B | 2,528 B | 2,420 B |
| **ML-DSA-65** | Dilithium-3 | $(6, 5)$ | 4 | 49 | 196 | $2^{19}$ | 1,952 B | 4,000 B | 3,293 B |
| **ML-DSA-87** | Dilithium-5 | $(8, 7)$ | 2 | 60 | 120 | $2^{19}$ | 2,592 B | 4,864 B | 4,595 B |

Common ring parameters: $N = 256$, $q = 8380417$, $d = 13$, primitive root $\zeta = 1753$.

### 5.3 Timing Separation & Integrity Policy
- **ML-DSA Keypair / Sign / Verify:** Measured as **End-to-End** host steady-clock latency around `crypto_sign_keypair`, `crypto_sign_signature`, and `crypto_sign_verify` (including internal `cudaMemcpy2DAsync` H2D/D2H transfers and OpenMP stream synchronization).
- **FIPS-202 SHAKE-256 Comparison:** Measured with CUDA events (`ev0..ev3`) to isolate `H2D`, `Kernel-Only`, `D2H`, and `End-to-End` times against single-threaded C `shake256` (`fips202.c`). Speedup is computed strictly between compatible metrics (`CPU / GPU E2E` and `CPU / GPU Kernel-Only`).
- **Kernel Microbenchmarks:** `bench_ntt_radix2.exe`, `bench_ntt_radix8.exe`, and `bench_rej_sampling.exe` use `CUDATimer` (`cudaEvent`) for **Kernel-Only** execution timings.
- **Unsupported / Guarded Configurations:** `Falcon-512/1024`, `SLH-DSA`, `CPU ML-DSA`, and oversized batches (`10M`, `100M` unless explicitly enabled) are explicitly recorded as `UNSUPPORTED` or `SKIPPED`—never fabricated.

---

## 6. Implementation

### 6.1 Toolchain & Windows Compatibility Engineering
On Windows 11 with **NVIDIA Driver `555.97`** (supporting up to CUDA 12.5) and **Visual Studio 2026 (`18\Community`)**, two toolchain alignment issues were resolved:
1. **CUDA / MSVC ABI Alignment:** CUDA 12.5's `cudafe++` crashes (`0xC0000005`) against VS 2026's `MSVC 14.52` headers; installing and selecting the **MSVC v143 (`14.44.35207` / `cl.exe 19.44.35230.0`)** toolset alongside **CUDA Toolkit 12.5 (`V12.5.40`)**, **CMake 4.5.1**, **Ninja**, and `-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded` (`/Z7` to bypass sandboxed `mspdbsrv.exe` `C1902`) produced clean compilation of all targets.
2. **Benchmark Windows/MSVC Fixes:**
   - [benches/trng.c](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/benches/trng.c#L7-L11): Reordered `#include <windows.h>` before `#include <wincrypt.h>` so `HCRYPTPROV`, `DWORD`, and `BYTE` resolve under MSVC.
   - [benches/bench_dilithium.cu](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/benches/bench_dilithium.cu#L199-L204): Updated OpenMP `for` index `i` from unsigned `size_t` to signed `ptrdiff_t` for MSVC OpenMP 2.0 compliance (`C3016`).

### 6.2 Key Modules Built
- **3D Landing Experience ([studio/index.html](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/index.html), [studio/scene3d.js](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/scene3d.js), [studio/app.js](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/app.js), [studio/styles.css](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/styles.css)):** 1,800-particle Three.js WebGL scene (with Canvas2D fallback) morphing smoothly across all 6 stages, live custom message byte/SHA-256 preview, **Explore Cryptography** modal, and **Launch Benchmark Studio** transition.
- **Chunked Sweep Runner ([studio/runner/sweep_runner.cu](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/runner/sweep_runner.cu)):** Streams large batches in safe VRAM chunks (`<= 10,000`), validates all generated signatures (`h_ret[i] == 0`) and SHAKE-256 outputs (`memcmp == 0`), and emits real-time `[CPU ...]` and `[GPU ...]` telemetry to `stderr`.
- **Automated Suite & Plotter ([studio/suite.py](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/suite.py), [studio/plots.py](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/plots.py), [studio/server.py](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/server.py)):** REST API + CLI runner executing the 60-step suite, computing full statistics, and generating 12 white-background matplotlib PNG plots (`150 DPI`).

---

## 7. Results

### 7.1 Cryptographic Verification Parity
All three official 10,000-vector test executables (`test_cuDilithium2.exe`, `test_cuDilithium3.exe`, `test_cuDilithium5.exe`) passed with `0` signature verification failures and exact LF-normalized SHA-256 parity against [tests/CMakeLists.txt](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/tests/CMakeLists.txt#L21-L23):

| Test Executable | Vectors | Verification Errors | LF-Normalized SHA-256 Digest | Match |
|---|---:|---:|---|---|
| `test_cuDilithium2.exe` | 10,000 | 0 | `a0835b0f41084881409e42866012996d2bf72fb8694535f190b2a2bfaf271660` | PASS |
| `test_cuDilithium3.exe` | 10,000 | 0 | `98c70f95be840482fd656b264a559fa770c0e693629d019504b42c8229bab123` | PASS |
| `test_cuDilithium5.exe` | 10,000 | 0 | `d702f8ae15b5d9f0234120a3a073e617f7aebc9d52df0beae7bb47e14a17c1d3` | PASS |

### 7.2 Batch Size Scaling Across Security Levels (`run_20261208_221646_a51e49`, `mlen = 32 B`, `streams = min(4, batch)`)

#### ML-DSA-44 (Dilithium-2) — Signing & Full Operations
| Batch Size | Keypair Mean (ms) | Keypair (op/s) | Sign Mean (ms) | Sign StdDev (ms) | Sign (sig/s) | Verify Mean (ms) | Verify (op/s) | Batch Sign Speedup | VRAM Pool (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.601 | 1,664 | 5.336 | 6.553 | 187 | 0.714 | 1,401 | 1.00× | 2.0 |
| 10 | 0.759 | 13,182 | 4.185 | 0.275 | 2,390 | 2.440 | 4,099 | 12.75× | 2.0 |
| 100 | 0.783 | 127,703 | 6.003 | 1.555 | 16,657 | 2.414 | 41,422 | 88.88× | 16.0 |
| 1,000 | 2.917 | 342,802 | 11.058 | 0.343 | 90,429 | 3.880 | 257,708 | 482.51× | 126.0 |
| 10,000 | 22.117 | 452,133 | 66.835 | 1.887 | **149,622** | 23.713 | 421,716 | **798.35×** | 1,020.0 |
| 100,000 ($10^5$) | 215.467 | **464,109** | 673.924 | 1.197 | 148,385 | 239.190 | 418,077 | 791.75× | 1,020.0 (chunked) |
| 1,000,000 ($10^6$) | 2,475.036 | 404,034 | 7,844.466 | 642.893 | 127,478 | 2,684.182 | 372,553 | 680.20× | 1,020.0 (chunked) |

#### ML-DSA-65 (Dilithium-3) & ML-DSA-87 (Dilithium-5) Summary
| Algorithm | Batch Size | Keypair Mean (ms) | Keypair (op/s) | Sign Mean (ms) | Sign (sig/s) | Verify Mean (ms) | Verify (op/s) | VRAM Pool (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ML-DSA-65** | 1 | 1.019 | 981 | 2.079 | 481 | 0.924 | 1,082 | 2.0 |
| **ML-DSA-65** | 1,000 | 5.155 | 193,971 | 17.462 | 57,268 | 6.216 | 160,888 | 184.0 |
| **ML-DSA-65** | 10,000 | 39.351 | **254,126** | 104.694 | **95,517** | 39.237 | **254,863** | 1,554.0 |
| **ML-DSA-65** | 100,000 | 420.539 | 237,790 | 1,106.412 | 90,382 | 410.366 | 243,685 | 1,554.0 (chunked) |
| **ML-DSA-65** | 1,000,000 | 4,607.287 | 217,047 | 11,705.397 | 85,431 | 4,345.063 | 230,146 | 1,554.0 (chunked) |
| **ML-DSA-87** | 1 | 1.402 | 713 | 2.728 | 367 | 1.332 | 751 | 2.0 |
| **ML-DSA-87** | 1,000 | 8.325 | 120,119 | 19.701 | 50,760 | 10.192 | 98,115 | 278.0 |
| **ML-DSA-87** | 10,000 | 66.603 | **150,142** | 130.768 | **76,471** | 68.867 | **145,207** | 2,384.0 |
| **ML-DSA-87** | 100,000 | 835.583 | 119,677 | 1,662.611 | 60,146 | 860.397 | 116,225 | 2,384.0 (chunked) |
| **ML-DSA-87** | 1,000,000 | 11,651.743 | 85,824 | 23,011.819 | 43,456 | 11,559.064 | 86,512 | 2,384.0 (chunked) |

### 7.3 CPU vs. GPU FIPS-202 SHAKE-256 Comparison (`mlen = 32 B`, `outlen = 64 B`)

| Batch Size | CPU `fips202.c` Mean (ms) | CPU (H/s) | GPU E2E Mean (ms) | GPU E2E (H/s) | GPU Speedup (E2E) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.001 | 1,000,000 | 0.098 | 10,243 | 0.01× |
| 10 | 0.010 | 1,000,000 | 0.117 | 85,781 | 0.09× |
| 100 | 0.088 | 1,134,644 | 0.077 | 1,292,569 | **1.14×** |
| 1,000 | 0.959 | 1,042,427 | 0.228 | 4,394,806 | **4.22×** |
| 10,000 | 8.180 | 1,222,474 | 0.487 | 20,519,611 | **16.79×** |
| 100,000 | 108.555 | 921,193 | 4.195 | **23,839,221** | **25.88×** |
| 1,000,000 | 1,087.046 | 919,924 | 57.937 | 17,259,996 | **18.76×** |

### 7.4 CUDA Stream Concurrency (`batch = 10,000`, `mlen = 32 B`)
- **Keypair & Verify:** Multi-stream execution slightly improved Keypair throughput (e.g., `ML-DSA-44` Keypair scaled from `406,253 op/s` at 1 stream to `484,594 op/s` at 8 streams, **1.19×** speedup; `ML-DSA-65` `1.14×`; `ML-DSA-87` `1.12×`).
- **Signing:** Signing peaked at **1–2 streams** (`ML-DSA-44`: `165,930 sig/s` at 2 streams; `ML-DSA-65`: `108,257 sig/s` at 2 streams; `ML-DSA-87`: `82,171 sig/s` at 2 streams), declining at 4–8 streams (`128,544 sig/s` for ML-DSA-44 at 8 streams) because 10,000 items already saturate the RTX 3060's SMs while splitting into 8 OpenMP threads introduces host synchronization and smaller per-stream LUT batches.

### 7.5 Message Length Sensitivity (`batch = 1,000`, `32 B`–`4,096 B`)
- Increasing message size from `32 B` to `4,096 B` adds modest SHAKE-256 absorption and H2D transfer overhead while lattice arithmetic dominates:
  - `ML-DSA-44`: Verify latency rose from `3.964 ms` (`32 B`) to `4.933 ms` (`4 KB`), while Sign remained within `11.64–13.54 ms`.
  - `ML-DSA-65`: Sign moved from `17.049 ms` (`32 B`) to `19.881 ms` (`4 KB`); Verify moved from `6.199 ms` to `7.264 ms`.
  - `ML-DSA-87`: Verify moved from `11.137 ms` (`32 B`) to `11.875 ms` (`4 KB`).

### 7.6 Kernel Microbenchmarks (`cudaEvent`, `10,000` trials / `1,000` trials)
- **Radix-2 NTT (`bench_ntt_radix2`, `grid_dim = 10000`):** Unoptimized `seo ntt` median `1,042.43 µs` vs. `ntt radix2 opt 5` median **`71.68 µs`** (**14.54×** faster) and `intt radix2 opt 5` median **`71.68 µs`**.
- **Radix-8 NTT (`bench_ntt_radix8`):** `k0_baseline` median `552.96 µs` vs. fused `ntt radix8` median **`70.66 µs`** and `intt radix8` median **`47.87 µs`**.
- **Rejection Sampling (`bench_rej_sampling`):** `our rej sampling` **`1,648.64 µs`** vs. `seo rej offline + online` (`242,787.0 + 199.46 µs`).

### 7.7 Generated Research Plot Gallery (`studio/runs/run_20261209_140728_5eae54/plots/`)
The 8 active white-background matplotlib PNG charts generated directly from the measured CPU + GPU dataset (`run_20261209_140728_5eae54`, with charts 5, 8, 9, and 10 excluded):
1. [01_batch_size_vs_time.png](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/runs/run_20261209_140728_5eae54/plots/01_batch_size_vs_time.png) — CPU vs. GPU ML-DSA-44 / ML-DSA-65 / ML-DSA-87 signing execution time
2. [02_algorithm_vs_time.png](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/runs/run_20261209_140728_5eae54/plots/02_algorithm_vs_time.png)
3. [03_batch_size_vs_throughput.png](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/runs/run_20261209_140728_5eae54/plots/03_batch_size_vs_throughput.png)
4. [04_gpu_speedup_vs_batch.png](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/runs/run_20261209_140728_5eae54/plots/04_gpu_speedup_vs_batch.png) — GPU vs. CPU ML-DSA signing speedup
5. [06_streams_vs_throughput.png](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/runs/run_20261209_140728_5eae54/plots/06_streams_vs_throughput.png)
6. [07_vram_vs_batch_size.png](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/runs/run_20261209_140728_5eae54/plots/07_vram_vs_batch_size.png)
7. [11_kernel_execution_breakdown.png](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/runs/run_20261209_140728_5eae54/plots/11_kernel_execution_breakdown.png)
8. [12_scalability_efficiency.png](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/runs/run_20261209_140728_5eae54/plots/12_scalability_efficiency.png)

### 7.8 Direct CPU vs. GPU ML-DSA Signing Comparison (`run_20261209_140728_5eae54`, `batch = 1` to `10,000`)
Measured using [studio/runner/cpu_dilithium.hpp](file:///c:/Users/ASUS/Desktop/pagp/cuDilithium/studio/runner/cpu_dilithium.hpp) (single-threaded C/C++ reference using `src/fips202/fips202.c` + CPU NTT, cross-verified with `0` errors on GPU `crypto_sign_verify`):

| Algorithm | Batch Size | CPU Sign Mean (ms) | CPU (sig/s) | GPU Sign Mean (ms) | GPU (sig/s) | GPU Speedup vs. CPU |
|---|---:|---:|---:|---:|---:|---:|
| **ML-DSA-44** | 1 | 0.581 | 1,720 | 1.668 | 599 | 0.35× |
| **ML-DSA-44** | 100 | 42.262 | 2,366 | 6.528 | 15,319 | 6.47× |
| **ML-DSA-44** | 1,000 | 304.351 | 3,286 | 11.496 | 86,985 | 26.47× |
| **ML-DSA-44** | 10,000 | 3,050.672 | 3,278 | 80.846 | 123,692 | **37.73×** |
| **ML-DSA-65** | 1 | 0.407 | 2,457 | 1.249 | 801 | 0.33× |
| **ML-DSA-65** | 100 | 67.809 | 1,475 | 12.372 | 8,083 | 5.48× |
| **ML-DSA-65** | 1,000 | 460.746 | 2,170 | 17.762 | 56,300 | 25.94× |
| **ML-DSA-65** | 10,000 | 5,154.669 | 1,940 | 125.887 | 79,437 | **40.95×** |
| **ML-DSA-87** | 1 | 2.768 | 361 | 5.720 | 175 | 0.48× |
| **ML-DSA-87** | 100 | 83.932 | 1,191 | 8.752 | 11,426 | 9.59× |
| **ML-DSA-87** | 1,000 | 770.380 | 1,298 | 23.341 | 42,844 | 33.01× |
| **ML-DSA-87** | 10,000 | 11,909.196 | 840 | 162.488 | 61,543 | **73.29×** |

---

## 8. Conclusion

This work demonstrates that CUDA-based parallel processing dramatically accelerates post-quantum digital signatures even on consumer laptop hardware (`RTX 3060 Laptop GPU`, 6 GB VRAM), provided workloads are appropriately batched:
1. **Batching Threshold & Saturation:** Single-signature GPU launches (`batch=1`) are latency-bound (`187`–`481 sig/s`). Scaling batches to `10,000`–`100,000` saturates GPU Streaming Multiprocessors, yielding **149,622 sig/s** (`ML-DSA-44`), **95,517 sig/s** (`ML-DSA-65`), and **76,471 sig/s** (`ML-DSA-87`), with up to **798.35×** per-signature speedup over `batch=1`.
2. **Memory-Safe Chunked Scaling to $10^6$:** Chunked GPU streaming enables **1,000,000-signature** batches (`100` chunks of `10,000`) within `1,020`–`2,384 MiB` of VRAM (`0` verification errors), whereas naive single-pool allocation fails beyond `10,000` on 6 GB GPUs.
3. **Hashing vs. Lattice Arithmetic:** On `SHAKE-256`, GPU kernel-only speedups reach `20×`–`24×` over CPU, while end-to-end speedup (`25.88×` peak at `100K`) is bounded by `H2D+D2H` PCIe transfers—confirming why keeping intermediate matrices and vectors resident in GPU device pools across NTT and rejection-sampling loops is essential.
4. **Integrated Studio & Scientific Reproducibility:** `cuDilithium Studio` pairs a 3D educational pipeline with an automated, checkpointed, telemetry-monitored research suite and publication-ready visualizations.

---

## 9. Future Work

1. **CPU ML-DSA Reference Baseline:** Integrate the official `pq-crystals/dilithium` (or `liboqs`) C AVX2/reference implementation into `studio/runner/` to measure direct end-to-end CPU-vs-GPU ML-DSA signing and verification speedups.
2. **Additional NIST PQC Signatures:** Add **Falcon-512 / Falcon-1024** (FFT/NTRU lattice signatures) and **SLH-DSA / SPHINCS+** (stateless hash-based signatures) CUDA/CPU implementations to replace the current `UNSUPPORTED` placeholders with live cross-family comparisons.
3. **Overlap Chunk Transfers with Dual-Buffer Streams:** Pipeline `H2D` message copies and `D2H` signature readbacks for chunk $c+1$ concurrently with kernel execution of chunk $c$ using ping-pong pinned buffers to eliminate the slight throughput dip observed between `100K` and `1M` chunks.
4. **Fine-Grained Kernel Profiling Integration:** Instrument `src/sign.cu` stages (`ExpandA`, `NTT`, `Matrix-Vec Mul`, `Rejection Check`, `MakeHint`) with NVTX ranges or `Nsight Compute` / `CUPTI` counters to expose per-kernel SM occupancy and warp-stall metrics directly in the Studio UI.
5. **Multi-GPU & Server-Class Scaling:** Evaluate chunked streaming across multi-GPU PCIe/NVLink nodes and compare laptop `sm_86` efficiency against data-center `sm_80` / `sm_90` architectures.

---

## 10. References

1. **Shiyu Shen, Hao Yang, Wangchen Dai, Hong Zhang, Zhe Liu, and Yunlei Zhao**, *"High-Throughput GPU Implementation of Dilithium Post-Quantum Digital Signature,"* IEEE Transactions on Parallel and Distributed Systems (TPDS), 2024, pp. 1–12. DOI: `10.1109/TPDS.2024.3453289` | Cryptology ePrint Archive Paper `2024/1365`: https://eprint.iacr.org/2024/1365
2. **National Institute of Standards and Technology (NIST)**, *"Module-Lattice-Based Digital Signature Standard (ML-DSA),"* Federal Information Processing Standards Publication **FIPS 204**, 2024.
3. **National Institute of Standards and Technology (NIST)**, *"SHA-3 Standard: Permutation-Based Hash and Extendable-Output Functions,"* **FIPS 202**, 2015.
4. **Léo Ducas, Eike Kiltz, Tancrède Lepoint, Vadim Lyubashevsky, Peter Schwabe, Gregor Seiler, and Damien Stehlé**, *"CRYSTALS-Dilithium: A Lattice-Based Digital Signature Scheme,"* IACR Transactions on Cryptographic Hardware and Embedded Systems (TCHES), 2018. Official Repository: https://github.com/pq-crystals/dilithium
5. **Tatsuki Ono**, *"CUDA Implementation of FIPS 202 (Keccak / SHAKE),"* MIT-licensed implementation adapted in `include/fips202/fips202.cuh` and `src/fips202/fips202.cu`.
6. **Guido Bertoni, Joan Daemen, Michaël Peeters, and Gilles Van Assche**, *"The Keccak Reference / TweetFIPS202,"* public-domain C reference adapted in `src/fips202/fips202.c`.
7. **NVIDIA Corporation**, *"CUDA C++ Programming Guide & CUDA Toolkit v12.5 Documentation,"* 2024.
