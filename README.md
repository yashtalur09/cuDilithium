# cuDilithium & cuDilithium Studio: High-Throughput GPU Implementation & Research Benchmarking Suite for Post-Quantum Dilithium

## Project Description

**cuDilithium** is a high-throughput CUDA implementation of **CRYSTALS-Dilithium (NIST ML-DSA)**, a lattice-based post-quantum digital signature scheme over the polynomial ring $R_q = \mathbb{Z}_{8380417}[X]/(X^{256}+1)$. It accelerates key generation, signing (with lookup-table batched rejection sampling), and signature verification across **Dilithium-2 (ML-DSA-44)**, **Dilithium-3 (ML-DSA-65)**, and **Dilithium-5 (ML-DSA-87)** using GPU-parallel Keccak-f[1600] (`FIPS-202`), radix-2 / radix-8 Number Theoretic Transforms (`NTT`), and multi-stream CUDA + OpenMP execution.

**cuDilithium Studio** (`studio/`) adds an interactive web-based visualization and automated scientific benchmarking environment built on top of the unmodified CUDA core:

1. **Interactive 3D Cryptographic Pipeline Landing Page (`studio/index.html`, `studio/scene3d.js`):**
   - Full-screen Three.js WebGL (with Canvas2D fallback) visualization illustrating all 6 stages of GPU-accelerated Dilithium signatures:
     1. **Message Input** — UTF-8 message and binary byte stream into pinned host buffers.
     2. **FIPS-202 Hashing** — SHAKE-256 / Keccak-f[1600] sponge deriving `μ` and `ρ'` (explicitly distinguished from signature generation).
     3. **Polynomial Transformation (NTT)** — 256-coefficient polynomials transformed via radix-2/radix-8 NTT butterflies ($\zeta = 1753 \bmod 8380417$).
     4. **GPU Parallel Processing** — Batched execution across CUDA blocks, warps, and streams with rejection sampling (`||z||_∞ < γ_1 - β`).
     5. **Signature Generation** — Convergence into the compressed post-quantum signature $\sigma = (\tilde{c}, z, h)$.
     6. **Verification** — Public-key lattice verification (`UseHint` & `H(μ || w'_1) == \tilde{c}`) ending in a verified state.
2. **Automated Research Benchmark Suite & Gallery (`studio/suite.py`, `studio/plots.py`, `studio/runner/sweep_runner.cu`):**
   - Evaluates **ML-DSA-44 / 65 / 87** across batch sizes (`1` to `100M` with automatic VRAM safety guards), message lengths (`32 B` to `4 KB`), CUDA streams (`1, 2, 4, 8`), apples-to-apples **CPU vs. GPU FIPS-202 SHAKE-256** (separated into H2D transfer, kernel-only `cudaEvent`, D2H transfer, and end-to-end timings), and `cudaEvent` kernel microbenchmarks (`bench_ntt_radix2`, `bench_ntt_radix8`, `bench_rej_sampling`).
   - Supports live telemetry monitoring, checkpoints, cancellation, resumption, run-to-run comparison, filterable/sortable results tables, auto-derived research findings, CSV/JSON exports, and **12 publication-style white-background matplotlib PNG charts** (`01_*.png`–`12_*.png`) in a click-to-zoom gallery.
   - Missing/unsupported algorithms (`Falcon`, `SLH-DSA`, `CPU ML-DSA`) and oversized VRAM batches are explicitly labeled rather than fabricated.

---

## Project Structure

```text
cuDilithium/
├── include/               # CUDA & C headers (params.h, api.cuh, ntt.cuh, fips202/, etc.)
├── src/                   # Core CUDA implementation (keypair.cu, sign.cu, verify.cu, ntt.cu, fips202/)
├── tests/                 # Official 10,000-vector verification tests (test_vectors.cu, prng.c)
├── benches/               # Standalone Dilithium, NTT, and rejection-sampling benchmarks
├── results/               # Baseline CSV datasets & analysis notebooks
├── studio/                # cuDilithium Studio (Zero-build web UI + Python backend + sweep runner)
│   ├── index.html         # 3D animated landing page + 6-section Research Benchmark Dashboard
│   ├── styles.css         # Futuristic dark landing theme & research gallery/table styles
│   ├── scene3d.js         # Three.js 3D cryptographic stage visualizer (with Canvas2D fallback)
│   ├── app.js             # Pipeline playback, interactive telemetry, & dashboard controller
│   ├── server.py          # Local HTTP server & allowlisted REST API (http://127.0.0.1:8765)
│   ├── suite.py           # Automated experiment runner, stats engine, checkpoints & findings
│   ├── plots.py           # Matplotlib white-background scientific PNG plot generator (12 charts)
│   ├── runner/
│   │   └── sweep_runner.cu# Configurable CUDA + CPU-SHAKE256 sweep binary
│   └── runs/              # Saved experiment checkpoints, raw CSVs, JSON results & PNG charts
└── CMakeLists.txt         # Top-level CMake build configuration
```

---

## Prerequisites

### Hardware
- **CPU:** Intel/AMD CPU with 8 performance cores or higher (recommended)
- **GPU:** NVIDIA GPU with compute capability **7.0 or higher** (e.g., RTX 3060 / `sm_86`, A100 / `sm_80`)

### Software & Libraries
- **CUDA Toolkit:** **11.0 or higher** (Note: on Windows, match your CUDA Toolkit version to your NVIDIA driver, e.g., **CUDA 12.5** for Driver `555.97`)
- **CMake:** **3.20 or higher**
- **C/C++ Compiler & Build Tool:**
  - **Linux / WSL2:** GCC/G++ 11 or higher, OpenMP, `sh`, `sha256sum`
  - **Windows:** Visual Studio 2022 / 2026 with **Desktop development with C++** and **MSVC v143 (`14.44`)** (recommended for CUDA 12.x compatibility), Ninja, and OpenMP
- **Python (for cuDilithium Studio):** Python **3.10+** (3.12 tested) with:
  ```bash
  pip install matplotlib numpy
  ```

---

## Setup & Building

### Option 1: Linux / WSL2

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80-real
cmake --build build -j
```

*(Replace `80-real` with your GPU architecture, e.g., `86-real` for RTX 3060.)*

### Option 2: Windows (Visual Studio + Ninja + CUDA 12.5)

Open **PowerShell** in the repository root and configure/build using the MSVC v143 toolset (`14.44`) and CUDA 12.5:

```powershell
cmd.exe /c 'set "PATH=C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin;%PATH%" && set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5" && call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DCMAKE_POLICY_DEFAULT_CMP0141=NEW -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded -DCMAKE_CUDA_ARCHITECTURES=86-real -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.5/bin/nvcc.exe" -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler" && cmake --build build -j'
```

Next, compile the configurable **cuDilithium Studio** sweep binaries (`studio_sweep2.exe`, `studio_sweep3.exe`, `studio_sweep5.exe`) against the built libraries:

```powershell
cmd.exe /c 'set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin;%PATH%" && set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5" && call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 && nvcc -O2 -allow-unsupported-compiler -std=c++17 -rdc=true -arch=sm_86 -Xcompiler /openmp -Xcompiler /MD -DDILITHIUM_MODE=2 -Iinclude studio\runner\sweep_runner.cu benches\trng.c build\lib\cuDilithium2.lib build\lib\fips202.lib -ladvapi32 -o build\bin\studio_sweep2.exe && nvcc -O2 -allow-unsupported-compiler -std=c++17 -rdc=true -arch=sm_86 -Xcompiler /openmp -Xcompiler /MD -DDILITHIUM_MODE=3 -Iinclude studio\runner\sweep_runner.cu benches\trng.c build\lib\cuDilithium3.lib build\lib\fips202.lib -ladvapi32 -o build\bin\studio_sweep3.exe && nvcc -O2 -allow-unsupported-compiler -std=c++17 -rdc=true -arch=sm_86 -Xcompiler /openmp -Xcompiler /MD -DDILITHIUM_MODE=5 -Iinclude studio\runner\sweep_runner.cu benches\trng.c build\lib\cuDilithium5.lib build\lib\fips202.lib -ladvapi32 -o build\bin\studio_sweep5.exe'
```

---

## How to Start & Run

### 1. Start cuDilithium Studio (Web UI + Automated Benchmark Suite)

From the repository root, start the local Python server:

```powershell
python studio/server.py
```

Then open your browser to:

**`http://127.0.0.1:8765`**

*(Optional: set `CUDILITHIUM_STUDIO_PORT=9000` before starting if port `8765` is in use.)*

Inside the Studio:
- Watch or step through the **6-stage 3D Dilithium cryptography pipeline** on the landing page, test your own custom message `m`, or click **Explore Cryptography** for parameter and kernel details.
- Click **Launch Benchmark Studio** to:
  - Run selected experiment groups or the full automated suite with live telemetry & checkpoint/cancel/resume controls.
  - Browse the **12 white-background research PNG charts** (click any chart to zoom or download).
  - Filter/sort the **Detailed Results** table, compare saved runs, inspect auto-derived **Research Findings**, and export `summary.csv`, `raw_trials.csv`, or `results.json`.

### 2. Run CLI Tests & Benchmarks Directly

**Windows (`build\bin\`):**
```powershell
cd build
.\bin\test_cuDilithium2.exe
.\bin\test_cuDilithium3.exe
.\bin\test_cuDilithium5.exe

.\bin\bench_cuDilithium2.exe
.\bin\bench_cuDilithium3.exe
.\bin\bench_cuDilithium5.exe
.\bin\bench_ntt_radix2.exe
.\bin\bench_ntt_radix8.exe
.\bin\bench_rej_sampling.exe
```

**Linux / WSL2 (`./build/bin/`):**
```bash
./build/bin/test_cuDilithium2
./build/bin/test_cuDilithium3
./build/bin/test_cuDilithium5

./build/bin/bench_cuDilithium2
./build/bin/bench_cuDilithium3
./build/bin/bench_cuDilithium5
```

Expected LF-normalized SHA-256 digests for `tvecs2`, `tvecs3`, and `tvecs5`:
- `tvecs2`: `a0835b0f41084881409e42866012996d2bf72fb8694535f190b2a2bfaf271660`
- `tvecs3`: `98c70f95be840482fd656b264a559fa770c0e693629d019504b42c8229bab123`
- `tvecs5`: `d702f8ae15b5d9f0234120a3a073e617f7aebc9d52df0beae7bb47e14a17c1d3`

---

## Citation

If you use this code in your research, please cite the following paper:

Early access version: https://ieeexplore.ieee.org/document/10663956

```bibtex
@ARTICLE{10663956,
  author={Shen, Shiyu and Yang, Hao and Dai, Wangchen and Zhang, Hong and Liu, Zhe and Zhao, Yunlei},
  journal={IEEE Transactions on Parallel and Distributed Systems}, 
  title={High-Throughput GPU Implementation of Dilithium Post-Quantum Digital Signature}, 
  year={2024},
  volume={},
  number={},
  pages={1-12},
  keywords={Graphics processing units;Task analysis;Throughput;Digital signatures;Security;Streams;Parallel processing;Digital signature;GPU;parallel processing;post-quantum cryptography;Dilithium},
  doi={10.1109/TPDS.2024.3453289}}
```

Since the paper is in process of publication with IEEE, please refer to IACR ePrint Archive version as latest version: https://eprint.iacr.org/2024/1365

```bibtex
@misc{cryptoeprint:2024/1365,
      author = {Shiyu Shen and Hao Yang and Wangchen Dai and Hong Zhang and Zhe Liu and Yunlei Zhao},
      title = {High-Throughput {GPU} Implementation of Dilithium Post-Quantum Digital Signature},
      howpublished = {Cryptology {ePrint} Archive, Paper 2024/1365},
      year = {2024},
      url = {https://eprint.iacr.org/2024/1365}
}
```

## License

This project (cuDilithium) is released under GPLv3 license. See [COPYING](COPYING) for more information.

Some header files contain the modified code from [Dilithium official repository](https://github.com/pq-crystals/dilithium). These codes are released under Apache 2.0 License. See [Apache 2.0 License](./include/APACHE_LICENSE) for more information.

The CUDA implementation of FIPS202 is released under MIT license. See [MIT License](src/fips202/MIT_LICENSE) for more information.

The FIPS202 reference implementation and the random number generator is released under CC0 license. See [CC0 License](src/fips202/CC0_LICENSE) for more information.
