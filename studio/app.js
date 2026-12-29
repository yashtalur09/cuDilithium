import { CryptoScene } from "/scene3d.js";

const DILITHIUM_MODES = {
    2: { name: "Dilithium-2", k: 4, l: 4, gamma1: "2^17", beta: 78, pk: 1312, sk: 2528, sig: 2420, zBytes: 2304, hBytes: 84 },
    3: { name: "Dilithium-3", k: 6, l: 5, gamma1: "2^19", beta: 196, pk: 1952, sk: 4000, sig: 3293, zBytes: 3200, hBytes: 61 },
    5: { name: "Dilithium-5", k: 8, l: 7, gamma1: "2^19", beta: 120, pk: 2592, sk: 4864, sig: 4595, zBytes: 4480, hBytes: 83 },
};

const STAGES = [
    {
        badge: "STAGE 01 / 06 · INPUT STREAM",
        distinction: "Step 1: Raw message m enters the signing pipeline",
        title: "Message Input Stream",
        desc: "Your message m enters the GPU host buffer as raw UTF-8 characters and binary bytes. In cuDilithium, thousands of messages are packed into pinned host memory (cudaMallocHost) for zero-copy streaming.",
        math: `<span class="math-accent">m</span> &isin; {0, 1}<sup>8&middot;L</sup> &nbsp;&rarr;&nbsp; Host Pinned Buffer &rarr; <span class="math-purple">H(tr || m)</span> preparation`,
    },
    {
        badge: "STAGE 02 / 06 · FIPS-202 HASHING",
        distinction: "Hashing prepares seeds & μ only — NOT the signature",
        title: "Keccak-f[1600] / SHAKE-256 Sponge",
        desc: "FIPS-202 Keccak kernels absorb message m and public-key hash tr to squeeze the 64-byte message representative μ and nonce seed ρ'. Hashing alone cannot prove identity without lattice secret s₁.",
        math: `<span class="math-accent">&mu;</span> = CRH(tr || m) &isin; {0,1}<sup>512</sup>, &nbsp; <span class="math-purple">&rho;'</span> = CRH(K || &mu;), &nbsp; <span class="math-accent">A</span> = ExpandA(&rho;)`,
    },
    {
        badge: "STAGE 03 / 06 · POLYNOMIAL NTT",
        distinction: "Step 3: Algebraic ring arithmetic over Z_q[X]/(X^256+1)",
        title: "Number Theoretic Transform (NTT)",
        desc: "Each 256-coefficient polynomial in matrix A and masking vector y is transformed via radix-2 / radix-8 NTT butterflies using primitive root ζ = 1753 mod q (q = 8,380,417), turning O(N²) convolution into O(N) pointwise products.",
        math: `<span class="math-accent">y&#770;</span> = NTT(y) &isin; R<sub>q</sub><sup>&ell;</sup>, &nbsp; <span class="math-purple">w</span> = INTT(A&#770; &middot; y&#770;) mod 8380417`,
    },
    {
        badge: "STAGE 04 / 06 · GPU PARALLEL PROCESSING",
        distinction: "Step 4: Massive CUDA thread & block parallelism + rejection sampling",
        title: "CUDA Threads, Blocks & Rejection Sampling",
        desc: "10,000 signing tasks run concurrently across GPU Streaming Multiprocessors and CUDA streams. Each thread group evaluates z = y + c·s₁ and checks norm bounds ||z||∞ < γ₁ − β so zero secret key information leaks.",
        math: `<span class="math-accent">z</span> = y + c&middot;s<sub>1</sub>, &nbsp; <span class="math-purple">check</span> ||z||<sub>&infin;</sub> &lt; &gamma;<sub>1</sub> &minus; &beta; &nbsp;&amp;&nbsp; ||r<sub>0</sub>||<sub>&infin;</sub> &lt; &gamma;<sub>2</sub> &minus; &beta;`,
    },
    {
        badge: "STAGE 05 / 06 · SIGNATURE GENERATION",
        distinction: "Step 5: Lattice vectors & hints converge into σ = (c̃, z, h)",
        title: "Post-Quantum Signature Convergence",
        desc: "Accepted polynomial vectors z, challenge hash c̃ = H(μ || w₁), and compressed carry hints h = MakeHint(−c·t₀, w − c·s₂ + c·t₀) are packed into the compact post-quantum signature σ.",
        math: `<span class="math-accent">&sigma;</span> = ( <span class="math-purple">c&#771;</span> [32 B], &nbsp; <span class="math-accent">z</span> [packed], &nbsp; <span class="math-purple">h</span> [MakeHint] )`,
    },
    {
        badge: "STAGE 06 / 06 · VERIFICATION",
        distinction: "Step 6: Public key pk = (ρ, t₁) & message m confirm authenticity",
        title: "Public-Key Lattice Verification",
        desc: "Using only public key pk = (ρ, t₁) and message m, the GPU recomputes w'₁ = UseHint(h, A·z − c·t₁·2¹³) in the NTT domain and verifies H(μ || w'₁) == c̃ and ||z||∞ < γ₁ − β.",
        math: `<span class="math-accent">w'<sub>1</sub></span> = UseHint(h, A&#770;&middot;z&#770; &minus; c&#770;&middot;t&#770;<sub>1</sub>&middot;2<sup>13</sup>) &nbsp;&rArr;&nbsp; <span class="math-purple">H(&mu; || w'<sub>1</sub>) == c&#771;</span> &#10003;`,
    },
];

const state = {
    mode: 2,
    stage: 0,
    playing: true,
    completedOnce: false,
    message: "Post-Quantum CUDA Dilithium",
    digestHex: "8f3c2a91e40b7d55c1824a90fe3b61d2a794c015e823b49d7105ca883e9f14b2",
    timerId: null,
};

const el = (id) => document.getElementById(id);

function initBinaryBackdrop() {
    const container = el("binary-rain");
    const samples = [
        "01010011 01001000 01000001 01001011 01000101 00110010 00110101 00110110",
        "NTT(y) mod 8380417  |  omega=1753  |  R_q = Z_q[X]/(X^256+1)",
        "11010010 00111101 10100110 01011001  ||z||_inf < gamma1 - beta",
        "cudaStream[0..9]  |  exec_threshold=2048  |  MakeHint(h)",
        "00101101 11100011 01110100 10001010  sigma=(c_tilde, z, h)",
    ];
    for (let i = 0; i < 9; i++) {
        const div = document.createElement("div");
        div.className = "binary-lane";
        div.style.top = `${8 + i * 10.5}%`;
        div.style.animationDuration = `${22 + (i % 4) * 7}s`;
        div.style.animationDelay = `${-i * 3.1}s`;
        div.textContent = samples[i % samples.length];
        container.appendChild(div);
    }
}

async function updateMessageDigest(msg) {
    state.message = msg || " ";
    try {
        if (window.crypto?.subtle) {
            const bytes = new TextEncoder().encode(state.message);
            const buf = await window.crypto.subtle.digest("SHA-256", bytes);
            state.digestHex = Array.from(new Uint8Array(buf))
                .map((b) => b.toString(16).padStart(2, "0"))
                .join("");
        } else {
            state.digestHex = fallbackHex(state.message);
        }
    } catch {
        state.digestHex = fallbackHex(state.message);
    }
    renderStageVisualizer();
}

function fallbackHex(text) {
    let h = 0x811c9dc5;
    let out = "";
    for (let k = 0; k < 32; k++) {
        const ch = text.charCodeAt(k % Math.max(text.length, 1)) || 65;
        h ^= ch + k * 31;
        h = Math.imul(h, 0x01000193) >>> 0;
        out += (h & 0xff).toString(16).padStart(2, "0");
    }
    return out;
}

function renderStageVisualizer() {
    const vis = el("stage-visualizer");
    const mSpec = DILITHIUM_MODES[state.mode];
    const msg = state.message;
    const hex = state.digestHex;

    if (state.stage === 0) {
        const chars = Array.from(msg).slice(0, 12);
        const chips = chars
            .map((ch, idx) => {
                const code = ch.charCodeAt(0);
                const bits = code.toString(2).padStart(8, "0");
                const disp = ch === " " ? "SPC" : ch;
                return `<div class="byte-chip" style="animation-delay:${idx * 0.04}s">
                    <span class="char">${escapeHtml(disp)}</span>
                    <span class="bits">${bits}</span>
                </div>`;
            })
            .join("");
        vis.innerHTML = `
            <div class="vis-header">
                <span>Host Byte Stream (${new TextEncoder().encode(msg).length} bytes)</span>
                <span>0x${hex.slice(0, 12)}...</span>
            </div>
            <div class="byte-grid">${chips}</div>
        `;
    } else if (state.stage === 1) {
        const cells = Array.from({ length: 25 }, (_, i) => {
            const delay = ((i % 5) * 0.14 + Math.floor(i / 5) * 0.12).toFixed(2);
            return `<div class="sponge-cell" style="animation-delay:${delay}s"></div>`;
        }).join("");
        vis.innerHTML = `
            <div class="vis-header">
                <span>FIPS-202 Keccak-f[1600] Sponge</span>
                <span>Seeds Only &ne; Signature</span>
            </div>
            <div class="sponge-flow">
                <div class="sponge-box">
                    <strong style="color:#38bdf8">Absorb</strong><br/>
                    tr || "${escapeHtml(msg.slice(0, 14))}"
                </div>
                <div class="flow-arrow">&rarr;</div>
                <div class="sponge-box">
                    <strong style="color:#d8b4fe">5&times;5 State (1600b)</strong>
                    <div class="sponge-matrix">${cells}</div>
                </div>
                <div class="flow-arrow">&rarr;</div>
                <div class="sponge-box">
                    <strong style="color:#22d3ee">Squeeze</strong><br/>
                    &mu;: ${hex.slice(0, 12)}&hellip;<br/>
                    &rho;': ${hex.slice(24, 36)}&hellip;
                </div>
            </div>
        `;
    } else if (state.stage === 2) {
        const bars = Array.from({ length: 32 }, (_, i) => {
            const seedByte = parseInt(hex.slice((i * 2) % hex.length, ((i * 2) % hex.length) + 2), 16) || 90;
            const hPct = 22 + ((seedByte + i * 19) % 74);
            return `<div class="ntt-bar" style="height:${hPct}%; animation-delay:${(i * 0.05).toFixed(2)}s"></div>`;
        }).join("");
        vis.innerHTML = `
            <div class="vis-header">
                <span>Polynomial Ring R<sub>q</sub> (256 Coeffs)</span>
                <span>&zeta; = 1753 mod 8380417</span>
            </div>
            <div class="ntt-bars">${bars}</div>
            <div class="ntt-coeffs-row">
                <span>Domain: Coeff &rarr; NTT (Radix-2 / Radix-8)</span>
                <span>Matrix A: ${mSpec.k}&times;${mSpec.l} polynomials</span>
            </div>
        `;
    } else if (state.stage === 3) {
        const sms = Array.from({ length: 8 }, (_, sm) => {
            const threads = Array.from({ length: 16 }, (_, t) => {
                const d = ((sm * 0.13 + t * 0.04) % 1.1).toFixed(2);
                return `<div class="cuda-thread" style="animation-delay:${d}s"></div>`;
            }).join("");
            return `<div class="cuda-sm-box">
                <div class="cuda-sm-label"><span>SM ${sm}</span><span>Warp</span></div>
                <div class="cuda-threads">${threads}</div>
            </div>`;
        }).join("");
        vis.innerHTML = `
            <div class="vis-header">
                <span>CUDA Parallel Grid (10,000 Tasks / 10 Streams)</span>
                <span>||z||<sub>&infin;</sub> &lt; ${mSpec.gamma1} &minus; ${mSpec.beta}</span>
            </div>
            <div class="cuda-grid-vis">${sms}</div>
            <div class="ntt-coeffs-row">
                <span>Rejection Sampling Active (exec_threshold = 2048)</span>
                <span>k=${mSpec.k}, &ell;=${mSpec.l}</span>
            </div>
        `;
    } else if (state.stage === 4) {
        vis.innerHTML = `
            <div class="vis-header">
                <span>Converged ${mSpec.name} Signature &sigma;</span>
                <span>Total: ${mSpec.sig.toLocaleString()} Bytes</span>
            </div>
            <div class="sig-tuple">
                <div class="sig-part">
                    <h4>c&#771; (Challenge)</h4>
                    <div class="hex">${hex.slice(0, 32)}&hellip;</div>
                    <span class="size-tag">32 Bytes</span>
                </div>
                <div class="sig-part">
                    <h4>z (Response)</h4>
                    <div class="hex">y + c&middot;s<sub>1</sub> &isin; R<sub>q</sub><sup>${mSpec.l}</sup></div>
                    <span class="size-tag">${mSpec.zBytes.toLocaleString()} Bytes</span>
                </div>
                <div class="sig-part">
                    <h4>h (Hint)</h4>
                    <div class="hex">MakeHint(&minus;c&middot;t<sub>0</sub>, w)</div>
                    <span class="size-tag">${mSpec.hBytes} Bytes</span>
                </div>
            </div>
        `;
    } else {
        vis.innerHTML = `
            <div class="vis-header">
                <span>Verification Against Public Key &amp; Message</span>
                <span>pk = ${mSpec.pk.toLocaleString()} B</span>
            </div>
            <div class="verify-panel">
                <div class="verify-inputs">
                    <div class="verify-chip"><strong style="color:#38bdf8">Message m</strong><br/>${escapeHtml(msg.slice(0, 14))}</div>
                    <div class="verify-chip"><strong style="color:#d8b4fe">Public Key pk</strong><br/>(&rho;, t<sub>1</sub>)</div>
                    <div class="verify-chip"><strong style="color:#22d3ee">Signature &sigma;</strong><br/>(c&#771;, z, h)</div>
                </div>
                <div class="verify-result-banner">
                    <div>
                        <div style="font-size:0.72rem;color:#a7f3d0">H(&mu; || UseHint(h, A&middot;z &minus; c&middot;t<sub>1</sub>&middot;2<sup>13</sup>)) == c&#771;</div>
                        <div style="font-size:0.72rem;color:#a7f3d0;margin-top:2px">Norm bound ||z||<sub>&infin;</sub> &lt; ${mSpec.gamma1} &minus; ${mSpec.beta} satisfied</div>
                    </div>
                    <div class="verify-status-big">&#10003; VERIFIED</div>
                </div>
            </div>
        `;
    }
}

function escapeHtml(str) {
    return str.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function setStage(idx, scene, fromUser = false) {
    state.stage = Math.max(0, Math.min(STAGES.length - 1, idx));
    const st = STAGES[state.stage];

    el("stage-badge").textContent = st.badge;
    el("stage-distinction").textContent = st.distinction;
    el("stage-title").textContent = st.title;
    el("stage-desc").textContent = st.desc;
    el("stage-math").innerHTML = st.math;
    el("pipeline-progress-fill").style.width = `${((state.stage + 1) / STAGES.length) * 100}%`;

    document.querySelectorAll(".rail-node").forEach((btn) => {
        const s = Number(btn.dataset.stage);
        btn.classList.toggle("is-active", s === state.stage);
        btn.classList.toggle("is-done", s < state.stage || (state.stage === 5 && s === 5));
    });

    el("central-hud").classList.toggle("is-verified", state.stage === 5);

    if (state.stage === 5) {
        state.completedOnce = true;
        el("completion-banner").hidden = false;
        el("btn-launch-studio").classList.add("is-highlighted");
        if (!fromUser && state.playing) {
            // Pause gently at Verification so user can inspect the verified state & enter dashboard
            setPlaying(false);
        }
    }

    renderStageVisualizer();
    if (scene) scene.setStage(state.stage);
}

function setPlaying(play) {
    state.playing = play;
    el("btn-play-pause").innerHTML = play ? "&#10074;&#10074;" : "&#9654;";
    if (state.timerId) {
        clearInterval(state.timerId);
        state.timerId = null;
    }
    if (play) {
        state.timerId = setInterval(() => {
            if (state.stage < STAGES.length - 1) {
                setStage(state.stage + 1, window.__cryptoScene, false);
            } else {
                setPlaying(false);
            }
        }, 4200);
    }
}

function updateModeTelemetry() {
    const m = DILITHIUM_MODES[state.mode];
    el("mode-telemetry").innerHTML =
        `q = 8380417 &middot; N = 256 &middot; (k, &ell;) = (${m.k}, ${m.l}) &middot; |&sigma;| = ${m.sig.toLocaleString()} B`;
    renderStageVisualizer();
}

function showDashboard(show) {
    el("landing-view").hidden = show;
    el("dashboard-view").hidden = !show;
    if (show) {
        setPlaying(false);
        loadRunsList();
    }
}

/* ============================================================
   RESEARCH BENCHMARK STUDIO DASHBOARD CONTROLLER
   ============================================================ */
const dashState = {
    runs: [],
    currentRunId: null,
    currentRunData: null,
    compareRunData: null,
    sortCol: "batch",
    sortAsc: true,
    pollTimer: null,
};

async function refreshStatus() {
    try {
        const res = await fetch("/api/status");
        const data = await res.json();
        const gpu = data.gpu || {};
        const label = gpu.available
            ? `${gpu.name} · Driver ${gpu.driver} · sm_${(gpu.compute_cap || "").replace(".", "")}`
            : "Local GPU Runner Connected";
        el("landing-gpu-label").textContent = label;
        el("dash-gpu-summary").textContent = gpu.available
            ? `${gpu.name} (${gpu.mem_total_mib || 6144} MiB VRAM · Driver ${gpu.driver} · CC ${gpu.compute_cap})`
            : "NVIDIA GPU metadata unavailable";
    } catch {
        el("landing-gpu-label").textContent = "Preview Mode (Start studio/server.py for live GPU)";
        el("dash-gpu-summary").textContent = "Server offline — start python studio/server.py to run benchmarks.";
    }
}

async function loadRunsList(selectRunId = null) {
    try {
        const res = await fetch("/api/suite/runs");
        const data = await res.json();
        dashState.runs = data.runs || [];

        const sel = el("run-selector");
        const cmp = el("compare-selector");
        sel.innerHTML = "";
        cmp.innerHTML = `<option value="">Compare run (none)</option>`;

        for (const r of dashState.runs) {
            const opt = document.createElement("option");
            opt.value = r.run_id;
            opt.textContent = `${r.run_id} (${r.status}, ${r.completed}/${r.total})`;
            sel.appendChild(opt);

            const copt = document.createElement("option");
            copt.value = r.run_id;
            copt.textContent = `${r.run_id} (${r.status})`;
            cmp.appendChild(copt);
        }

        const targetId = selectRunId || dashState.currentRunId || (dashState.runs[0] && dashState.runs[0].run_id);
        if (targetId) {
            sel.value = targetId;
            await loadRunDetail(targetId);
        }
    } catch (err) {
        el("suite-logs").textContent = `Could not load runs: ${err.message}`;
    }
}

async function loadRunDetail(runId) {
    if (!runId) return;
    dashState.currentRunId = runId;
    try {
        const res = await fetch(`/api/suite/run/${encodeURIComponent(runId)}`);
        const data = await res.json();
        if (!data.ok) return;
        dashState.currentRunData = data.run;
        renderRunDetail();
    } catch (err) {
        console.error(err);
    }
}

function renderRunDetail() {
    const run = dashState.currentRunData;
    if (!run) return;
    const rows = run.rows || [];
    const meta = run.metadata || {};

    // Update Summary KPIs
    const okCount = rows.filter((r) => r.status === "SUCCESS").length;
    const skipCount = rows.filter((r) => r.status.includes("SKIPPED") || r.status === "UNSUPPORTED").length;
    const failCount = rows.filter((r) => r.status === "FAILED" || r.status === "VERIFY_ERROR").length;
    el("kpi-total").textContent = rows.length;
    el("kpi-ok").textContent = okCount;
    el("kpi-skip").textContent = skipCount;
    el("kpi-fail").textContent = failCount;

    const resumable = run.status === "cancelled" || run.status === "failed";
    el("btn-suite-resume").disabled = !resumable;

    // Metadata box
    const g = meta.gpu || {};
    el("metadata-box").innerHTML =
        `<strong>Run:</strong> ${escapeHtml(dashState.currentRunId || "-")} &nbsp;|&nbsp; ` +
        `<strong>GPU:</strong> ${escapeHtml(g.name || "-")} (Driver ${escapeHtml(g.driver || "-")}, CC ${escapeHtml(g.compute_cap || "-")}, ${g.mem_total_mib || "-"} MiB) &nbsp;|&nbsp; ` +
        `<strong>CPU:</strong> ${escapeHtml(meta.cpu || "-")} (${meta.cpu_cores || "-"} threads) &nbsp;|&nbsp; ` +
        `<strong>CUDA:</strong> ${escapeHtml(meta.nvcc || "-")}`;

    // Export links
    const rid = encodeURIComponent(dashState.currentRunId);
    el("exp-summary-csv").href = `/api/suite/run/${rid}/export/summary.csv`;
    el("exp-raw-csv").href = `/api/suite/run/${rid}/export/raw_trials.csv`;
    el("exp-results-json").href = `/api/suite/run/${rid}/export/results.json`;

    // Plot gallery
    renderPlotGallery(dashState.currentRunId, run.plots || []);

    // Filters & Table
    populateTableFilters(rows);
    renderResultsTable(rows);

    // Findings
    const fl = el("findings-list");
    fl.innerHTML = (run.findings || []).map((f) => `<li>${escapeHtml(f)}</li>`).join("");

    // Comparison
    renderComparison();
}

function renderPlotGallery(runId, plots) {
    const grid = el("plot-gallery-grid");
    el("gallery-count-tag").textContent = `${plots.length} charts`;
    if (!plots.length) {
        grid.innerHTML = `<div class="chart-empty">No generated PNG plots yet.</div>`;
        return;
    }
    const ts = Date.now();
    grid.innerHTML = plots
        .map((fname) => {
            const url = `/api/suite/run/${encodeURIComponent(runId)}/plots/${encodeURIComponent(fname)}?t=${ts}`;
            return `<div class="plot-card" data-url="${url}" data-name="${escapeHtml(fname)}">
                <div class="plot-card-label">${escapeHtml(fname)} (click to zoom)</div>
                <img src="${url}" alt="${escapeHtml(fname)}" loading="lazy" />
            </div>`;
        })
        .join("");

    grid.querySelectorAll(".plot-card").forEach((card) => {
        card.addEventListener("click", () => openLightbox(card.dataset.name, card.dataset.url));
    });
}

function openLightbox(name, url) {
    el("lightbox-title").textContent = name;
    el("lightbox-img").src = url;
    el("lightbox-download").href = url;
    el("lightbox-download").download = name;
    el("plot-lightbox").hidden = false;
}

function populateTableFilters(rows) {
    const setOpts = (selId, label, vals) => {
        const s = el(selId);
        const cur = s.value;
        s.innerHTML = `<option value="">${label}</option>`;
        Array.from(new Set(vals.filter((v) => v !== null && v !== undefined && v !== "")))
            .sort((a, b) => (typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b))))
            .forEach((v) => {
                const o = document.createElement("option");
                o.value = String(v);
                o.textContent = String(v);
                s.appendChild(o);
            });
        s.value = cur;
    };
    setOpts("flt-algo", "All Algorithms", rows.map((r) => r.algorithm));
    setOpts("flt-backend", "All Backends", rows.map((r) => r.backend));
    setOpts("flt-group", "All Experiment Types", rows.map((r) => r.group));
    setOpts("flt-batch", "All Batch Sizes", rows.map((r) => r.batch));
}

function renderResultsTable(rows) {
    const fAlgo = el("flt-algo").value;
    const fBack = el("flt-backend").value;
    const fGrp = el("flt-group").value;
    const fBatch = el("flt-batch").value;

    let filtered = rows.filter((r) => {
        if (fAlgo && r.algorithm !== fAlgo) return false;
        if (fBack && r.backend !== fBack) return false;
        if (fGrp && r.group !== fGrp) return false;
        if (fBatch && String(r.batch) !== fBatch) return false;
        return true;
    });

    const col = dashState.sortCol;
    const dir = dashState.sortAsc ? 1 : -1;
    filtered.sort((a, b) => {
        const va = a[col];
        const vb = b[col];
        if (va == null && vb == null) return 0;
        if (va == null) return 1;
        if (vb == null) return -1;
        if (typeof va === "number" && typeof vb === "number") return (va - vb) * dir;
        return String(va).localeCompare(String(vb)) * dir;
    });

    const fmtMs = (us) => (us == null ? "-" : (us / 1000).toFixed(3));
    const fmtNum = (v, d = 1) => (v == null ? "-" : Number(v).toLocaleString(undefined, { maximumFractionDigits: d }));

    el("research-table-body").innerHTML = filtered
        .map((r) => {
            const cls = r.status === "SUCCESS" ? "status-success" : r.status.includes("SKIP") || r.status === "UNSUPPORTED" ? "status-skip" : "status-fail";
            return `<tr>
                <td>${escapeHtml(r.algorithm || "-")}</td>
                <td>${escapeHtml(r.param_set || "-")}</td>
                <td>${escapeHtml(r.backend || "-")}</td>
                <td>${escapeHtml(r.operation || "-")}</td>
                <td>${r.batch ? Number(r.batch).toLocaleString() : "-"}</td>
                <td>${r.mlen ? `${r.mlen} B` : "-"}</td>
                <td>${r.trials || 0}</td>
                <td>${fmtMs(r.mean_us)}</td>
                <td>${fmtMs(r.median_us)}</td>
                <td>${fmtMs(r.stddev_us)}</td>
                <td>${r.throughput_ops_s ? `${fmtNum(r.throughput_ops_s, 0)} op/s` : "-"}</td>
                <td>${r.speedup != null ? `${r.speedup}x` : "-"}</td>
                <td>${fmtMs(r.prep_us)}</td>
                <td>${r.transfer_us != null ? fmtNum(r.transfer_us, 1) : "-"}</td>
                <td>${r.kernel_us != null ? fmtNum(r.kernel_us, 1) : "-"}</td>
                <td>${r.vram_alloc_mib != null ? fmtNum(r.vram_alloc_mib, 1) : "-"}</td>
                <td>${r.errors ?? 0}</td>
                <td><span class="status-pill ${cls}" title="${escapeHtml(r.notes || "")}">${escapeHtml(r.status)}</span></td>
            </tr>`;
        })
        .join("");
}

function renderComparison() {
    const box = el("compare-summary-box");
    const base = dashState.currentRunData;
    const other = dashState.compareRunData;
    if (!base || !other) {
        box.hidden = true;
        return;
    }
    const key = (r) => `${r.group}|${r.algorithm}|${r.operation}|${r.batch}|${r.mlen}|${r.streams}`;
    const otherMap = new Map((other.rows || []).filter((r) => r.status === "SUCCESS").map((r) => [key(r), r]));
    const diffs = [];
    for (const r of (base.rows || []).filter((x) => x.status === "SUCCESS" && x.operation === "Sign" && x.batch === 10000 && x.group === "batch_sweep")) {
        const o = otherMap.get(key(r));
        if (o && o.mean_us && r.mean_us) {
            const pct = (((o.mean_us - r.mean_us) / o.mean_us) * 100).toFixed(1);
            diffs.push(`${r.algorithm} (b=10,000 Sign): ${(r.mean_us / 1000).toFixed(2)} ms vs ${(o.mean_us / 1000).toFixed(2)} ms (${pct >= 0 ? "+" : ""}${pct}% faster)`);
        }
    }
    box.hidden = false;
    box.innerHTML = `<strong>Run Comparison (${escapeHtml(dashState.currentRunId)} vs ${escapeHtml(el("compare-selector").value)}):</strong><br/>` +
        (diffs.length ? diffs.map(escapeHtml).join("<br/>") : "No overlapping batch=10,000 Sign rows between selected runs.");
}

async function startSuite() {
    const groups = Array.from(document.querySelectorAll(".grp-chk:checked")).map((c) => c.value);
    const modes = Array.from(document.querySelectorAll(".mode-chk:checked")).map((c) => Number(c.value));
    const trials = Math.max(1, Math.min(20, Number(el("suite-trials").value) || 4));
    const maxBatch = Number(el("suite-max-batch").value) || 1000000;
    if (!groups.length || !modes.length) {
        el("suite-logs").textContent = "Please select at least one experiment group and one algorithm.";
        return;
    }
    const res = await fetch("/api/suite/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ groups, modes, trials, max_batch: maxBatch }),
    });
    const data = await res.json();
    if (data.ok) {
        dashState.currentRunId = data.run_id;
        el("btn-suite-start").disabled = true;
        el("btn-suite-cancel").disabled = false;
        startLivePolling();
    } else {
        el("suite-logs").textContent = data.error || "Failed to start suite.";
    }
}

function startLivePolling() {
    if (dashState.pollTimer) clearInterval(dashState.pollTimer);
    dashState.pollTimer = setInterval(async () => {
        try {
            const res = await fetch("/api/suite/live");
            const { live } = await res.json();
            el("suite-status-pill").textContent = (live.status || "idle").toUpperCase();
            el("lv-exp").textContent = live.current_exp_id || "-";
            el("lv-algo").textContent = `${live.current_algorithm} (${live.current_param_set})`;
            el("lv-backend").textContent = live.current_backend || "-";
            el("lv-batch").textContent = `${(live.current_batch || 0).toLocaleString()} / ${live.current_repetition || 0}`;
            el("lv-prog").textContent = `${live.completed_experiments} / ${live.total_experiments} (fail ${live.failed_experiments})`;
            el("lv-tp").textContent = `${Math.round(live.current_throughput || 0).toLocaleString()} op/s`;
            el("lv-gpu").textContent = `${live.gpu_util_pct || 0}% / ${Math.round(live.gpu_mem_used_mib || 0)} MiB`;
            el("lv-elapsed").textContent = `${live.elapsed_sec || 0} s`;
            el("suite-logs").textContent = (live.logs || []).join("\n") || "Running...";

            if (live.run_id && (live.plots || []).length) {
                renderPlotGallery(live.run_id, live.plots);
            }
            if (!["running", "cancelling"].includes(live.status)) {
                clearInterval(dashState.pollTimer);
                dashState.pollTimer = null;
                el("btn-suite-start").disabled = false;
                el("btn-suite-cancel").disabled = true;
                await loadRunsList(live.run_id);
            }
        } catch {
            // ignore transient poll errors
        }
    }, 1200);
}

/* ============================================================
   BOOT
   ============================================================ */
document.addEventListener("DOMContentLoaded", () => {
    initBinaryBackdrop();
    const scene = new CryptoScene(el("crypto-canvas"));
    window.__cryptoScene = scene;

    setStage(0, scene, true);
    setPlaying(true);
    updateModeTelemetry();
    refreshStatus();

    // Rail clicks
    document.querySelectorAll(".rail-node").forEach((btn) => {
        btn.addEventListener("click", () => {
            setPlaying(false);
            setStage(Number(btn.dataset.stage), scene, true);
        });
    });

    // Mode selector
    document.querySelectorAll(".mode-pill").forEach((btn) => {
        btn.addEventListener("click", () => {
            document.querySelectorAll(".mode-pill").forEach((b) => b.classList.remove("is-selected"));
            btn.classList.add("is-selected");
            state.mode = Number(btn.dataset.mode);
            updateModeTelemetry();
        });
    });

    // Message input
    el("user-message-input").addEventListener("input", (ev) => {
        updateMessageDigest(ev.target.value);
    });

    // Playback buttons
    el("btn-prev").addEventListener("click", () => {
        setPlaying(false);
        setStage((state.stage + STAGES.length - 1) % STAGES.length, scene, true);
    });
    el("btn-next").addEventListener("click", () => {
        setPlaying(false);
        setStage((state.stage + 1) % STAGES.length, scene, true);
    });
    el("btn-play-pause").addEventListener("click", () => {
        if (!state.playing && state.stage === STAGES.length - 1) {
            setStage(0, scene, true);
        }
        setPlaying(!state.playing);
    });
    el("btn-replay").addEventListener("click", () => {
        el("completion-banner").hidden = true;
        el("btn-launch-studio").classList.remove("is-highlighted");
        setStage(0, scene, true);
        setPlaying(true);
    });

    // Landing CTAs & Drawer
    el("btn-launch-studio").addEventListener("click", () => showDashboard(true));
    el("btn-back-intro").addEventListener("click", () => showDashboard(false));
    el("btn-explore-crypto").addEventListener("click", () => {
        el("crypto-drawer").hidden = false;
    });
    el("btn-close-drawer").addEventListener("click", () => {
        el("crypto-drawer").hidden = true;
    });
    el("drawer-backdrop").addEventListener("click", () => {
        el("crypto-drawer").hidden = true;
    });

    // Research Suite & Gallery controls
    el("btn-suite-start").addEventListener("click", startSuite);
    el("btn-suite-cancel").addEventListener("click", () => fetch("/api/suite/cancel", { method: "POST", body: "{}" }));
    el("btn-suite-resume").addEventListener("click", async () => {
        if (!dashState.currentRunId) return;
        const r = await fetch("/api/suite/resume", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ run_id: dashState.currentRunId }),
        });
        const d = await r.json();
        if (d.ok) {
            el("btn-suite-start").disabled = true;
            el("btn-suite-cancel").disabled = false;
            startLivePolling();
        }
    });
    el("run-selector").addEventListener("change", (ev) => loadRunDetail(ev.target.value));
    el("compare-selector").addEventListener("change", async (ev) => {
        const cmpId = ev.target.value;
        if (!cmpId) {
            dashState.compareRunData = null;
            renderComparison();
            return;
        }
        const res = await fetch(`/api/suite/run/${encodeURIComponent(cmpId)}`);
        const data = await res.json();
        dashState.compareRunData = data.ok ? data.run : null;
        renderComparison();
    });

    ["flt-algo", "flt-backend", "flt-group", "flt-batch"].forEach((id) => {
        el(id).addEventListener("change", () => {
            if (dashState.currentRunData) renderResultsTable(dashState.currentRunData.rows || []);
        });
    });

    document.querySelectorAll("#research-table th[data-col]").forEach((th) => {
        th.addEventListener("click", () => {
            const col = th.dataset.col;
            if (dashState.sortCol === col) dashState.sortAsc = !dashState.sortAsc;
            else { dashState.sortCol = col; dashState.sortAsc = true; }
            if (dashState.currentRunData) renderResultsTable(dashState.currentRunData.rows || []);
        });
    });

    el("lightbox-close").addEventListener("click", () => (el("plot-lightbox").hidden = true));
    el("lightbox-backdrop").addEventListener("click", () => (el("plot-lightbox").hidden = true));
});
