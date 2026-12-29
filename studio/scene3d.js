/**
 * 3D Cryptographic Pipeline Visualizer for cuDilithium Studio.
 * Uses Three.js via ESM CDN with an automatic Canvas2D fallback if offline/no-WebGL.
 */

const PARTICLE_COUNT = 1800;
const EDGE_PAIR_COUNT = 160;

const STAGE_PALETTES = [
    // 0: Message Input (electric blue -> cyan)
    { primary: [0.22, 0.74, 0.97], secondary: [0.38, 0.45, 0.98], accent: [0.13, 0.83, 0.93] },
    // 1: Hashing (cyan -> purple Keccak sponge)
    { primary: [0.13, 0.83, 0.93], secondary: [0.66, 0.33, 0.97], accent: [0.22, 0.74, 0.97] },
    // 2: NTT Polynomials (purple -> electric blue wave)
    { primary: [0.66, 0.33, 0.97], secondary: [0.22, 0.74, 0.97], accent: [0.92, 0.45, 0.98] },
    // 3: GPU Parallel CUDA Grid (cyan + bright electric blue + violet)
    { primary: [0.10, 0.89, 0.96], secondary: [0.23, 0.51, 0.96], accent: [0.66, 0.33, 0.97] },
    // 4: Signature Generation (violet-cyan convergence crystal)
    { primary: [0.55, 0.36, 0.96], secondary: [0.13, 0.83, 0.93], accent: [0.96, 0.72, 0.25] },
    // 5: Verification (emerald-cyan lock)
    { primary: [0.06, 0.85, 0.65], secondary: [0.13, 0.83, 0.93], accent: [0.22, 0.74, 0.97] },
];

function computeStageTargets(stageIndex, posOut, colOut, edgePosOut) {
    const pal = STAGE_PALETTES[stageIndex] || STAGE_PALETTES[0];

    for (let i = 0; i < PARTICLE_COUNT; i++) {
        const i3 = i * 3;
        const u = i / PARTICLE_COUNT;
        let x = 0;
        let y = 0;
        let z = 0;
        let mix = (i % 17) / 16;

        if (stageIndex === 0) {
            // Stage 0: Streaming character & binary lanes entering from left
            const lane = i % 12;
            const t = ((i / 12) / (PARTICLE_COUNT / 12)) * 2 - 1;
            const angle = lane * 0.52 + t * 3.2;
            x = t * 10.5;
            y = Math.sin(angle) * (1.5 + (lane % 3) * 0.55) + (lane - 5.5) * 0.22;
            z = Math.cos(angle) * (1.5 + (lane % 4) * 0.45);
            mix = (Math.sin(t * 8 + lane) + 1) * 0.5;
        } else if (stageIndex === 1) {
            // Stage 1: Keccak-f[1600] 5x5x64 sponge state cube + absorption/squeeze streams
            if (i < 1200) {
                const idx = i % 800;
                const gx = idx % 5;
                const gy = Math.floor(idx / 5) % 5;
                const gz = Math.floor(idx / 25) % 32;
                x = (gx - 2) * 1.15;
                y = (gy - 2) * 1.15;
                z = (gz / 31 - 0.5) * 5.2;
                mix = gz / 31;
            } else {
                const side = i % 2 === 0 ? -1 : 1;
                const s = (i - 1200) / (PARTICLE_COUNT - 1200);
                x = side * (3.2 + s * 6.5);
                y = Math.sin(s * 18 + i) * (0.45 + (1 - s) * 0.9);
                z = Math.cos(s * 18 + i) * (0.45 + (1 - s) * 0.9);
                mix = side > 0 ? 0.9 : 0.2;
            }
        } else if (stageIndex === 2) {
            // Stage 2: 256-coefficient polynomial ring & NTT butterfly waves
            const coeffIdx = i % 256;
            const ringLayer = Math.floor(i / 256); // 0..6
            const theta = (coeffIdx / 256) * Math.PI * 2;
            const radius = 3.2 + ringLayer * 0.48;
            const amp = Math.sin(coeffIdx * 0.24 + ringLayer * 0.9) * 1.35;
            x = Math.cos(theta) * radius;
            z = Math.sin(theta) * radius;
            y = amp + (ringLayer - 3) * 0.42;
            mix = coeffIdx / 255;
        } else if (stageIndex === 3) {
            // Stage 3: GPU Parallel Processing — 4x4 grid of CUDA SM blocks, 112 threads each
            const smCount = 16;
            const smIdx = i % smCount;
            const localIdx = Math.floor(i / smCount);
            const smRow = Math.floor(smIdx / 4);
            const smCol = smIdx % 4;
            const lx = localIdx % 6;
            const ly = Math.floor(localIdx / 6) % 6;
            const lz = Math.floor(localIdx / 36);
            x = (smCol - 1.5) * 3.1 + (lx - 2.5) * 0.28;
            z = (smRow - 1.5) * 3.1 + (ly - 2.5) * 0.28;
            y = (lz - 1) * 0.55 + Math.sin(smCol + smRow) * 0.25;
            mix = smIdx / (smCount - 1);
        } else if (stageIndex === 4) {
            // Stage 4: Signature Generation — (c_tilde, z, h) converging crystal & orbital rings
            if (i < 950) {
                // Core crystalline octahedron/sphere for (c_tilde, z, h)
                const phi = Math.acos(1 - 2 * ((i + 0.5) / 950));
                const theta = Math.PI * (1 + Math.sqrt(5)) * i;
                const r = 1.9 + 0.35 * Math.sin(phi * 6);
                x = r * Math.sin(phi) * Math.cos(theta);
                y = r * Math.cos(phi);
                z = r * Math.sin(phi) * Math.sin(theta);
                mix = 0.25 + 0.5 * Math.sin(phi * 3);
            } else {
                // 3 orbital rings representing c_tilde, z, h
                const ring = i % 3;
                const a = u * Math.PI * 24;
                const r = 3.5 + ring * 0.9;
                const rx = Math.cos(a) * r;
                const rz = Math.sin(a) * r;
                const tilt = (ring - 1) * 0.68;
                x = rx;
                y = rz * Math.sin(tilt);
                z = rz * Math.cos(tilt);
                mix = ring === 0 ? 0.95 : 0.45;
            }
        } else {
            // Stage 5: Verification — Dual message & public key beams locking into verified sphere
            if (i < 1100) {
                const phi = Math.acos(1 - 2 * ((i + 0.5) / 1100));
                const theta = Math.PI * (1 + Math.sqrt(5)) * i;
                const r = 2.65;
                x = r * Math.sin(phi) * Math.cos(theta);
                y = r * Math.cos(phi);
                z = r * Math.sin(phi) * Math.sin(theta);
                mix = 0.15;
            } else {
                const arm = i % 2 === 0 ? -1 : 1;
                const s = (i - 1100) / (PARTICLE_COUNT - 1100);
                x = arm * (2.8 + s * 6.5);
                y = Math.sin(s * 12 + i) * 0.55;
                z = Math.cos(s * 12 + i) * 0.55;
                mix = 0.75;
            }
        }

        posOut[i3] = x;
        posOut[i3 + 1] = y;
        posOut[i3 + 2] = z;

        const useAccent = i % 19 === 0;
        const cA = pal.primary;
        const cB = useAccent ? pal.accent : pal.secondary;
        colOut[i3] = cA[0] + (cB[0] - cA[0]) * mix;
        colOut[i3 + 1] = cA[1] + (cB[1] - cA[1]) * mix;
        colOut[i3 + 2] = cA[2] + (cB[2] - cA[2]) * mix;
    }

    // Compute butterfly / lattice connection edges between paired particles
    for (let e = 0; e < EDGE_PAIR_COUNT; e++) {
        let aIdx = (e * 11) % PARTICLE_COUNT;
        let bIdx = (aIdx + (stageIndex === 2 ? 128 : 17)) % PARTICLE_COUNT;
        if (stageIndex === 2) {
            // Butterfly stride pairing on 256-node ring
            const k = e % 128;
            const stride = [128, 64, 32, 16][Math.floor(e / 40) % 4];
            aIdx = (k * 2) % 256;
            bIdx = (aIdx ^ stride) % 256;
        }
        const e6 = e * 6;
        edgePosOut[e6] = posOut[aIdx * 3];
        edgePosOut[e6 + 1] = posOut[aIdx * 3 + 1];
        edgePosOut[e6 + 2] = posOut[aIdx * 3 + 2];
        edgePosOut[e6 + 3] = posOut[bIdx * 3];
        edgePosOut[e6 + 4] = posOut[bIdx * 3 + 1];
        edgePosOut[e6 + 5] = posOut[bIdx * 3 + 2];
    }
}

export class CryptoScene {
    constructor(canvas) {
        this.canvas = canvas;
        this.stage = 0;
        this.mouseX = 0;
        this.mouseY = 0;
        this.mode = "initializing";
        this.pulseBoost = 0;
        this._disposed = false;

        this.targetPos = new Float32Array(PARTICLE_COUNT * 3);
        this.targetCol = new Float32Array(PARTICLE_COUNT * 3);
        this.targetEdgePos = new Float32Array(EDGE_PAIR_COUNT * 6);
        this.curPos = new Float32Array(PARTICLE_COUNT * 3);
        this.curCol = new Float32Array(PARTICLE_COUNT * 3);
        this.curEdgePos = new Float32Array(EDGE_PAIR_COUNT * 6);

        computeStageTargets(0, this.targetPos, this.targetCol, this.targetEdgePos);
        this.curPos.set(this.targetPos);
        this.curCol.set(this.targetCol);
        this.curEdgePos.set(this.targetEdgePos);

        this._bindPointer();
        this._init();
    }

    _bindPointer() {
        window.addEventListener("pointermove", (ev) => {
            this.mouseX = (ev.clientX / Math.max(window.innerWidth, 1)) * 2 - 1;
            this.mouseY = (ev.clientY / Math.max(window.innerHeight, 1)) * 2 - 1;
        });
    }

    async _init() {
        try {
            const THREE = await import("https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js");
            if (this._disposed) return;
            this._initThree(THREE);
            this.mode = "three";
        } catch (err) {
            console.warn("Three.js CDN unavailable, using Canvas2D fallback:", err);
            this._initCanvas2D();
            this.mode = "canvas2d";
        }
    }

    setStage(stageIndex) {
        this.stage = Math.max(0, Math.min(5, stageIndex));
        this.pulseBoost = 1.0;
        computeStageTargets(this.stage, this.targetPos, this.targetCol, this.targetEdgePos);
        if (this.edgeMaterial && this.THREE) {
            const pal = STAGE_PALETTES[this.stage];
            this.edgeMaterial.color.setRGB(pal.primary[0], pal.primary[1], pal.primary[2]);
        }
    }

    _initThree(THREE) {
        this.THREE = THREE;
        const renderer = new THREE.WebGLRenderer({
            canvas: this.canvas,
            antialias: true,
            alpha: true,
            powerPreference: "high-performance",
        });
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        renderer.setSize(window.innerWidth, window.innerHeight, false);

        const scene = new THREE.Scene();
        scene.fog = new THREE.FogExp2(0x030612, 0.032);

        const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.1, 100);
        camera.position.set(0, 1.1, 13.5);

        const root = new THREE.Group();
        scene.add(root);

        // Main animated particle cloud
        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.BufferAttribute(this.curPos, 3));
        geo.setAttribute("color", new THREE.BufferAttribute(this.curCol, 3));

        const spriteTex = this._createGlowTexture(THREE);
        const pMat = new THREE.PointsMaterial({
            size: 0.24,
            map: spriteTex,
            vertexColors: true,
            transparent: true,
            opacity: 0.92,
            depthWrite: false,
            blending: THREE.AdditiveBlending,
        });
        const points = new THREE.Points(geo, pMat);
        root.add(points);

        // Butterfly / Lattice connection lines
        const edgeGeo = new THREE.BufferGeometry();
        edgeGeo.setAttribute("position", new THREE.BufferAttribute(this.curEdgePos, 3));
        const edgeMat = new THREE.LineBasicMaterial({
            color: 0x38bdf8,
            transparent: true,
            opacity: 0.24,
            blending: THREE.AdditiveBlending,
        });
        this.edgeMaterial = edgeMat;
        const edges = new THREE.LineSegments(edgeGeo, edgeMat);
        root.add(edges);

        // Subtle background lattice grid
        const grid = new THREE.GridHelper(32, 32, 0x1d4ed8, 0x0f172a);
        grid.position.y = -4.6;
        grid.material.transparent = true;
        grid.material.opacity = 0.28;
        scene.add(grid);

        // Ambient starfield
        const starCount = 450;
        const starPos = new Float32Array(starCount * 3);
        for (let i = 0; i < starCount; i++) {
            starPos[i * 3] = (Math.random() - 0.5) * 48;
            starPos[i * 3 + 1] = (Math.random() - 0.5) * 28;
            starPos[i * 3 + 2] = -6 - Math.random() * 26;
        }
        const starGeo = new THREE.BufferGeometry();
        starGeo.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
        const starMat = new THREE.PointsMaterial({
            size: 0.08,
            color: 0x67e8f9,
            transparent: true,
            opacity: 0.45,
            blending: THREE.AdditiveBlending,
        });
        const stars = new THREE.Points(starGeo, starMat);
        scene.add(stars);

        const onResize = () => {
            camera.aspect = window.innerWidth / window.innerHeight;
            camera.updateProjectionMatrix();
            renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
            renderer.setSize(window.innerWidth, window.innerHeight, false);
        };
        window.addEventListener("resize", onResize);

        let lastTime = performance.now();
        const animate = (now) => {
            if (this._disposed) return;
            requestAnimationFrame(animate);

            const dt = Math.min((now - lastTime) * 0.001, 0.05);
            lastTime = now;
            const elapsed = now * 0.001;

            const lerpFactor = 1 - Math.exp(-dt * 4.2);
            this.pulseBoost = Math.max(0, this.pulseBoost - dt * 1.4);

            for (let i = 0; i < this.curPos.length; i++) {
                this.curPos[i] += (this.targetPos[i] - this.curPos[i]) * lerpFactor;
                this.curCol[i] += (this.targetCol[i] - this.curCol[i]) * lerpFactor;
            }
            for (let i = 0; i < this.curEdgePos.length; i++) {
                this.curEdgePos[i] += (this.targetEdgePos[i] - this.curEdgePos[i]) * lerpFactor;
            }

            // Stage-specific alive micro-motion
            if (this.stage === 0) {
                for (let i = 0; i < PARTICLE_COUNT; i++) {
                    const i3 = i * 3;
                    this.curPos[i3] += dt * 1.4;
                    if (this.curPos[i3] > 10.5) this.curPos[i3] -= 21.0;
                }
            } else if (this.stage === 3) {
                // Parallel wave across CUDA SMs
                for (let i = 0; i < PARTICLE_COUNT; i++) {
                    const i3 = i * 3;
                    const sm = i % 16;
                    this.curPos[i3 + 1] = this.targetPos[i3 + 1] + Math.sin(elapsed * 4.5 + sm * 0.6) * 0.24;
                }
            } else if (this.stage === 5) {
                edgeMat.opacity = 0.34 + 0.12 * Math.sin(elapsed * 3.0);
            } else {
                edgeMat.opacity = this.stage === 2 ? 0.32 : 0.16;
            }

            geo.attributes.position.needsUpdate = true;
            geo.attributes.color.needsUpdate = true;
            edgeGeo.attributes.position.needsUpdate = true;

            pMat.size = 0.23 + this.pulseBoost * 0.08;

            root.rotation.y += dt * (this.stage === 0 ? 0.06 : 0.22);
            root.rotation.x += (this.mouseY * 0.18 - root.rotation.x) * lerpFactor;
            root.rotation.z += (-this.mouseX * 0.08 - root.rotation.z) * lerpFactor;
            stars.rotation.y = elapsed * 0.012;

            renderer.render(scene, camera);
        };
        requestAnimationFrame(animate);
    }

    _createGlowTexture(THREE) {
        const size = 64;
        const c = document.createElement("canvas");
        c.width = size;
        c.height = size;
        const ctx = c.getContext("2d");
        const grad = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
        grad.addColorStop(0, "rgba(255,255,255,1)");
        grad.addColorStop(0.28, "rgba(210,245,255,0.85)");
        grad.addColorStop(0.65, "rgba(80,180,255,0.22)");
        grad.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, size, size);
        const tex = new THREE.CanvasTexture(c);
        return tex;
    }

    _initCanvas2D() {
        const ctx = this.canvas.getContext("2d");
        const resize = () => {
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            this.canvas.width = window.innerWidth * dpr;
            this.canvas.height = window.innerHeight * dpr;
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        };
        resize();
        window.addEventListener("resize", resize);

        let last = performance.now();
        const draw = (now) => {
            if (this._disposed) return;
            requestAnimationFrame(draw);
            const dt = Math.min((now - last) * 0.001, 0.05);
            last = now;
            const t = now * 0.001;
            const w = window.innerWidth;
            const h = window.innerHeight;
            const lerp = 1 - Math.exp(-dt * 4.2);

            for (let i = 0; i < this.curPos.length; i++) {
                this.curPos[i] += (this.targetPos[i] - this.curPos[i]) * lerp;
                this.curCol[i] += (this.targetCol[i] - this.curCol[i]) * lerp;
            }

            ctx.fillStyle = "rgba(3, 6, 18, 0.35)";
            ctx.fillRect(0, 0, w, h);

            const rotY = t * 0.24 + this.mouseX * 0.35;
            const cosY = Math.cos(rotY);
            const sinY = Math.sin(rotY);
            const scale = Math.min(w, h) * 0.055;

            for (let i = 0; i < PARTICLE_COUNT; i += 2) {
                const i3 = i * 3;
                const x = this.curPos[i3];
                const y = this.curPos[i3 + 1];
                const z = this.curPos[i3 + 2];
                const rx = x * cosY - z * sinY;
                const rz = x * sinY + z * cosY;
                const persp = 14 / (14 + rz + 4);
                const sx = w * 0.5 + rx * scale * persp;
                const sy = h * 0.5 - y * scale * persp;
                const r = Math.max(1.1, 2.8 * persp);
                const cr = Math.round(this.curCol[i3] * 255);
                const cg = Math.round(this.curCol[i3 + 1] * 255);
                const cb = Math.round(this.curCol[i3 + 2] * 255);
                ctx.fillStyle = `rgba(${cr},${cg},${cb},0.85)`;
                ctx.beginPath();
                ctx.arc(sx, sy, r, 0, Math.PI * 2);
                ctx.fill();
            }
        };
        requestAnimationFrame(draw);
    }

    dispose() {
        this._disposed = true;
    }
}
