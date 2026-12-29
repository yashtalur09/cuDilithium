"""Local HTTP server for cuDilithium Studio.

Serves the standalone web UI from studio/ and provides safe, allowlisted
JSON endpoints for:
- Single binary execution (/api/run)
- Automated research benchmark suite (/api/suite/*)
- Progressive matplotlib PNG plot serving & CSV exports
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

STUDIO_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDIO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from studio.suite import RUNS_DIR, SuiteManager, get_run_detail, list_runs, query_gpu_telemetry

BUILD_DIR = REPO_ROOT / "build"
BIN_DIR = BUILD_DIR / "bin"
RESULTS_DIR = REPO_ROOT / "results"

EXE_SUFFIX = ".exe" if sys.platform.startswith("win") else ""

ALLOWED_TARGETS: dict[str, dict[str, Any]] = {
    "bench_cuDilithium2": {"kind": "bench", "mode": 2, "desc": "Dilithium-2 batch & stream benchmark (10k)"},
    "bench_cuDilithium3": {"kind": "bench", "mode": 3, "desc": "Dilithium-3 batch & stream benchmark (10k)"},
    "bench_cuDilithium5": {"kind": "bench", "mode": 5, "desc": "Dilithium-5 batch & stream benchmark (10k)"},
    "test_cuDilithium2": {
        "kind": "test",
        "mode": 2,
        "tvec": "tvecs2",
        "sha256": "a0835b0f41084881409e42866012996d2bf72fb8694535f190b2a2bfaf271660",
        "desc": "Dilithium-2 10,000 test vectors",
    },
    "test_cuDilithium3": {
        "kind": "test",
        "mode": 3,
        "tvec": "tvecs3",
        "sha256": "98c70f95be840482fd656b264a559fa770c0e693629d019504b42c8229bab123",
        "desc": "Dilithium-3 10,000 test vectors",
    },
    "test_cuDilithium5": {
        "kind": "test",
        "mode": 5,
        "tvec": "tvecs5",
        "sha256": "d702f8ae15b5d9f0234120a3a073e617f7aebc9d52df0beae7bb47e14a17c1d3",
        "desc": "Dilithium-5 10,000 test vectors",
    },
    "bench_ntt_radix2": {"kind": "micro", "desc": "Radix-2 NTT / INTT microbenchmark"},
    "bench_ntt_radix8": {"kind": "micro", "desc": "Radix-8 NTT / INTT microbenchmark"},
    "bench_rej_sampling": {"kind": "micro", "desc": "Rejection sampling microbenchmark"},
}

SUITE_MANAGER = SuiteManager()


def get_binary_status() -> dict[str, bool]:
    return {name: (BIN_DIR / f"{name}{EXE_SUFFIX}").is_file() for name in ALLOWED_TARGETS}


def parse_dilithium_bench_output(stdout: str, batch_size: int = 10000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith("n_streams,"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5:
            fn_name, trials_s, v1_s, v2_s, v3_s = parts
            try:
                v1, v2, v3, trials = float(v1_s), float(v2_s), float(v3_s), int(trials_s)
            except ValueError:
                continue
            ops_per_sec = (batch_size / (v1 / 1e6)) if v1 > 0 else 0.0
            rows.append({
                "function": fn_name,
                "trials": trials,
                "min_us": v1,
                "median_or_mean_us": v2,
                "stddev_us": v3,
                "peak_ops_per_sec": round(ops_per_sec, 1),
            })
    return rows


def run_target(target: str) -> dict[str, Any]:
    spec = ALLOWED_TARGETS[target]
    exe = BIN_DIR / f"{target}{EXE_SUFFIX}"
    if not exe.is_file():
        return {"ok": False, "error": f"Executable not found: {exe}"}

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([str(exe)], cwd=str(BUILD_DIR), capture_output=True, text=True, timeout=120, check=False)

    result: dict[str, Any] = {
        "ok": proc.returncode == 0,
        "target": target,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }

    if spec["kind"] == "bench":
        result["metrics"] = parse_dilithium_bench_output(proc.stdout)
    elif spec["kind"] == "test":
        tvec_path = BUILD_DIR / spec["tvec"]
        sha_ok = False
        actual_sha = None
        if tvec_path.is_file():
            raw = tvec_path.read_bytes().replace(b"\r\n", b"\n")
            actual_sha = hashlib.sha256(raw).hexdigest()
            sha_ok = actual_sha == spec["sha256"]
        result["sha256_expected"] = spec["sha256"]
        result["sha256_actual"] = actual_sha
        result["verified"] = proc.returncode == 0 and sha_ok and ("Signature verification failed!" not in proc.stderr)
        result["ok"] = result["verified"]

    return result


class StudioHandler(SimpleHTTPRequestHandler):
    """Serve static assets from studio/ and JSON/file API endpoints."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(STUDIO_DIR), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str, download_name: str | None = None) -> None:
        if not path.is_file():
            self._send_json({"ok": False, "error": "File not found"}, HTTPStatus.NOT_FOUND)
            return
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        p = parsed.path

        if p == "/api/status":
            self._send_json({
                "gpu": query_gpu_telemetry(),
                "binaries": get_binary_status(),
                "targets": ALLOWED_TARGETS,
            })
            return

        if p == "/api/suite/live":
            self._send_json({"ok": True, "live": SUITE_MANAGER.live_state})
            return

        if p == "/api/suite/runs":
            self._send_json({"ok": True, "runs": list_runs()})
            return

        if p.startswith("/api/suite/run/"):
            rel = p[len("/api/suite/run/"):].strip("/")
            parts = rel.split("/")
            run_id = parts[0]
            if ".." in run_id or not run_id:
                self._send_json({"ok": False, "error": "Invalid run_id"}, HTTPStatus.BAD_REQUEST)
                return

            if len(parts) == 1:
                detail = get_run_detail(run_id)
                if detail is None:
                    self._send_json({"ok": False, "error": "Run not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json({"ok": True, "run": detail})
                return

            if len(parts) == 3 and parts[1] == "plots":
                fname = Path(parts[2]).name
                self._send_file(RUNS_DIR / run_id / "plots" / fname, "image/png")
                return

            if len(parts) == 3 and parts[1] == "export":
                fname = Path(parts[2]).name
                if fname in ("summary.csv", "raw_trials.csv"):
                    self._send_file(RUNS_DIR / run_id / fname, "text/csv; charset=utf-8", download_name=f"{run_id}_{fname}")
                    return
                if fname == "results.json":
                    self._send_file(RUNS_DIR / run_id / fname, "application/json; charset=utf-8", download_name=f"{run_id}_results.json")
                    return

            self._send_json({"ok": False, "error": "Invalid resource path"}, HTTPStatus.NOT_FOUND)
            return

        if p == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        p = parsed.path
        try:
            body = self._read_json_body()
        except json.JSONDecodeError:
            self._send_json({"ok": False, "error": "Invalid JSON"}, HTTPStatus.BAD_REQUEST)
            return

        if p == "/api/suite/start":
            self._send_json(SUITE_MANAGER.start_run(body))
            return

        if p == "/api/suite/cancel":
            self._send_json(SUITE_MANAGER.cancel_run())
            return

        if p == "/api/suite/resume":
            run_id = body.get("run_id", "")
            self._send_json(SUITE_MANAGER.resume_run(run_id))
            return

        if p == "/api/run":
            target = body.get("target")
            if target not in ALLOWED_TARGETS:
                self._send_json({"ok": False, "error": f"Disallowed target: {target}"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                self._send_json(run_target(target))
            except subprocess.TimeoutExpired:
                self._send_json({"ok": False, "error": f"Execution timed out for {target}"}, HTTPStatus.GATEWAY_TIMEOUT)
            return

        self._send_json({"ok": False, "error": "Unknown endpoint"}, HTTPStatus.NOT_FOUND)


class StudioHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False


def main() -> None:
    port = int(os.environ.get("CUDILITHIUM_STUDIO_PORT", "8765"))
    server = StudioHTTPServer(("127.0.0.1", port), StudioHandler)
    print(f"cuDilithium Studio running at http://127.0.0.1:{port}", flush=True)
    print("Waiting for browser actions or run 'python -m studio.suite' for direct CLI execution.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
