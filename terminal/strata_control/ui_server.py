"""Zero-dependency local web launcher & telemetry UI for NoTensorStrata.

Matches the Windows WinForms launcher (adapted with MIT permission from Kickskii's
Strata-gfx1031-fork) using only the Python standard library. Split into focused
focused modules:
- `ui_actions.py`: shared `runtime/ui_catalog.json` loader, state, and tool runners
- `ui_assets.py`: HTML/CSS/JS shell and SVG card renderers
- `ui_server.py`: loopback process manager, HTTP routes, and CLI entry point
"""

from __future__ import annotations

import argparse
import collections
import http.server
import json
import os
import re
import signal
import subprocess
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any

from strata_control import ui_bridge
from strata_control.ui_tuner import TuneManager
from strata_control.ui_actions import (  # noqa: F401
    MODEL_META,
    PRESET_META,
    PRESET_MODES,
    SUPPORTED_MODELS,
    _canonical_model,
    _fetch_metrics,
    _proxy_expert_heat,
    build_status,
    compute_profile_preview,
    load_ui_catalog,
    preset_env,
    resolve_repo_root,
    resolve_state_dir,
    run_diagnostics,
    run_doctor,
    run_heal,
    run_migrate,
    run_tune_plan,
    save_model_preset,
)
from strata_control.ui_assets import (  # noqa: F401
    _INDEX_HTML,
    render_index_html,
    render_mascot_fallback_svg,
    render_share_card_svg,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class ProcessManager:
    """Manages a single loopback `notstrata <model>` child process and log ring buffer."""

    def __init__(self, repo_root: Path, state_dir: Path, max_lines: int = 1000) -> None:
        self.repo_root = repo_root
        self.state_dir = state_dir
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._model: str | None = None
        self._preset: str | None = None
        self._quant_tag: str | None = None
        self._started_at: float | None = None
        self._logs: collections.deque[str] = collections.deque(maxlen=max_lines)
        self._exit_code: int | None = None

    def _append(self, line: str) -> None:
        clean = _ANSI_RE.sub("", line.rstrip("\r\n"))
        with self._lock:
            self._logs.append(clean)

    def _reader(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                self._append(line)
        finally:
            rc = proc.wait()
            with self._lock:
                if self._proc is proc:
                    self._exit_code = rc
                    self._logs.append(f"[ui] Process exited with code {rc}")
                    self._proc = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            return {
                "running": running,
                "pid": self._proc.pid if running and self._proc else None,
                "model": self._model if running else None,
                "preset": self._preset if running else None,
                "quant_tag": self._quant_tag if running else None,
                "last_model": self._model,
                "exit_code": self._exit_code,
                "uptime_s": round(time.time() - self._started_at, 1) if running and self._started_at else 0.0,
            }

    def logs(self, limit: int = 200) -> list[str]:
        with self._lock:
            items = list(self._logs)
        return items[-max(1, min(limit, 1000)) :]

    def start(self, model: str, port: int = 23420, preset: str = "balanced", quant_tag: str | None = None) -> tuple[bool, str]:
        canonical = _canonical_model(model)
        if canonical not in SUPPORTED_MODELS:
            return False, f"Unsupported model '{model}'. Expected one of: {', '.join(SUPPORTED_MODELS)}"
        preset_norm = (preset or "balanced").strip().lower()
        if preset_norm not in PRESET_MODES:
            return False, f"Unsupported preset '{preset}'. Expected one of: {', '.join(PRESET_MODES)}"
        qtag_norm = str(quant_tag or "").strip().lower() or None
        if qtag_norm is not None:
            if canonical != "q40":
                return False, f"Quant switching is only supported for q40 (got '{canonical}')"
            from strata_control.manifests import q40 as q40_manifest
            if qtag_norm not in q40_manifest.QWEN4_QUANTS:
                return False, f"Unknown Qwen4 quant '{qtag_norm}'. Expected one of: {', '.join(q40_manifest.QWEN4_QUANTS)}"
        launcher = self.repo_root / "terminal" / "bin" / "notstrata"
        if not launcher.is_file():
            return False, f"Launcher not found: {launcher}"
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return False, f"Server already running ({self._model}, PID {self._proc.pid})"
            env = os.environ.copy()
            env.pop("LD_LIBRARY_PATH", None)
            env["NOTENSOR_STATE_DIR"] = str(self.state_dir)
            env["STRATA_HERMETIC_STRICT"] = "1"
            env["STRATA_UI_PRESET"] = preset_norm
            if qtag_norm:
                env["NOTENSOR_Q4_QUANT"] = qtag_norm
            else:
                env.pop("NOTENSOR_Q4_QUANT", None)
            for k, v in preset_env(canonical, preset_norm).items():
                env[k] = v
            cmd = [str(launcher), canonical, "--port", str(int(port))]
            if qtag_norm:
                cmd.extend(["--quant", qtag_norm])
            self._logs.clear()
            self._logs.append(f"[ui] Starting preset '{preset_norm}': {' '.join(cmd)}")
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.repo_root),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except OSError as exc:
                self._logs.append(f"[ui] Launch failed: {exc}")
                return False, str(exc)
            self._proc = proc
            self._model = canonical
            self._preset = preset_norm
            self._quant_tag = qtag_norm
            self._started_at = time.time()
            self._exit_code = None
        threading.Thread(target=self._reader, args=(proc,), daemon=True).start()
        label = f"{canonical}/{qtag_norm}" if qtag_norm else canonical
        return True, f"Started {label} ({preset_norm}, PID {proc.pid})"

    def stop(self) -> tuple[bool, str]:
        with self._lock:
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return True, "Server is not running"
        self._append("[ui] Sending SIGTERM to process group...")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError:
            proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._append("[ui] Still running after 10 s; sending SIGKILL...")
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                proc.kill()
        return True, "Stop requested"




def make_handler(repo_root: Path, state_dir: Path, proc_mgr: ProcessManager, serve_port: int) -> type[http.server.BaseHTTPRequestHandler]:
    tune_mgr = TuneManager()
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _safe_write(self, raw: bytes) -> None:
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self._safe_write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                fq = (urllib.parse.parse_qs(parsed.query).get("font") or [None])[0]
                raw = render_index_html(fq).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self._safe_write(raw)
                return
            if parsed.path == "/api/status":
                self._send_json(200, build_status(repo_root, state_dir, proc_mgr, serve_port))
                return
            if parsed.path == "/api/metrics":
                self._send_json(200, _fetch_metrics(serve_port))
                return
            if parsed.path == "/api/logs":
                self._send_json(200, {"lines": proc_mgr.logs()})
                return
            if parsed.path.startswith("/fonts/") and parsed.path.endswith(".ttf"):
                fname = parsed.path[len("/fonts/") :]
                allowed = {"Onest-Regular.ttf", "Onest-SemiBold.ttf", "Onest-Bold.ttf", "JetBrainsMono-Regular.ttf", "Manjari-Regular.ttf", "Manjari-Bold.ttf"}
                fpath = repo_root / "terminal" / "assets" / "fonts" / fname
                if fname not in allowed or not fpath.is_file():
                    self._send_json(404, {"error": "font not found"})
                    return
                raw = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/ttf")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self._safe_write(raw)
                return
            if parsed.path == "/api/logs/download":
                raw = ("\n".join(proc_mgr.logs(1000)) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Disposition", "attachment; filename=notensorstrata-ui.log")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self._safe_write(raw)
                return
            if parsed.path == "/api/inspect":
                qs = urllib.parse.parse_qs(parsed.query)
                target = (qs.get("path") or [""])[0]
                self._send_json(200, ui_bridge.inspect_folder(target, repo_root))
                return
            if parsed.path == "/api/parse-config":
                qs = urllib.parse.parse_qs(parsed.query)
                target = Path((qs.get("path") or [""])[0])
                if not target.is_file():
                    self._send_json(404, {"ok": False, "error": "config file not found"})
                    return
                try:
                    doc = json.loads(target.read_text(encoding="utf-8"))
                    self._send_json(200, ui_bridge.parse_serve_config(doc, target.name))
                except (OSError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return
            if parsed.path == "/api/profile":
                q = urllib.parse.parse_qs(parsed.query)
                model = (q.get("model") or ["q40"])[0]
                kv = (q.get("kv") or [""])[0] or None
                preset = (q.get("preset") or ["balanced"])[0]
                res = compute_profile_preview(repo_root, model, kv=kv, preset=preset)
                self._send_json(200 if res.get("ok") else 400, res)
                return
            if parsed.path == "/api/migrate":
                self._send_json(200, run_migrate(repo_root, state_dir, apply=False))
                return
            if parsed.path == "/api/tune/plan":
                q = urllib.parse.parse_qs(parsed.query)
                model = (q.get("model") or ["q40"])[0]
                self._send_json(200, run_tune_plan(repo_root, state_dir, model))
                return
            if parsed.path == "/api/tune/status":
                q = urllib.parse.parse_qs(parsed.query)
                fam = (q.get("family") or [""])[0]
                self._send_json(200, {"ok": True, "sweep": tune_mgr.status(), "inspect": ui_bridge.inspect_rocblas_tuning(repo_root, family=fam)})
                return
            if parsed.path.startswith("/serve-web/"):
                fname = parsed.path[len("/serve-web/"):]
                allowed_sw = {"experts.js": "application/javascript; charset=utf-8", "tokens.css": "text/css; charset=utf-8"}
                if fname not in allowed_sw:
                    self._send_json(404, {"error": "not found"})
                    return
                fpath = repo_root / "terminal" / "serve" / "web" / fname
                if not fpath.is_file():
                    self._send_json(404, {"error": "missing serve web asset"})
                    return
                raw = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", allowed_sw[fname])
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/expert-heat":
                q = urllib.parse.parse_qs(parsed.query)
                mod = (q.get("model") or [""])[0]
                res = _proxy_expert_heat(serve_port, state_dir=state_dir, model=mod)
                if self.headers.get("X-Strata-Expert-Format") == "raw":
                    data = res.get("data")
                    if isinstance(data, dict) and (data.get("configured") or data.get("rank")):
                        self._send_json(200, {"configured": True, **data})
                    else:
                        self._send_json(404, {"error": {"message": "no expert profile configured"}})
                    return
                self._send_json(200, res)
                return
            if parsed.path.startswith("/api/mascot/") and parsed.path.endswith(".png"):
                model_id = parsed.path[len("/api/mascot/") : -4]
                if model_id not in MODEL_META:
                    self._send_json(404, {"error": "unknown mascot"})
                    return
                png_path = repo_root / "docs" / "media" / "mascots" / f"{model_id}.png"
                if png_path.is_file():
                    raw = png_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.end_headers()
                    self._safe_write(raw)
                    return
                raw = render_mascot_fallback_svg(model_id).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self._safe_write(raw)
                return
            if parsed.path.startswith("/api/mascot/") and parsed.path.endswith(".svg"):
                model_id = parsed.path[len("/api/mascot/") : -4]
                if model_id not in SUPPORTED_MODELS:
                    self._send_json(404, {"error": "unknown mascot"})
                    return
                svg_path = repo_root / "docs" / "media" / "mascots" / f"{model_id}.svg"
                raw = svg_path.read_bytes() if svg_path.is_file() else render_mascot_fallback_svg(model_id).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self._safe_write(raw)
                return
            if parsed.path == "/api/share-card.svg":
                q = urllib.parse.parse_qs(parsed.query)
                svg = render_share_card_svg(
                    model=(q.get("model") or ["Qwen4-35B-A3B"])[0],
                    decode_tps=(q.get("decode") or ["—"])[0],
                    prefill_tps=(q.get("prefill") or ["—"])[0],
                    gpu_name=(q.get("gpu") or ["AMD RDNA2 GPU"])[0],
                    cpu_name=(q.get("cpu") or [""])[0],
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
                self.send_header("Content-Length", str(len(svg)))
                self.end_headers()
                self._safe_write(svg)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(min(length, 65536)) if length > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"ok": False, "error": "invalid json"})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"ok": False, "error": "json object expected"})
                return
            if parsed.path == "/api/preset/save":
                ok, msg, saved = save_model_preset(state_dir, payload)
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg, "config": saved})
                return
            if parsed.path == "/api/start":
                model = str(payload.get("model") or "").strip()
                preset = str(payload.get("preset") or "balanced").strip()
                port = int(payload.get("port") or serve_port)
                quant_tag = str(payload.get("quant_tag") or "").strip() or None
                ok, msg = proc_mgr.start(model, port=port, preset=preset, quant_tag=quant_tag)
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return
            if parsed.path == "/api/stop":
                ok, msg = proc_mgr.stop()
                self._send_json(200 if ok else 500, {"ok": ok, "message": msg})
                return
            if parsed.path == "/api/heal":
                proc_mgr.stop()
                hp = int(payload.get("port") or serve_port)
                self._send_json(200, run_heal(repo_root, state_dir, port=hp))
                return
            if parsed.path == "/api/doctor":
                self._send_json(200, run_doctor(repo_root, state_dir, str(payload.get("model") or "").strip() or None))
                return
            if parsed.path == "/api/migrate/apply":
                self._send_json(200, run_migrate(repo_root, state_dir, apply=True))
                return
            if parsed.path == "/api/tune/start":
                ok, msg = tune_mgr.start(repo_root, state_dir, payload)
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg, "sweep": tune_mgr.status()})
                return
            if parsed.path == "/api/tune/stop":
                ok, msg = tune_mgr.stop()
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg, "sweep": tune_mgr.status()})
                return
            if parsed.path == "/api/diagnostics":
                self._send_json(200, run_diagnostics(repo_root, state_dir, str(payload.get("model") or "").strip() or None))
                return
            if parsed.path == "/api/bench":
                from strata_control.ui_launched import run_quick_bench
                mt = int(payload.get("max_tokens") or 64)
                pr = str(payload.get("prompt") or "")
                self._send_json(200, run_quick_bench(serve_port, max_tokens=mt, prompt=pr))
                return
            self._send_json(404, {"error": "not found"})

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NoTensorStrata Local web dashboard launcher")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default loopback 127.0.0.1)")
    ap.add_argument("--port", type=int, default=23425, help="UI HTTP port (default 23425)")
    ap.add_argument("--serve-port", type=int, default=23420, help="Model server port (default 23420)")
    ap.add_argument("--state-dir", default=None, help="Override NOTENSOR_STATE_DIR")
    ap.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    ap.add_argument("--print-json", action="store_true", help="Print status JSON and exit")
    args = ap.parse_args(argv)

    repo_root = resolve_repo_root()
    state_dir = resolve_state_dir(args.state_dir)
    proc_mgr = ProcessManager(repo_root, state_dir)

    if args.print_json:
        print(json.dumps(build_status(repo_root, state_dir, proc_mgr, args.serve_port), indent=2))
        return 0

    handler = make_handler(repo_root, state_dir, proc_mgr, args.serve_port)
    srv = http.server.ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{srv.server_address[1]}/"
    print(f"NoTensorStrata Local UI listening on {url} (Ctrl-C to stop)", flush=True)
    if not args.no_open:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        proc_mgr.stop()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
