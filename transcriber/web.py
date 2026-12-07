"""A small upload page served only to this computer. No extra dependencies."""

import json
import re
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import DATA_DIR, OUTPUT_DIR, ROOT
from .speakers import VOICEPRINT_PATH

MAX_UPLOAD_BYTES = 2 * 1024**3
UPLOAD_DIR = DATA_DIR / "uploads"
PAGE = Path(__file__).with_name("page.html")

jobs: dict[str, dict] = {}
# One job at a time: two models at once would not fit comfortably in 8 GB of memory.
worker_lock = threading.Lock()


def _run_job(job_id: str, command: list[str], upload: Path, output: Path | None) -> None:
    job = jobs[job_id]
    with worker_lock:
        job["state"] = "running"
        # A separate process frees all model memory when the job ends.
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "transcriber", *command],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,  # universal newlines also splits progress-bar updates on "\r"
            errors="replace",
        )
        for line in process.stdout:
            if line.strip():
                job["log"] = (job["log"] + [line.strip()])[-12:]
        ok = process.wait() == 0
    upload.unlink(missing_ok=True)
    if ok and output:
        job["transcript"] = (output / "transcript.md").read_text(encoding="utf-8")
    job["state"] = "done" if ok else "failed"


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: dict, status: int = 200) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def _local_host(self) -> bool:
        # Rejects other websites that point their own domain name at this computer.
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self) -> None:
        if not self._local_host():
            return self._json({"error": "forbidden"}, 403)
        path = urlparse(self.path).path
        if path == "/":
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/status":
            return self._json({"enrolled": VOICEPRINT_PATH.exists()})
        if path.startswith("/api/jobs/") and (job := jobs.get(path.rsplit("/", 1)[1])):
            return self._json(job)
        self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        # Browsers will not let another website send this custom header without permission.
        if not self._local_host() or self.headers.get("X-Transcriber") != "1":
            return self._json({"error": "forbidden"}, 403)
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path not in ("/api/enroll", "/api/transcribe"):
            return self._json({"error": "not found"}, 404)

        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_UPLOAD_BYTES:
            return self._json({"error": "File is empty or larger than 2 GB"}, 400)
        if shutil.disk_usage(ROOT).free < length + 500 * 1024**2:
            return self._json({"error": "Not enough free disk space for this upload"}, 507)

        name = Path(unquote(self.headers.get("X-Filename", "recording"))).name
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).lstrip(".-")[-80:] or "recording"
        job_id = uuid.uuid4().hex[:12]
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        upload = UPLOAD_DIR / f"{job_id}_{safe}"
        with upload.open("wb") as handle:
            remaining = length
            while remaining:
                chunk = self.rfile.read(min(remaining, 1024 * 1024))
                if not chunk:
                    upload.unlink(missing_ok=True)
                    return self._json({"error": "Upload was interrupted"}, 400)
                handle.write(chunk)
                remaining -= len(chunk)

        output = None
        if url.path == "/api/enroll":
            command = ["enroll", str(upload)]
        else:
            output = OUTPUT_DIR / f"{Path(safe).stem}_{datetime.now():%Y%m%d-%H%M%S}"
            command = ["transcribe", str(upload), "--output", str(output)]
            # "--flag=value" keeps user text from being read as another option.
            command.append(f"--language={query.get('language', 'en')}")
            command.append(f"--model={'large-v3' if query.get('model') == 'large-v3' else 'turbo'}")
            if query.get("vocab"):
                command.append(f"--vocab={query['vocab'][:800]}")

        jobs[job_id] = {
            "state": "queued",
            "log": [],
            "transcript": None,
            "saved_to": str(output) if output else None,
        }
        threading.Thread(target=_run_job, args=(job_id, command, upload, output), daemon=True).start()
        self._json({"id": job_id}, 202)

    def log_message(self, *args) -> None:
        pass


def serve(port: int) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Open http://127.0.0.1:{port} in your browser. Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
