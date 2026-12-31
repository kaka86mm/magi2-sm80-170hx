#!/usr/bin/env python3
"""MAGI-2 Studio: zero-dependency production HTTP + SSE server.

Uses only the Python 3.12 standard library. Serves the embedded single-page
Studio UI, a frozen file-queue API compatible with run_4gpu.py --serve-queue,
SSE job progress streams, upload validation, and Range-capable output serving.
"""

from __future__ import annotations

import argparse
import datetime
import hmac
import json
import mimetypes
import os
import re
import signal
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
OUTPUT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*\.(mp4|json|md)$")
UPLOAD_ID_RE = re.compile(r"^[a-f0-9]{16,64}\.(png|jpg|webp)$")

TERMINAL_STATES = {"done", "cancelled", "failed"}
VALID_PRESETS = {"quality", "balanced", "fast", "turbo", "draft"}
VALID_RESOLUTIONS = {"352p", "480p", "540p", "720p"}
VALID_ASPECT_RATIOS = {"16:9", "9:16", "4:3", "3:4", "1:1", "21:9"}

# Aligned with run_4gpu.py PRESETS (v0.7 frozen cross-worker contract).
PRESET_DEFAULTS = {
    "quality": {"resolution": "720p", "steps": 16, "fps": 12.5},
    "balanced": {"resolution": "720p", "steps": 16, "fps": 12.5},
    "fast": {"resolution": "540p", "steps": 16, "fps": 12.5},
    "turbo": {"resolution": "540p", "steps": 16, "fps": 12.5},
    "draft": {"resolution": "540p", "steps": 12, "fps": 12.5},
}

MAX_JOB_BODY_BYTES = 1024 * 1024
MAX_PENDING_JOBS = 256
MAX_SSE_CLIENTS = 64
UPLOAD_CHUNK_BYTES = 64 * 1024
STREAM_CHUNK_BYTES = 256 * 1024
SSE_POLL_SECONDS = 0.25
SSE_PING_SECONDS = 15.0
WORKER_STALE_SECONDS = 15.0
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
PATH_LIKE_KEYS = ("output_file", "meta_file", "cache_dir", "output", "image", "audio_stats_path", "path")


def _atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_json(path: Path):
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _to_epoch(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    try:
        iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        dt = datetime.datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _safe_output_name(name):
    if isinstance(name, str) and ".." not in name and OUTPUT_NAME_RE.fullmatch(name):
        return name
    return None


def _sanitize_status_for_http(d):
    """Strip absolute server filesystem paths before exposing status over HTTP."""
    if not isinstance(d, dict):
        return d
    out = dict(d)
    for key in PATH_LIKE_KEYS:
        val = out.get(key)
        if isinstance(val, str) and (val.startswith(("/", "~")) or "/" in val or "\\" in val):
            out.pop(key, None)
    cc = out.get("cond_cache")
    if isinstance(cc, dict) and "cache_dir" in cc:
        cc = dict(cc)
        cc.pop("cache_dir", None)
        out["cond_cache"] = cc
    filename = _safe_output_name(out.get("filename"))
    if filename is None:
        for key in ("output", "output_file", "meta_file"):
            raw = d.get(key)
            if isinstance(raw, str):
                cand = _safe_output_name(os.path.basename(raw))
                if cand is not None:
                    filename = cand
                    break
    if filename is not None:
        out["filename"] = filename
        out["output_url"] = f"/api/outputs/{filename}"
        if filename.endswith((".json", ".md")):
            out["meta_url"] = f"/api/outputs/{filename}"
        else:
            meta = out.get("meta_url")
            if not (isinstance(meta, str) and meta.startswith("/api/outputs/")
                    and _safe_output_name(meta[len("/api/outputs/"):])):
                out.pop("meta_url", None)
    else:
        out.pop("filename", None)
        out.pop("output_url", None)
        out.pop("meta_url", None)
    return out


def _detect_image_ext(data: bytes):
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def _content_type_for(name: str) -> str:
    ext = Path(name).suffix.lower()
    if ext == ".mp4":
        return "video/mp4"
    if ext == ".json":
        return "application/json; charset=utf-8"
    if ext == ".md":
        return "text/markdown; charset=utf-8"
    return mimetypes.guess_type(name)[0] or "application/octet-stream"


def _parse_range_header(value: str, size: int):
    """Return (start, end) for a satisfiable single byte range, "invalid"
    for a malformed/unsupported header, or "unsat" for unsatisfiable."""
    if not value:
        return None
    text = value.strip()
    if not text.lower().startswith("bytes="):
        return "invalid"
    spec = text[6:].strip()
    if "," in spec or "-" not in spec:
        return "invalid"
    start_s, end_s = spec.split("-", 1)
    start_s = start_s.strip()
    end_s = end_s.strip()
    if start_s and not (start_s.isascii() and start_s.isdigit()):
        return "invalid"
    if end_s and not (end_s.isascii() and end_s.isdigit()):
        return "invalid"
    try:
        if start_s == "":
            if end_s == "":
                return "invalid"
            suffix = int(end_s)
            if suffix <= 0 or size <= 0:
                return "unsat"
            start = max(0, size - suffix)
            end = size - 1
        else:
            start = int(start_s)
            if start < 0 or start >= size:
                return "unsat"
            if end_s == "":
                end = size - 1
            else:
                end = int(end_s)
                if end < start:
                    return "unsat"
                end = min(end, size - 1)
    except ValueError:
        return "invalid"
    if start > end:
        return "unsat"
    return (start, end)


class Magi2HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sse_sem = threading.BoundedSemaphore(MAX_SSE_CLIENTS)
        self.shutdown_event = threading.Event()

    def shutdown(self):
        self.shutdown_event.set()
        return super().shutdown()

    def server_close(self):
        self.shutdown_event.set()
        return super().server_close()


class Magi2Handler(BaseHTTPRequestHandler):
    server_version = "MAGI2Studio/0.7"
    protocol_version = "HTTP/1.1"

    def setup(self):
        self.timeout = 30.0
        super().setup()

    # ------------------------------------------------------------------ utils
    def log_message(self, fmt, *args):
        if os.environ.get("MAGI2_HTTP_LOG"):
            msg = re.sub(r"token=[^&\s]+", "token=REDACTED", fmt % args)
            print(f"[magi2-http] {self.address_string()} - {msg}", flush=True)

    def send_response(self, code, message=None):
        super().send_response(code, message)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")

    def _send_json(self, code: int, obj, extra_headers=None):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if getattr(self, "_head_only", False):
                return
            self.wfile.write(data)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def _send_error_json(self, code: int, error: str, **extra):
        payload = {"ok": False, "error": error}
        payload.update(extra)
        self._send_json(code, payload)

    def _send_html(self, html: str):
        data = html.encode("utf-8")
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            if not getattr(self, "_head_only", False):
                self.wfile.write(data)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def _drain_short(self, length: int):
        try:
            self.connection.settimeout(0.05)
        except OSError:
            return
        remaining = min(max(0, length), 1024 * 1024)
        try:
            while remaining > 0:
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:
            pass
        finally:
            try:
                self.connection.settimeout(None)
            except OSError:
                pass

    def _read_body(self, max_bytes: int):
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            self._send_error_json(501, "transfer_encoding_not_supported")
            return None
        cl = self.headers.get("Content-Length")
        if cl is None:
            self.close_connection = True
            self._send_error_json(411, "length_required")
            return None
        try:
            length = int(str(cl).strip())
        except ValueError:
            self.close_connection = True
            self._send_error_json(400, "invalid_content_length")
            return None
        if length < 0:
            self.close_connection = True
            self._send_error_json(400, "invalid_content_length")
            return None
        if length > max_bytes:
            self.close_connection = True
            self._send_json(
                413,
                {"ok": False, "error": "payload_too_large", "max_bytes": max_bytes},
                extra_headers={"Connection": "close"},
            )
            self._drain_short(length)
            return None
        if length == 0:
            return b""
        chunks = []
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, STREAM_CHUNK_BYTES))
            if not chunk:
                self.close_connection = True
                self._send_error_json(400, "incomplete_body")
                return None
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _auth_ok(self, parsed) -> bool:
        expected = self.server.api_key
        if not expected:
            return True
        expected_bytes = self.server.api_key_bytes

        def match(candidate) -> bool:
            if not isinstance(candidate, str) or candidate == "":
                return False
            try:
                return hmac.compare_digest(candidate.encode("utf-8"), expected_bytes)
            except (TypeError, ValueError):
                return False

        auth = self.headers.get("Authorization", "")
        if auth:
            parts = auth.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and match(parts[1].strip()):
                return True
        x_key = self.headers.get("X-API-Key", "")
        if match(x_key.strip()):
            return True
        method = getattr(self, "command", "GET")
        parts = [p for p in urllib.parse.unquote(parsed.path).split("/") if p]
        token_allowed = method in ("GET", "HEAD") and (
            (len(parts) == 4 and parts[0] == "api" and parts[1] == "jobs" and parts[3] == "events")
            or (len(parts) == 3 and parts[0] == "api" and parts[1] == "outputs")
        )
        if not token_allowed:
            return False
        try:
            qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        except ValueError:
            qs = {}
        for token in qs.get("token", []):
            if match(token):
                return True
        return False

    def _csrf_ok(self) -> bool:
        """Reject cross-site POSTs even when no API key is configured."""
        site = self.headers.get("Sec-Fetch-Site", "").strip().lower()
        if site == "cross-site":
            return False
        origin = self.headers.get("Origin", "").strip()
        if not origin:
            return True
        if origin.lower() == "null":
            return False
        try:
            op = urllib.parse.urlsplit(origin)
            oh = (op.hostname or "").lower()
            oport = op.port or (443 if op.scheme.lower() == "https" else 80)
            host_hdr = self.headers.get("Host", "").strip()
            hp = urllib.parse.urlsplit("//" + host_hdr)
            hh = (hp.hostname or "").lower()
            hport = hp.port or 80
        except ValueError:
            return False
        if not oh or not hh:
            return False
        if oh in LOOPBACK_HOSTS and hh in LOOPBACK_HOSTS:
            return oport == hport
        return oh == hh and oport == hport

    # ---------------------------------------------------------------- dispatch
    def do_GET(self):
        self._handle("GET")

    def do_HEAD(self):
        self._handle("HEAD")

    def do_POST(self):
        self._handle("POST")

    def do_OPTIONS(self):
        self._head_only = False
        self._send_json(405, {"ok": False, "error": "method_not_allowed"}, extra_headers={"Allow": "GET, HEAD, POST"})

    def do_PUT(self):
        self._head_only = False
        self._send_json(405, {"ok": False, "error": "method_not_allowed"}, extra_headers={"Allow": "GET, HEAD, POST"})

    def do_DELETE(self):
        self._head_only = False
        self._send_json(405, {"ok": False, "error": "method_not_allowed"}, extra_headers={"Allow": "GET, HEAD, POST"})

    def _handle(self, method: str):
        self._head_only = method == "HEAD"
        try:
            parsed = urllib.parse.urlsplit(self.path)
            path = urllib.parse.unquote(parsed.path)
            if path == "/api" or path.startswith("/api/"):
                if not self._auth_ok(parsed):
                    self._send_json(
                        401,
                        {"ok": False, "error": "unauthorized"},
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return
            if method == "POST" and not self._csrf_ok():
                self._send_error_json(403, "csrf_blocked")
                return
            self._dispatch(method, path, parsed)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            try:
                self._send_error_json(500, "internal_error")
            except Exception:
                self.close_connection = True

    def _dispatch(self, method: str, path: str, parsed):
        if method in ("GET", "HEAD"):
            if path in ("/", "/index.html"):
                self._send_html(HTML_PAGE)
                return
            if path == "/favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path == "/api/health":
                self._handle_health()
                return
            if path == "/api/jobs":
                self._handle_list_jobs(parsed)
                return
            if path.startswith("/api/jobs/"):
                rest = path[len("/api/jobs/") :]
                parts = rest.split("/")
                if len(parts) == 1 and parts[0]:
                    self._handle_get_job(parts[0])
                    return
                if len(parts) == 2 and parts[0] and parts[1] == "events":
                    self._handle_job_events(parts[0])
                    return
                self._send_error_json(404, "not_found")
                return
            if path.startswith("/api/outputs/"):
                filename = path[len("/api/outputs/") :]
                self._handle_output(filename)
                return
            self._send_error_json(404, "not_found")
            return

        if method == "POST":
            if path == "/api/uploads":
                self._handle_upload()
                return
            if path == "/api/jobs":
                self._handle_create_job()
                return
            if path.startswith("/api/jobs/"):
                rest = path[len("/api/jobs/") :]
                parts = rest.split("/")
                if len(parts) == 2 and parts[0] and parts[1] == "cancel":
                    self._handle_cancel_job(parts[0])
                    return
                self._send_error_json(404, "not_found")
                return
            self._send_error_json(404, "not_found")
            return

        self._send_error_json(405, "method_not_allowed", allow="GET, HEAD, POST")

    # ------------------------------------------------------------------ health
    def _handle_health(self):
        status_dir = self.server.status_dir
        worker = _read_json(status_dir / "_worker.json")
        if not isinstance(worker, dict):
            worker = {"state": "offline"}
        else:
            worker = _sanitize_status_for_http(worker)
        updated = _to_epoch(worker.get("updated_at"))
        worker_stale = True if updated is None else (time.time() - updated > WORKER_STALE_SECONDS)
        try:
            queue_depth = sum(1 for p in self.server.pending_dir.glob("*.json") if p.is_file())
        except OSError:
            queue_depth = 0
        try:
            running_jobs = sum(1 for p in self.server.running_dir.glob("*.json") if p.is_file())
        except OSError:
            running_jobs = 0
        uptime = max(0.0, time.time() - self.server.start_time)
        self._send_json(
            200,
            {
                "ok": True,
                "worker": worker,
                "worker_stale": bool(worker_stale),
                "queue_depth": int(queue_depth),
                "running_jobs": int(running_jobs),
                "max_upload_mb": int(self.server.max_upload_bytes // (1024 * 1024)),
                "uptime_s": round(uptime, 3),
            },
        )

    # -------------------------------------------------------------------- jobs
    def _handle_list_jobs(self, parsed=None):
        limit = 100
        if parsed is not None:
            try:
                q = urllib.parse.parse_qs(parsed.query)
                if "limit" in q:
                    limit = max(1, min(500, int(q["limit"][0])))
            except (ValueError, TypeError):
                limit = 100
        try:
            entries = []
            for p in self.server.status_dir.glob("*.json"):
                if p.name == "_worker.json":
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                if st.is_file():
                    entries.append((st.st_mtime_ns, p))
            entries.sort(key=lambda x: x[0], reverse=True)
            paths = [p for _, p in entries[: max(limit * 2, 100)]]
        except OSError:
            paths = []
        jobs = []
        for p in paths:
            obj = _read_json(p)
            if not isinstance(obj, dict):
                continue
            if "job_id" not in obj:
                obj["job_id"] = p.stem
            jobs.append(_sanitize_status_for_http(obj))
        self._send_json(200, {"jobs": jobs[:limit]})

    def _status_path(self, job_id: str) -> Path:
        return self.server.status_dir / f"{job_id}.json"

    def _handle_get_job(self, job_id: str):
        if not JOB_ID_RE.fullmatch(job_id):
            self._send_error_json(400, "invalid_job_id")
            return
        obj = _read_json(self._status_path(job_id))
        if obj is None:
            self._send_error_json(404, "not_found")
            return
        if "job_id" not in obj:
            obj["job_id"] = job_id
        self._send_json(200, _sanitize_status_for_http(obj))

    def _send_sse_headers(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.wfile.flush()

    def _handle_job_events(self, job_id: str):
        if not JOB_ID_RE.fullmatch(job_id):
            self._send_error_json(400, "invalid_job_id")
            return
        status_path = self._status_path(job_id)
        if not status_path.is_file():
            self._send_error_json(404, "not_found")
            return
        if self._head_only:
            try:
                self._send_sse_headers()
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True
            return
        if not self.server.sse_sem.acquire(blocking=False):
            self._send_error_json(503, "too_many_sse_clients")
            return

        last_sig = None
        last_emit = time.monotonic()
        seen = True
        grace_start = time.monotonic()
        try:
            self._send_sse_headers()
            while True:
                if self.server.shutdown_event.is_set():
                    break
                mtime_ns = None
                data_bytes = None
                obj = None
                try:
                    st = status_path.stat()
                    mtime_ns = st.st_mtime_ns
                    raw = status_path.read_bytes()
                    obj = json.loads(raw.decode("utf-8"))
                    if isinstance(obj, dict):
                        obj = _sanitize_status_for_http(obj)
                        data_bytes = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                    else:
                        obj = None
                    seen = True
                except (OSError, ValueError, UnicodeDecodeError):
                    obj = None
                    data_bytes = None
                    if (seen and not status_path.exists()) or (
                        not seen and time.monotonic() - grace_start >= 5.0 and not status_path.exists()
                    ):
                        try:
                            self.wfile.write(
                                b"event: error\ndata: "
                                + json.dumps({"error": "status_lost"}).encode("utf-8")
                                + b"\n\n"
                            )
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            pass
                        break
                sig = (mtime_ns, data_bytes)
                if data_bytes is not None and (last_sig is None or sig != last_sig):
                    self.wfile.write(b"data: " + data_bytes + b"\n\n")
                    self.wfile.flush()
                    last_sig = sig
                    last_emit = time.monotonic()
                    if obj is not None and str(obj.get("state", "")).lower() in TERMINAL_STATES:
                        break
                now = time.monotonic()
                if now - last_emit >= SSE_PING_SECONDS:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    last_emit = now
                time.sleep(SSE_POLL_SECONDS)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.server.sse_sem.release()
            self.close_connection = True

    def _handle_cancel_job(self, job_id: str):
        if not JOB_ID_RE.fullmatch(job_id):
            self._send_error_json(400, "invalid_job_id")
            return
        pending_path = self.server.pending_dir / f"{job_id}.json"
        status_path = self._status_path(job_id)
        running_path = self.server.running_dir / f"{job_id}.json"
        cancel_path = self.server.cancel_dir / job_id

        status_obj = _read_json(status_path)
        if status_obj is not None:
            state = str(status_obj.get("state", "")).lower()
            if state in TERMINAL_STATES:
                self._send_json(200, {"ok": True, "job_id": job_id, "already_terminal": state})
                return

        try:
            pending_path.unlink()
            removed_pending = True
        except FileNotFoundError:
            removed_pending = False
        except OSError:
            self._send_error_json(500, "cancel_failed")
            return

        if removed_pending:
            now = time.time()
            status_obj = status_obj or {}
            status_obj["job_id"] = job_id
            status_obj["state"] = "cancelled"
            status_obj.setdefault("created_at", now)
            status_obj["updated_at"] = now
            status_obj["finished_at"] = now
            status_obj["cancelled_at"] = now
            try:
                _atomic_write_json(status_path, status_obj)
            except OSError:
                self._send_error_json(500, "status_write_failed")
                return
            try:
                cancel_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._send_json(200, {"ok": True, "job_id": job_id, "cancelled": "queued"})
            return

        if status_obj is None and not running_path.is_file():
            self._send_error_json(404, "job_not_found")
            return
        try:
            _atomic_write_text(
                cancel_path,
                json.dumps({"job_id": job_id, "requested_at": time.time()}) + "\n",
            )
        except OSError:
            self._send_error_json(500, "cancel_failed")
            return
        self._send_json(
            200, {"ok": True, "job_id": job_id, "cancelled": "running", "cancel_requested": True}
        )

    def _handle_create_job(self):
        ct = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if ct != "application/json":
            self.close_connection = True
            self._send_error_json(415, "unsupported_media_type")
            return
        try:
            pending_count = sum(1 for p in self.server.pending_dir.glob("*.json") if p.is_file())
        except OSError:
            pending_count = 0
        if pending_count >= self.server.max_pending_jobs:
            self._send_error_json(429, "queue_full")
            return
        raw = self._read_body(MAX_JOB_BODY_BYTES)
        if raw is None:
            return
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_error_json(400, "invalid_json")
            return
        if not isinstance(data, dict):
            self._send_error_json(400, "invalid_body")
            return

        prompt = data.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            self._send_error_json(400, "prompt_required")
            return

        preset = data.get("preset", "balanced")
        if not isinstance(preset, str) or preset not in VALID_PRESETS:
            self._send_error_json(400, "invalid_preset")
            return
        pdef = PRESET_DEFAULTS[preset]

        if "resolution" in data and data.get("resolution") not in (None, ""):
            resolution = data.get("resolution")
            if not isinstance(resolution, str) or resolution not in VALID_RESOLUTIONS:
                self._send_error_json(400, "invalid_resolution")
                return
        else:
            resolution = pdef["resolution"]

        if "aspect_ratio" in data and data.get("aspect_ratio") not in (None, ""):
            aspect_ratio = data.get("aspect_ratio")
            if not isinstance(aspect_ratio, str) or aspect_ratio not in VALID_ASPECT_RATIOS:
                self._send_error_json(400, "invalid_aspect_ratio")
                return
        else:
            aspect_ratio = "16:9"

        if "steps" in data and data.get("steps") is not None:
            steps = data.get("steps")
            if isinstance(steps, bool) or not isinstance(steps, int) or not (4 <= steps <= 50):
                self._send_error_json(400, "invalid_steps")
                return
        else:
            steps = int(pdef["steps"])

        if "seconds" in data and data.get("seconds") is not None:
            seconds_raw = data.get("seconds")
            if isinstance(seconds_raw, bool) or not isinstance(seconds_raw, (int, float)):
                self._send_error_json(400, "invalid_seconds")
                return
            seconds = float(seconds_raw)
            if not (1.0 <= seconds <= 15.0):
                self._send_error_json(400, "invalid_seconds")
                return
        else:
            seconds = 5.0

        if "fps" in data and data.get("fps") is not None:
            fps_raw = data.get("fps")
            if isinstance(fps_raw, bool) or not isinstance(fps_raw, (int, float)):
                self._send_error_json(400, "invalid_fps")
                return
            fps = float(fps_raw)
            if not (8.0 <= fps <= 30.0):
                self._send_error_json(400, "invalid_fps")
                return
        else:
            fps = float(pdef.get("fps", 12.5))

        seed_raw = data.get("seed")
        if seed_raw is None or seed_raw == -1:
            seed = int.from_bytes(os.urandom(4), "big") & 0x7FFFFFFF
        else:
            if isinstance(seed_raw, bool) or not isinstance(seed_raw, int) or not (0 <= seed_raw <= 0x7FFFFFFF):
                self._send_error_json(400, "invalid_seed")
                return
            seed = int(seed_raw)

        if "enhance" in data and data.get("enhance") is not None:
            if not isinstance(data.get("enhance"), bool):
                self._send_error_json(400, "invalid_enhance")
                return
            enhance = bool(data.get("enhance"))
        else:
            enhance = True

        raw_image = data.get("image")
        if raw_image not in (None, ""):
            if not self.server.allow_local_paths:
                self._send_error_json(400, "raw_image_paths_disabled")
                return
            if not isinstance(raw_image, str):
                self._send_error_json(400, "invalid_image")
                return
            image_path = raw_image
        else:
            image_path = None

        upload_id = data.get("upload_id")
        if upload_id not in (None, ""):
            if not isinstance(upload_id, str) or not UPLOAD_ID_RE.fullmatch(upload_id):
                self._send_error_json(400, "invalid_upload_id")
                return
            upload_path = (self.server.uploads_dir / upload_id).resolve(strict=False)
            uploads_root = self.server.uploads_dir
            if not upload_path.is_relative_to(uploads_root) or upload_path == uploads_root or not upload_path.is_file():
                self._send_error_json(400, "upload_not_found")
                return
            image_path = str(upload_path)

        job_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        output_path = self.server.output_dir / f"{job_id}.mp4"
        now = time.time()

        item = {
            "job_id": job_id,
            "name": job_id,
            "prompt": prompt,
            "preset": preset,
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "seconds": seconds,
            "fps": fps,
            "steps": steps,
            "seed": seed,
            "enhance": enhance,
            "output": str(output_path),
        }
        if image_path is not None:
            item["image"] = image_path

        status_obj = {
            "job_id": job_id,
            "state": "queued",
            "created_at": now,
            "updated_at": now,
            "preset": preset,
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "seconds": seconds,
            "fps": fps,
            "steps": steps,
            "seed": seed,
            "enhance": enhance,
            "prompt": prompt,
            "prompt_summary": prompt[:160],
            "output": str(output_path),
            "filename": f"{job_id}.mp4",
            "has_image": bool(image_path),
        }
        if upload_id not in (None, ""):
            status_obj["upload_id"] = upload_id

        status_path = self._status_path(job_id)
        pending_path = self.server.pending_dir / f"{job_id}.json"
        try:
            _atomic_write_json(status_path, status_obj)
            _atomic_write_json(pending_path, item)
        except OSError:
            try:
                status_path.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                pending_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._send_error_json(500, "queue_write_failed")
            return

        self._send_json(
            202,
            {
                "ok": True,
                "job_id": job_id,
                "id": job_id,
                "state": "queued",
                "status": _sanitize_status_for_http(status_obj),
                "events_url": f"/api/jobs/{job_id}/events",
                "output_url": f"/api/outputs/{job_id}.mp4",
            },
        )

    # ----------------------------------------------------------------- uploads
    def _handle_upload(self):
        """Stream upload body in 64 KiB chunks straight to disk (bounded RAM)."""
        max_bytes = self.server.max_upload_bytes
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            self._send_error_json(501, "transfer_encoding_not_supported")
            return
        cl = self.headers.get("Content-Length")
        if cl is None:
            self.close_connection = True
            self._send_error_json(411, "length_required")
            return
        try:
            length = int(str(cl).strip())
        except ValueError:
            self.close_connection = True
            self._send_error_json(400, "invalid_content_length")
            return
        if length < 0:
            self.close_connection = True
            self._send_error_json(400, "invalid_content_length")
            return
        if length > max_bytes:
            self.close_connection = True
            self._send_json(
                413,
                {"ok": False, "error": "payload_too_large", "max_bytes": max_bytes},
                extra_headers={"Connection": "close"},
            )
            self._drain_short(length)
            return
        try:
            self.server.uploads_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            self._send_error_json(500, "upload_write_failed")
            return
        tmp = self.server.uploads_dir / f".upload.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp"
        ext = None
        head = b""
        total = 0
        remaining = length
        try:
            with open(tmp, "wb") as fh:
                while remaining > 0:
                    chunk = self.rfile.read(min(UPLOAD_CHUNK_BYTES, remaining))
                    if not chunk:
                        self.close_connection = True
                        self._send_error_json(400, "incomplete_body")
                        return
                    if ext is None:
                        head = (head + chunk[:12])[:12]
                        ext = _detect_image_ext(head)
                        if ext is None and len(head) >= 12:
                            self.close_connection = True
                            self._send_error_json(415, "unsupported_media_type")
                            return
                    fh.write(chunk)
                    total += len(chunk)
                    remaining -= len(chunk)
                if ext is None:
                    ext = _detect_image_ext(head)
                if ext is None:
                    self.close_connection = True
                    self._send_error_json(415, "unsupported_media_type")
                    return
                fh.flush()
                os.fsync(fh.fileno())
            upload_id = f"{uuid.uuid4().hex}.{ext}"
            os.replace(tmp, self.server.uploads_dir / upload_id)
        except OSError:
            self.close_connection = True
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            self._send_error_json(500, "upload_write_failed")
            return
        self._send_json(200, {"upload_id": upload_id, "bytes": total})

    # ----------------------------------------------------------------- outputs
    def _handle_output(self, filename: str):
        if not filename or ".." in filename or "/" in filename or "\\" in filename or not OUTPUT_NAME_RE.fullmatch(filename):
            self._send_error_json(400, "invalid_filename")
            return
        output_root = self.server.output_dir
        candidate = output_root / filename
        try:
            resolved = candidate.resolve(strict=False)
        except OSError:
            self._send_error_json(400, "invalid_filename")
            return
        if not resolved.is_relative_to(output_root) or resolved == output_root:
            self._send_error_json(400, "invalid_filename")
            return
        if not resolved.is_file():
            self._send_error_json(404, "not_found")
            return
        try:
            fh = open(resolved, "rb")
        except OSError:
            self._send_error_json(404, "not_found")
            return

        try:
            size = os.fstat(fh.fileno()).st_size
            range_header = self.headers.get("Range")
            parsed_range = _parse_range_header(range_header, size) if range_header else None
            if parsed_range in ("unsat", "invalid"):
                self._send_json(
                    416,
                    {"ok": False, "error": "range_not_satisfiable"},
                    extra_headers={"Content-Range": f"bytes */{size}", "Accept-Ranges": "bytes"},
                )
                return
            if parsed_range is None:
                start = 0
                length = size
                status_code = 200
                content_range = None
            else:
                start, end = parsed_range
                length = end - start + 1
                status_code = 206
                content_range = f"bytes {start}-{end}/{size}"
            self.send_response(status_code)
            self.send_header("Content-Type", _content_type_for(filename))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if content_range is not None:
                self.send_header("Content-Range", content_range)
            if filename.endswith((".json", ".md")):
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            if self._head_only:
                return
            fh.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fh.read(min(STREAM_CHUNK_BYTES, remaining))
                if not chunk:
                    self.close_connection = True
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except OSError:
            self.close_connection = True
        finally:
            try:
                fh.close()
            except OSError:
                pass


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MAGI-2 Studio</title>
<style>
:root{
  --bg:#0b1120; --card:#111827; --card2:#0f172a; --border:#1f2937;
  --text:#e5e7eb; --muted:#94a3b8; --accent:#38bdf8; --ok:#10b981;
  --warn:#f59e0b; --danger:#ef4444; --input:#0b1220;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:var(--bg);color:var(--text);font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;font-size:14px;line-height:1.45}
body{min-height:100vh;background:
  radial-gradient(1000px 500px at 12% -8%, rgba(56,189,248,.12), transparent 60%),
  radial-gradient(900px 500px at 100% 0%, rgba(16,185,129,.10), transparent 55%),
  var(--bg);}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;padding:18px 24px;border-bottom:1px solid var(--border);background:rgba(11,17,32,.86);position:sticky;top:0;z-index:20;backdrop-filter:blur(8px)}
.brand{display:flex;align-items:center;gap:12px}
.logo{width:42px;height:42px;border-radius:12px;display:grid;place-items:center;font-weight:800;letter-spacing:.5px;color:#0b1120;background:linear-gradient(135deg,#38bdf8,#10b981);box-shadow:0 8px 24px rgba(56,189,248,.25)}
h1{font-size:18px;margin:0;font-weight:700}
h2{font-size:15px;margin:0 0 12px 0;font-weight:650;letter-spacing:.2px}
.sub{margin:2px 0 0;color:var(--muted);font-size:12px}
.health{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:8px 12px;border:1px solid var(--border);border-radius:999px;background:var(--card);font-size:12px;color:var(--muted)}
.health b,.health span{white-space:nowrap}
.dot{width:9px;height:9px;border-radius:50%;background:#64748b;box-shadow:0 0 0 3px rgba(100,116,139,.16);display:inline-block}
.dot.ok{background:var(--ok);box-shadow:0 0 0 3px rgba(16,185,129,.18)}
.dot.warn{background:var(--warn);box-shadow:0 0 0 3px rgba(245,158,11,.18)}
.dot.info{background:var(--accent);box-shadow:0 0 0 3px rgba(56,189,248,.18)}
.dot.off{background:#64748b}
.sep{opacity:.45}
main.layout{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,.85fr);gap:18px;padding:18px 24px 0;max-width:1440px;margin:0 auto}
.card{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:18px;box-shadow:0 10px 30px rgba(0,0,0,.22)}
.composer label,.live label{display:block;font-size:12px;color:var(--muted);margin:10px 0 6px}
input,select,textarea,button{font:inherit}
input[type="text"],input[type="password"],input[type="number"],select,textarea{width:100%;background:var(--input);color:var(--text);border:1px solid var(--border);border-radius:10px;padding:10px 12px;outline:none}
input:focus,select:focus,textarea:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(56,189,248,.14)}
textarea{min-height:112px;resize:vertical}
.dropzone{margin-top:12px;border:1.5px dashed #334155;border-radius:12px;padding:12px;display:flex;flex-direction:column;align-items:center;gap:10px;text-align:center;cursor:pointer;background:var(--card2);transition:border-color .15s,background .15s}
.dropzone:hover,.dropzone.drag{border-color:var(--accent);background:rgba(56,189,248,.06)}
.dropzone img{max-width:100%;max-height:180px;border-radius:8px;border:1px solid var(--border)}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.presets{margin-top:12px}
.preset-btn{background:var(--card2);color:var(--text);border:1px solid var(--border);border-radius:999px;padding:7px 12px;cursor:pointer;font-size:12px;transition:all .15s}
.preset-btn:hover{border-color:var(--accent)}
.preset-btn.active{background:rgba(56,189,248,.14);border-color:var(--accent);color:#e0f2fe}
.grid2{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:4px}
.grid2 label{margin-top:8px}
.check{display:flex!important;align-items:center;gap:8px;margin-top:12px!important;color:var(--text)!important;cursor:pointer}
.check input{width:auto;accent-color:var(--accent)}
.primary{margin-top:14px;width:100%;background:linear-gradient(135deg,#38bdf8,#10b981);color:#07111f;border:0;border-radius:12px;padding:12px 16px;font-weight:750;cursor:pointer;box-shadow:0 10px 24px rgba(56,189,248,.18)}
.primary:disabled{opacity:.55;cursor:not-allowed}
.danger{background:rgba(239,68,68,.12);color:#fca5a5;border:1px solid rgba(239,68,68,.4);border-radius:10px;padding:8px 12px;cursor:pointer;font-size:12px}
.danger:disabled{opacity:.5;cursor:not-allowed}
.small-btn{background:var(--card2);color:var(--text);border:1px solid var(--border);border-radius:9px;padding:6px 10px;font-size:12px;cursor:pointer;text-decoration:none;display:inline-flex;align-items:center}
.small-btn:hover{border-color:var(--accent);color:#e0f2fe}
.small-btn.link{color:var(--accent)}
.error{margin-top:10px;padding:9px 11px;border:1px solid rgba(239,68,68,.4);background:rgba(239,68,68,.10);color:#fecaca;border-radius:10px;font-size:12px}
.muted{color:var(--muted)}
.small{font-size:12px}
.jobhead{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:12px}
.pill{display:inline-block;padding:3px 9px;border-radius:999px;font-size:11px;border:1px solid var(--border);background:var(--card2);color:var(--muted)}
.pill.ok{color:#a7f3d0;border-color:rgba(16,185,129,.4);background:rgba(16,185,129,.12)}
.pill.warn{color:#fde68a;border-color:rgba(245,158,11,.4);background:rgba(245,158,11,.12)}
.pill.danger{color:#fecaca;border-color:rgba(239,68,68,.4);background:rgba(239,68,68,.12)}
.pill.info{color:#bae6fd;border-color:rgba(56,189,248,.4);background:rgba(56,189,248,.12)}
.progress{height:10px;background:#0b1220;border:1px solid var(--border);border-radius:999px;overflow:hidden;margin:8px 0 14px}
#progressFill{height:100%;width:2%;background:linear-gradient(90deg,#38bdf8,#10b981);transition:width .2s ease}
.stats{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px;margin-bottom:14px}
.stat{background:var(--card2);border:1px solid var(--border);border-radius:10px;padding:8px;min-width:0}
.stat span{display:block;font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:.4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.stat b{display:block;font-size:13px;margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.badge.ok{color:#a7f3d0}
.badge.warn{color:#fde68a}
.badge.info{color:#bae6fd}
#resultBox{margin-top:18px;padding-top:16px;border-top:1px solid var(--border)}
video{width:100%;max-height:420px;background:#020617;border:1px solid var(--border);border-radius:12px;margin-bottom:10px}
.history-wrap{max-width:1440px;margin:18px auto 30px;padding:0 24px}
.history{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:12px}
.history-item{background:var(--card2);border:1px solid var(--border);border-radius:12px;padding:12px;display:flex;flex-direction:column;gap:8px;min-width:0}
.history-top{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.history-prompt{font-size:13px;color:#f1f5f9;overflow:hidden;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;word-break:break-word}
.history-actions{display:flex;gap:6px;flex-wrap:wrap;margin-top:auto}
@media (max-width:980px){
  main.layout{grid-template-columns:1fr;padding:14px}
  .history-wrap{padding:0 14px}
  .grid2{grid-template-columns:repeat(2,minmax(0,1fr))}
  .stats{grid-template-columns:repeat(2,minmax(0,1fr))}
  .topbar{padding:14px}
}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <div class="logo">M2</div>
    <div>
      <h1>MAGI-2 Studio</h1>
      <p class="sub">4-GPU W4A8 · zero-dependency production studio</p>
    </div>
  </div>
  <div class="health" id="healthBadge" title="Worker health">
    <span class="dot off" id="healthDot"></span>
    <span id="healthState">checking…</span>
    <span class="sep">·</span>
    <span id="healthVram">— MiB</span>
    <span class="sep">·</span>
    <span id="healthQueue">Queue —</span>
    <span class="sep">·</span>
    <span id="healthCache">Cond Cache —</span>
  </div>
</header>

<main class="layout">
  <section class="card composer">
    <h2>Create</h2>
    <label for="prompt">Prompt</label>
    <textarea id="prompt" placeholder="Describe the video you want to generate…"></textarea>

    <div class="dropzone" id="dropZone">
      <input type="file" id="imageFile" accept="image/png,image/jpeg,image/webp" hidden>
      <div id="dropText">Drop reference image (PNG/JPG/WEBP) or click to browse</div>
      <img id="uploadPreview" alt="Reference preview" hidden>
      <button type="button" class="small-btn" id="clearImage" hidden>Remove image</button>
    </div>

    <div class="row presets" id="presets">
      <button type="button" class="preset-btn" data-preset="quality">quality</button>
      <button type="button" class="preset-btn active" data-preset="balanced">balanced</button>
      <button type="button" class="preset-btn" data-preset="fast">fast</button>
      <button type="button" class="preset-btn" data-preset="turbo">turbo</button>
      <button type="button" class="preset-btn" data-preset="draft">draft</button>
    </div>

    <div class="grid2">
      <div>
        <label for="resolution">Resolution</label>
        <select id="resolution">
          <option value="352p">352p</option>
          <option value="480p">480p</option>
          <option value="540p">540p</option>
          <option value="720p" selected>720p</option>
        </select>
      </div>
      <div>
        <label for="aspect">Aspect</label>
        <select id="aspect">
          <option value="16:9" selected>16:9</option>
          <option value="9:16">9:16</option>
          <option value="1:1">1:1</option>
          <option value="4:3">4:3</option>
          <option value="3:4">3:4</option>
          <option value="21:9">21:9</option>
        </select>
      </div>
      <div>
        <label for="seconds">Seconds</label>
        <input type="number" id="seconds" min="1" max="15" step="0.5" value="5">
      </div>
      <div>
        <label for="steps">Steps</label>
        <input type="number" id="steps" min="4" max="50" step="1" value="16">
      </div>
      <div>
        <label for="seed">Seed (-1 random)</label>
        <input type="number" id="seed" step="1" value="-1">
      </div>
    </div>

    <label class="check" for="enhance">
      <input type="checkbox" id="enhance" checked>
      <span>Prompt Enhancer</span>
    </label>

    <label for="apiKey">API Key (optional, stored in sessionStorage)</label>
    <input type="password" id="apiKey" autocomplete="off" placeholder="Bearer token for /api/*">

    <button type="button" class="primary" id="submitBtn">Generate</button>
    <div id="formError" class="error" hidden></div>
  </section>

  <section class="card live">
    <h2>Live Job</h2>
    <div id="liveIdle" class="muted">No active job. Submit a prompt to start.</div>
    <div id="jobCard" hidden>
      <div class="jobhead">
        <span class="muted small" id="jobIdLabel"></span>
        <span class="pill info" id="jobState">queued</span>
      </div>
      <div class="progress"><div id="progressFill"></div></div>
      <div class="stats">
        <div class="stat"><span>Step</span><b id="statStep">—</b></div>
        <div class="stat"><span>ETA</span><b id="statEta">—</b></div>
        <div class="stat"><span>Cache HITs</span><b id="statCache">—</b></div>
        <div class="stat"><span>Cond Cache</span><b id="statCond" class="badge">—</b></div>
        <div class="stat"><span>Peak VRAM</span><b id="statVram">—</b></div>
      </div>
      <div id="jobError" class="error" hidden></div>
      <button type="button" class="danger" id="cancelBtn">Cancel</button>
    </div>
    <div id="resultBox" hidden>
      <h2>Result</h2>
      <video id="player" controls playsinline preload="metadata"></video>
      <div class="row">
        <a id="downloadLink" class="small-btn link" download>Download MP4</a>
      </div>
    </div>
  </section>
</main>

<section class="history-wrap card">
  <h2>History</h2>
  <div id="historyList" class="history"><div class="muted">Loading…</div></div>
</section>

<script>
(function(){
  'use strict';
  const $ = (id) => document.getElementById(id);
  const TERMINAL = ['done', 'cancelled', 'failed'];
  const PRESET_DEFAULTS = {
    quality: {resolution: '720p', steps: 16},
    balanced: {resolution: '720p', steps: 16},
    fast: {resolution: '540p', steps: 16},
    turbo: {resolution: '540p', steps: 16},
    draft: {resolution: '540p', steps: 12}
  };
  const state = {
    apiKey: sessionStorage.getItem('magi2_api_key') || '',
    preset: 'balanced',
    uploadId: null,
    uploadUrl: null,
    jobId: null,
    jobSteps: 16,
    maxUploadMb: 25,
    events: null,
    lastStatus: null
  };

  function withToken(url) {
    if (!state.apiKey) return url;
    const sep = url.indexOf('?') >= 0 ? '&' : '?';
    return url + sep + 'token=' + encodeURIComponent(state.apiKey);
  }
  function authHeaders(extra) {
    const h = Object.assign({}, extra || {});
    if (state.apiKey) {
      h['Authorization'] = 'Bearer ' + state.apiKey;
      h['X-API-Key'] = state.apiKey;
    }
    return h;
  }
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function(c){
      return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];
    });
  }
  function showError(msg) {
    const el = $('formError');
    el.textContent = String(msg || '');
    el.hidden = false;
  }
  function hideError() {
    const el = $('formError');
    el.hidden = true;
    el.textContent = '';
  }
  async function safeError(res) {
    try {
      const j = await res.json();
      return j.error || j.detail || ('HTTP ' + res.status);
    } catch (e) {
      return 'HTTP ' + res.status;
    }
  }
  async function apiFetch(url, opts) {
    const options = Object.assign({}, opts || {});
    options.headers = authHeaders(options.headers || {});
    const res = await fetch(url, options);
    if (res.status === 401) {
      showError('API key required or invalid. Enter it in the API Key field.');
      const el = $('apiKey');
      if (el) el.focus();
    }
    return res;
  }
  function fmtDuration(sec) {
    const s = Math.max(0, Math.round(Number(sec)));
    if (s >= 60) return Math.floor(s / 60) + 'm ' + (s % 60) + 's';
    return s + 's';
  }
  function fmtTime(v) {
    if (typeof v === 'number' && Number.isFinite(v)) {
      try { return new Date(v * 1000).toLocaleString(); } catch (e) { return ''; }
    }
    if (typeof v === 'string' && v) {
      const d = new Date(v);
      if (!isNaN(d.getTime())) return d.toLocaleString();
      return v;
    }
    return '';
  }
  function pickNum(obj, keys) {
    if (!obj || typeof obj !== 'object') return null;
    for (const k of keys) {
      const v = obj[k];
      if (typeof v === 'number' && Number.isFinite(v)) return v;
    }
    return null;
  }
  function fmtCondCache(v) {
    if (v === null || v === undefined || v === '') return '—';
    if (typeof v === 'number') {
      if (v >= 0 && v <= 1) return Math.round(v * 100) + '%';
      return Math.round(v) + '%';
    }
    if (typeof v === 'object') {
      if (typeof v.hit_rate === 'number') return fmtCondCache(v.hit_rate);
      if (typeof v.hits === 'number' || typeof v.misses === 'number') {
        const hits = Number(v.hits || 0);
        const misses = Number(v.misses || 0);
        const total = hits + misses;
        return total > 0 ? Math.round(hits / total * 100) + '%' : '0%';
      }
      if (typeof v.rate === 'number') return fmtCondCache(v.rate);
    }
    return String(v);
  }
  function stateClass(name) {
    if (name === 'done') return 'ok';
    if (name === 'failed') return 'danger';
    if (name === 'cancelled') return 'warn';
    return 'info';
  }

  // ---- health -------------------------------------------------------------
  function setHealth(label, baseState, vram, queue, cache, activeJob) {
    const st = String(baseState || 'offline').toLowerCase();
    $('healthState').textContent = label;
    $('healthVram').textContent = vram + ' MiB';
    $('healthQueue').textContent = 'Queue ' + queue;
    $('healthCache').textContent = 'Cond Cache ' + cache;
    const dot = $('healthDot');
    dot.className = 'dot ' + (st === 'ready' ? 'ok' : st === 'busy' ? 'warn' : st === 'sleeping' ? 'info' : 'off');
    $('healthBadge').title = activeJob ? ('Active job: ' + activeJob) : 'Worker health';
  }
  async function pollHealth() {
    try {
      const res = await fetch('/api/health', {headers: authHeaders(), cache: 'no-store'});
      if (res.status === 401) {
        setHealth('locked', 'offline', '—', '—', '—', null);
        return;
      }
      if (!res.ok) throw new Error('http ' + res.status);
      const data = await res.json();
      const w = (data && data.worker) || {state: 'offline'};
      const base = String(w.state || 'offline').toLowerCase();
      const label = data.worker_stale && base !== 'offline' ? (base + ' (stale)') : base;
      const vram = (typeof w.vram_mib === 'number') ? String(Math.round(w.vram_mib)) : (w.vram_mib != null ? String(w.vram_mib) : '—');
      const queue = (typeof data.queue_depth === 'number') ? String(data.queue_depth) : '—';
      const cache = fmtCondCache(w.cond_cache);
      if (typeof data.max_upload_mb === 'number' && data.max_upload_mb > 0) {
        state.maxUploadMb = data.max_upload_mb;
      }
      setHealth(label, base, vram, queue, cache, w.active_job || null);
    } catch (e) {
      setHealth('offline', 'offline', '—', '—', '—', null);
    }
  }

  // ---- presets / upload / submit -----------------------------------------
  function selectPreset(name, applyDefaults) {
    if (!PRESET_DEFAULTS[name]) name = 'balanced';
    state.preset = name;
    document.querySelectorAll('.preset-btn').forEach(function(btn){
      btn.classList.toggle('active', btn.dataset.preset === name);
    });
    if (applyDefaults) {
      const def = PRESET_DEFAULTS[name];
      const res = $('resolution');
      if (def.resolution) {
        const has = Array.from(res.options).some(function(o){ return o.value === def.resolution; });
        res.value = has ? def.resolution : '540p';
      }
      $('steps').value = String(def.steps);
    }
  }
  document.querySelectorAll('.preset-btn').forEach(function(btn){
    btn.addEventListener('click', function(){ selectPreset(btn.dataset.preset, true); });
  });

  const dropZone = $('dropZone');
  const fileInput = $('imageFile');
  dropZone.addEventListener('click', function(e){
    if (e.target && e.target.id === 'clearImage') return;
    fileInput.click();
  });
  dropZone.addEventListener('dragover', function(e){
    e.preventDefault();
    dropZone.classList.add('drag');
  });
  dropZone.addEventListener('dragleave', function(){ dropZone.classList.remove('drag'); });
  dropZone.addEventListener('drop', function(e){
    e.preventDefault();
    dropZone.classList.remove('drag');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  });
  fileInput.addEventListener('change', function(){
    if (fileInput.files && fileInput.files[0]) handleFile(fileInput.files[0]);
  });
  async function handleFile(file) {
    hideError();
    if (!/^image\/(png|jpeg|webp)$/.test(file.type)) {
      showError('Reference image must be PNG, JPEG, or WEBP.');
      return;
    }
    if (file.size > state.maxUploadMb * 1024 * 1024) {
      showError('Image exceeds the ' + state.maxUploadMb + ' MiB upload limit.');
      return;
    }
    if (state.uploadUrl) URL.revokeObjectURL(state.uploadUrl);
    state.uploadUrl = URL.createObjectURL(file);
    $('uploadPreview').src = state.uploadUrl;
    $('uploadPreview').hidden = false;
    $('clearImage').hidden = false;
    $('dropText').textContent = 'Uploading ' + file.name + '…';
    try {
      const res = await apiFetch('/api/uploads', {
        method: 'POST',
        headers: {'Content-Type': 'application/octet-stream'},
        body: file
      });
      if (!res.ok) throw new Error(await safeError(res));
      const data = await res.json();
      state.uploadId = data.upload_id;
      $('dropText').textContent = 'Uploaded ' + data.upload_id + ' (' + data.bytes + ' bytes)';
    } catch (err) {
      state.uploadId = null;
      $('dropText').textContent = 'Upload failed';
      showError(err.message || 'Upload failed');
    }
  }
  $('clearImage').addEventListener('click', function(e){
    e.stopPropagation();
    state.uploadId = null;
    if (state.uploadUrl) {
      URL.revokeObjectURL(state.uploadUrl);
      state.uploadUrl = null;
    }
    $('uploadPreview').hidden = true;
    $('uploadPreview').removeAttribute('src');
    $('clearImage').hidden = true;
    fileInput.value = '';
    $('dropText').textContent = 'Drop reference image (PNG/JPG/WEBP, max ' + state.maxUploadMb + ' MiB) or click to browse';
  });

  function collectFormPayload() {
    const payload = {
      prompt: $('prompt').value.trim(),
      preset: state.preset,
      resolution: $('resolution').value,
      aspect_ratio: $('aspect').value,
      seconds: parseFloat($('seconds').value),
      steps: parseInt($('steps').value, 10),
      seed: parseInt($('seed').value, 10),
      enhance: $('enhance').checked
    };
    if (state.uploadId) payload.upload_id = state.uploadId;
    return payload;
  }
  async function submitJob(payload) {
    hideError();
    if (!payload.prompt || !payload.prompt.trim()) {
      showError('Enter a prompt first.');
      $('prompt').focus();
      return;
    }
    if (!Number.isFinite(payload.seconds) || payload.seconds < 1 || payload.seconds > 15) {
      showError('Seconds must be between 1 and 15.');
      return;
    }
    if (!Number.isInteger(payload.steps) || payload.steps < 4 || payload.steps > 50) {
      showError('Steps must be an integer between 4 and 50.');
      return;
    }
    if (!Number.isInteger(payload.seed)) {
      showError('Seed must be an integer (-1 for random).');
      return;
    }
    state.jobSteps = payload.steps;
    $('submitBtn').disabled = true;
    try {
      const res = await apiFetch('/api/jobs', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload)
      });
      if (!res.ok) throw new Error(await safeError(res));
      const data = await res.json();
      watchJob(data.job_id, payload.steps);
      loadHistory();
    } catch (err) {
      showError(err.message || 'Failed to submit job');
    } finally {
      $('submitBtn').disabled = false;
    }
  }
  $('submitBtn').addEventListener('click', function(){ submitJob(collectFormPayload()); });

  // ---- live job / SSE -----------------------------------------------------
  function condCacheInfo(st) {
    if (typeof st.cond_cache_hit === 'boolean') {
      return st.cond_cache_hit ? {label: 'HIT', cls: 'ok'} : {label: 'MISS', cls: 'warn'};
    }
    const cc = st.cond_cache;
    if (typeof cc === 'boolean') return cc ? {label: 'HIT', cls: 'ok'} : {label: 'MISS', cls: 'warn'};
    if (cc && typeof cc === 'object') {
      if (typeof cc.hit === 'boolean') return cc.hit ? {label: 'HIT', cls: 'ok'} : {label: 'MISS', cls: 'warn'};
      if (typeof cc.hit_rate === 'number') return {label: Math.round((cc.hit_rate <= 1 ? cc.hit_rate : cc.hit_rate / 100) * 100) + '%', cls: cc.hit_rate > 0 ? 'ok' : 'warn'};
      const hits = Number(cc.hits || 0);
      const misses = Number(cc.misses || 0);
      if (hits + misses > 0) return {label: hits > 0 ? 'HIT' : 'MISS', cls: hits > 0 ? 'ok' : 'warn'};
    }
    if (typeof st.cond_cache_hits === 'number') {
      return st.cond_cache_hits > 0 ? {label: 'HIT', cls: 'ok'} : {label: 'MISS', cls: 'warn'};
    }
    return {label: '—', cls: ''};
  }
  function renderJob(st) {
    state.lastStatus = st;
    const rawState = String(st.state || 'queued').toLowerCase();
    const pill = $('jobState');
    pill.textContent = rawState;
    pill.className = 'pill ' + stateClass(rawState);

    const total = pickNum(st, ['total_steps', 'steps_total', 'steps']) || state.jobSteps || 0;
    let cur = pickNum(st, ['step', 'current_step', 'step_index']);
    if (cur === null) cur = 0;
    if (rawState === 'done' && total > 0) cur = total;
    $('statStep').textContent = total > 0 ? (Math.round(cur) + '/' + Math.round(total)) : '—';

    const eta = pickNum(st, ['eta_s', 'eta_seconds', 'eta']);
    $('statEta').textContent = eta !== null ? fmtDuration(eta) : '—';

    let hits = pickNum(st, ['hit_count', 'cache_hits', 'cache_hit_count', 'cache_hits_total']);
    if (hits === null && st.cache_stats && typeof st.cache_stats === 'object') {
      hits = pickNum(st.cache_stats, ['total_skips', 'hits', 'total']);
    }
    if (hits === null && st.cache && typeof st.cache === 'object') hits = pickNum(st.cache, ['hits', 'total']);
    if (hits === null && typeof st.cache_hit === 'boolean') hits = st.cache_hit ? 1 : 0;
    $('statCache').textContent = hits !== null ? String(Math.round(hits)) : '—';

    const cond = condCacheInfo(st);
    $('statCond').textContent = cond.label;
    $('statCond').className = 'badge ' + cond.cls;

    let peak = pickNum(st, ['peak_vram_mib', 'peak_vram', 'vram_mib']);
    if (peak === null) {
      const gib = pickNum(st, ['peak_vram_gib']);
      if (gib !== null) peak = gib * 1024;
    }
    $('statVram').textContent = peak !== null ? (Math.round(peak) + ' MiB') : '—';

    let pct = null;
    const prog = pickNum(st, ['progress', 'progress_pct', 'percent']);
    if (prog !== null) pct = prog <= 1 ? prog * 100 : prog;
    if (pct === null) {
      if (rawState === 'queued') pct = 1;
      else if (rawState === 'encoding') pct = 4;
      else if (rawState === 'denoising') pct = total > 0 ? 8 + 84 * Math.min(1, cur / total) : 45;
      else if (rawState === 'decoding') pct = 95;
      else if (rawState === 'done') pct = 100;
      else pct = 0;
    }
    pct = Math.max(0, Math.min(100, pct));
    $('progressFill').style.width = pct.toFixed(1) + '%';

    const jobError = $('jobError');
    const errText = st.error || st._error || '';
    if (errText) {
      jobError.textContent = String(errText);
      jobError.hidden = false;
    } else {
      jobError.hidden = true;
      jobError.textContent = '';
    }
  }
  function watchJob(jobId, steps) {
    if (state.events) {
      state.events.close();
      state.events = null;
    }
    state.jobId = jobId;
    state.jobSteps = steps || state.jobSteps;
    state.lastStatus = null;
    $('liveIdle').hidden = true;
    $('jobCard').hidden = false;
    $('resultBox').hidden = true;
    $('jobIdLabel').textContent = jobId;
    $('jobState').textContent = 'queued';
    $('jobState').className = 'pill info';
    $('progressFill').style.width = '2%';
    $('statStep').textContent = '0/' + state.jobSteps;
    $('statEta').textContent = '—';
    $('statCache').textContent = '0';
    $('statCond').textContent = '—';
    $('statCond').className = 'badge';
    $('statVram').textContent = '—';
    $('jobError').hidden = true;
    $('cancelBtn').disabled = false;

    const es = new EventSource(withToken('/api/jobs/' + encodeURIComponent(jobId) + '/events'));
    state.events = es;
    let esErrors = 0;
    es.onopen = function() { esErrors = 0; };
    es.onerror = function() {
      esErrors += 1;
      if (esErrors >= 3) {
        es.close();
        if (state.events === es) state.events = null;
        $('jobState').textContent = 'disconnected';
        $('jobState').className = 'pill danger';
        $('jobError').textContent = 'Live updates disconnected. Refresh the page to reconnect.';
        $('jobError').hidden = false;
      } else {
        $('jobState').textContent = 'reconnecting';
        $('jobState').className = 'pill warn';
      }
    };
    es.onmessage = function(ev) {
      let st;
      try { st = JSON.parse(ev.data); } catch (e) { return; }
      renderJob(st);
      const stName = String(st.state || '').toLowerCase();
      if (TERMINAL.indexOf(stName) >= 0) {
        es.close();
        if (state.events === es) state.events = null;
        $('cancelBtn').disabled = true;
        if (stName === 'done') showResult(jobId);
        loadHistory();
        pollHealth();
      }
    };
  }
  function showResult(jobId) {
    const url = withToken('/api/outputs/' + encodeURIComponent(jobId) + '.mp4');
    const player = $('player');
    player.src = url;
    try { player.load(); } catch (e) {}
    const link = $('downloadLink');
    link.href = url;
    link.setAttribute('download', jobId + '.mp4');
    $('resultBox').hidden = false;
  }
  $('cancelBtn').addEventListener('click', async function(){
    if (!state.jobId) return;
    $('cancelBtn').disabled = true;
    try {
      const res = await apiFetch('/api/jobs/' + encodeURIComponent(state.jobId) + '/cancel', {method: 'POST'});
      if (!res.ok) throw new Error(await safeError(res));
      await res.json();
    } catch (err) {
      showError(err.message || 'Cancel failed');
      $('cancelBtn').disabled = false;
    }
  });

  // ---- history ------------------------------------------------------------
  function jobToPayload(job, overrides) {
    const preset = (job && job.preset) || 'balanced';
    const def = PRESET_DEFAULTS[preset] || PRESET_DEFAULTS.balanced;
    const payload = {
      prompt: (job && (job.prompt || job.prompt_summary)) || '',
      preset: preset,
      resolution: (job && job.resolution) || def.resolution,
      aspect_ratio: (job && job.aspect_ratio) || '16:9',
      seconds: (job && typeof job.seconds === 'number') ? job.seconds : 5.0,
      steps: (job && typeof job.steps === 'number') ? job.steps : def.steps,
      seed: (job && typeof job.seed === 'number') ? job.seed : -1,
      enhance: (job && typeof job.enhance === 'boolean') ? job.enhance : true
    };
    if (job && job.upload_id) payload.upload_id = job.upload_id;
    return Object.assign(payload, overrides || {});
  }
  function fillFormFromPayload(p) {
    if (p.prompt) $('prompt').value = p.prompt;
    selectPreset(p.preset || 'balanced', false);
    if (p.resolution) {
      const res = $('resolution');
      const has = Array.from(res.options).some(function(o){ return o.value === p.resolution; });
      if (has) res.value = p.resolution;
    }
    if (p.aspect_ratio) $('aspect').value = p.aspect_ratio;
    if (typeof p.seconds === 'number') $('seconds').value = String(p.seconds);
    if (typeof p.steps === 'number') $('steps').value = String(p.steps);
    if (typeof p.seed === 'number') $('seed').value = String(p.seed);
    if (typeof p.enhance === 'boolean') $('enhance').checked = p.enhance;
  }
  function rerollJob(job) {
    const payload = jobToPayload(job, {seed: -1});
    fillFormFromPayload(payload);
    submitJob(payload);
  }
  function promoteJob(job) {
    const payload = jobToPayload(job, {preset: 'balanced', resolution: '720p', steps: 16});
    fillFormFromPayload(payload);
    submitJob(payload);
  }
  async function loadHistory() {
    try {
      const res = await fetch('/api/jobs', {headers: authHeaders(), cache: 'no-store'});
      if (!res.ok) return;
      const data = await res.json();
      renderHistory(Array.isArray(data.jobs) ? data.jobs : []);
    } catch (e) {}
  }
  function renderHistory(jobs) {
    const root = $('historyList');
    root.innerHTML = '';
    if (!jobs.length) {
      root.innerHTML = '<div class="muted">No jobs yet.</div>';
      return;
    }
    jobs.forEach(function(job){
      const el = document.createElement('div');
      el.className = 'history-item';
      const stateName = String(job.state || 'unknown').toLowerCase();
      const jobId = job.job_id || job.id || '';
      const prompt = String(job.prompt_summary || job.prompt || '(no prompt)');
      const meta = [
        job.preset,
        job.resolution,
        job.aspect_ratio,
        (job.steps ? job.steps + ' steps' : ''),
        (job.seed != null ? 'seed ' + job.seed : '')
      ].filter(Boolean).join(' · ');
      const timeStr = fmtTime(job.created_at);
      let openLink = '';
      if (stateName === 'done' && jobId) {
        const url = withToken('/api/outputs/' + encodeURIComponent(jobId) + '.mp4');
        openLink = '<a class="small-btn link" href="' + esc(url) + '" target="_blank" rel="noopener noreferrer">Open</a>';
      }
      el.innerHTML =
        '<div class="history-top">' +
          '<span class="pill ' + stateClass(stateName) + '">' + esc(stateName) + '</span>' +
          '<span class="muted small">' + esc(jobId) + '</span>' +
          '<span class="muted small">' + esc(timeStr) + '</span>' +
        '</div>' +
        '<div class="history-prompt">' + esc(prompt) + '</div>' +
        '<div class="muted small">' + esc(meta) + '</div>' +
        '<div class="history-actions">' +
          '<button type="button" class="small-btn reroll-btn">Re-roll Seed</button>' +
          '<button type="button" class="small-btn promote-btn">Promote to 720p Balanced</button>' +
          openLink +
        '</div>';
      const rerollBtn = el.querySelector('.reroll-btn');
      if (rerollBtn) rerollBtn.addEventListener('click', function(){ rerollJob(job); });
      const promoteBtn = el.querySelector('.promote-btn');
      if (promoteBtn) promoteBtn.addEventListener('click', function(){ promoteJob(job); });
      root.appendChild(el);
    });
  }

  // ---- init ---------------------------------------------------------------
  $('apiKey').value = state.apiKey;
  $('apiKey').addEventListener('input', function(e){
    state.apiKey = e.target.value.trim();
    if (state.apiKey) sessionStorage.setItem('magi2_api_key', state.apiKey);
    else sessionStorage.removeItem('magi2_api_key');
  });
  $('apiKey').addEventListener('change', function(){
    pollHealth();
    loadHistory();
  });
  selectPreset('balanced', true);
  $('aspect').value = '16:9';
  $('dropText').textContent = 'Drop reference image (PNG/JPG/WEBP, max ' + state.maxUploadMb + ' MiB) or click to browse';
  pollHealth();
  setInterval(pollHealth, 3000);
  loadHistory();
  setInterval(loadHistory, 15000);
})();
</script>
</body>
</html>
"""


def create_server(
    queue_dir,
    output_dir=None,
    host="127.0.0.1",
    port=8765,
    api_key="",
    max_upload_mb=25,
    allow_local_paths=False,
) -> ThreadingHTTPServer:
    queue_path = Path(queue_dir).expanduser().resolve()
    out_path = (Path(output_dir).expanduser() if output_dir else (queue_path / "out")).resolve()
    pending_dir = queue_path / "pending"
    done_dir = queue_path / "done"
    failed_dir = queue_path / "failed"
    status_dir = queue_path / "status"
    cancel_dir = queue_path / "cancel"
    running_dir = queue_path / "running"
    uploads_dir = queue_path / "uploads"
    for d in (pending_dir, done_dir, failed_dir, status_dir, cancel_dir, running_dir, uploads_dir, out_path):
        d.mkdir(parents=True, exist_ok=True)

    api_key = str(api_key or "")
    allow_local_paths = bool(allow_local_paths)
    if host not in ("127.0.0.1", "localhost", "::1") and not api_key:
        print(
            "[magi2-http] WARNING: bound to non-loopback address without MAGI2_HTTP_API_KEY; "
            "API endpoints are unauthenticated",
            file=sys.stderr,
            flush=True,
        )
        if allow_local_paths:
            raise ValueError(
                "refusing to start: non-loopback host with --allow-local-paths and no MAGI2_HTTP_API_KEY"
            )

    server = Magi2HTTPServer((host, int(port)), Magi2Handler)
    server.daemon_threads = True
    server.allow_reuse_address = True
    server.queue_dir = queue_path
    server.output_dir = out_path
    server.pending_dir = pending_dir
    server.done_dir = done_dir
    server.failed_dir = failed_dir
    server.status_dir = status_dir
    server.cancel_dir = cancel_dir
    server.running_dir = running_dir
    server.uploads_dir = uploads_dir.resolve()
    server.api_key = api_key
    server.api_key_bytes = api_key.encode("utf-8")
    server.max_upload_bytes = max(0, int(max_upload_mb)) * 1024 * 1024
    server.max_pending_jobs = max(1, int(os.environ.get("MAGI2_HTTP_MAX_PENDING", str(MAX_PENDING_JOBS))))
    server.allow_local_paths = allow_local_paths
    server.start_time = time.time()
    return server


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MAGI-2 Studio zero-dependency HTTP + SSE server")
    ap.add_argument("--queue-dir", default=os.environ.get("MAGI2_SERVE_QUEUE", "./magi2_queue"))
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--api-key", default=os.environ.get("MAGI2_HTTP_API_KEY", ""))
    ap.add_argument("--max-upload-mb", type=int, default=25)
    ap.add_argument("--allow-local-paths", action="store_true")
    args = ap.parse_args(argv)

    try:
        server = create_server(
            args.queue_dir,
            output_dir=args.output_dir or None,
            host=args.host,
            port=args.port,
            api_key=args.api_key,
            max_upload_mb=args.max_upload_mb,
            allow_local_paths=args.allow_local_paths,
        )
    except ValueError as exc:
        print(f"[magi2-http] {exc}", file=sys.stderr, flush=True)
        return 2

    def _handle_signal(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    host, port = server.server_address[:2]
    print(
        f"[magi2-http] MAGI-2 Studio on http://{host}:{port} | queue={server.queue_dir}",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
