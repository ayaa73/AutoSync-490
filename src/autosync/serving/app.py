"""AutoSync web API + page (course requirement: "a Dockerized API exposing the core inference" and "a minimal but
functional interface").

The API does no ML itself: every job runs the same final tool as the notebook (scripts/autosync_sync.py), so the
API, the Colab step 18 and the reported tests all use one code path. Layers: data processing + model logic live in
src/autosync and scripts/, evaluation in scripts/evaluate.py, serving here.

Endpoints
  GET  /                      the browser's remembered AutoSync mode, initially User
  GET  /user                  user dashboard (upload, preview, and download)
  POST /mode                  choose User or Developer mode for this browser
  GET  /health                200 when the model files are present ({"ok": true, ...})
  GET  /api/info              readiness and retention. Developer view adds model settings, paths and thresholds.
  POST /api/sync              form fields: video (file), audio (file), use_camera_sound (true/false) -> {"job_id"}
                              Checked BEFORE the job is queued, each error is {"detail": "<one plain sentence>"}:
                              400 a file cannot be read, has no video / no audio stream, or is shorter than
                              MIN_OVERLAP_S (2 s); 413 a file is longer than AUTOSYNC_MAX_SECONDS; 503 + Retry-After
                              when AUTOSYNC_MAX_QUEUE jobs are already waiting; 429 + Retry-After over the rate limit.
                              (the probe checks need ffprobe; without it they are skipped and /api/info says so)
  GET  /api/jobs/{id}         status, friendly outcome and available media. Developer view adds full diagnostics.
  GET  /api/jobs              recent job summaries, newest first
  GET  /api/jobs/active       running job summary (or null) and the queued job summaries in start order
  POST /api/jobs/{id}/cancel  stop a queued or running sync, remove its media and keep its history
  GET  /api/jobs/{id}/media/{name}   available previews and downloads under neutral names
  POST /api/jobs/{id}/force   "Sync anyway" for a no-match result: renders the offset of the face with the highest
                              match probability. The answer stays "no match" (rate limited like POST /api/sync)
  POST /api/jobs/{id}/nudge/{direction}   render the next version using an optional step_ms
  GET  /api/jobs/{id}/files/{name}   developer: download one output video (1_BEFORE_*, 2_AFTER_*, synced.mp4, 3_ADJUSTED_*)
                              or report.json
  GET  /api/jobs/{id}/audio   the audio file as AAC (.m4a), for the page's live +/- preview
  POST /api/jobs/{id}/adjust  form field offset_s -> writes 3_ADJUSTED_by_hand_<offset>s.mp4 (the user's final touch:
                              the same shift as the tool's, with the offset the person chose with the +/- buttons)
                              (rate limited like POST /api/sync: 429 + Retry-After)
  POST /api/jobs/{id}/feedback  form fields correct (yes|no|unsure), offset_s (optional), comment (optional, <= 500
                              characters) -> appends one JSON line to AUTOSYNC_FEEDBACK_LOG: job id, UTC time, the
                              tool's decision and offset, the three fields. No file names, no IP, no media.
                              404 when AUTOSYNC_FEEDBACK_LOG is not set.
  DELETE /api/jobs/{id}       delete the uploaded files and the results now
  GET  /api/results           saved runs and their tables (validation: 6 cases, known shifts, other runs);
                              only when AUTOSYNC_RESULTS is set (serving/results.py)
  POST /api/results/open      form field run -> {"job_id"}: a saved run opened like a finished job (decision, rule,
                              BEFORE / AFTER, +/- final touch). The saved folder is only read, never changed.

Privacy: uploads and results are deleted after AUTOSYNC_KEEP_HOURS (default 6 h) or on DELETE; nothing is logged
outside the job folder. Job metadata and logs remain until the same retention limit. One job runs at a time
(one GPU / CPU); others wait in a queue. The rate limiter keeps client
IP addresses in memory only (never written to a file); the feedback log has no IP, no file names and no media.

Configuration (environment variables)
  AUTOSYNC_SYNCNET   syncnet_python folder (with data/syncnet_v2.model and the S3FD weights)  [/opt/syncnet_python]
  AUTOSYNC_CKPT      trained head, best.pt                                                     [/models/best.pt]
  AUTOSYNC_CONF      calibrator json (confidence_<TAG>.json)                                    [/models/confidence.json]
  AUTOSYNC_WORK      job folder                                                                 [/tmp/autosync_jobs]
  AUTOSYNC_MAX_MB    largest upload per file                                                    [500]
  AUTOSYNC_KEEP_HOURS                                                                           [6]
  AUTOSYNC_MODEL_NAME  shown on the page                                   [the checkpoint's folder name]
  AUTOSYNC_TOOL      the tool script (tests use a fake one)            [<repo>/scripts/autosync_sync.py]
  AUTOSYNC_ENHANCE   sound cleaner for the face model: none | dfn (22 Nov)   [none]
  AUTOSYNC_RESULTS   folders with saved runs, separated by ':' (Colab: tool_out:wild_out)   [none: page hidden]
  AUTOSYNC_MAX_SECONDS   longest video or audio file accepted, s (413 above)                    [600]
  AUTOSYNC_MAX_QUEUE     jobs allowed to wait in the queue; 0 = no limit (503 above)            [5]
  AUTOSYNC_RATE_PER_MIN  POST /api/sync + /adjust per client IP per 60 s; 0 = off (429 above)   [6]
  AUTOSYNC_FEEDBACK_LOG  .jsonl file for POST /api/jobs/{id}/feedback                 [none: feedback off]
  AUTOSYNC_PROBE     1 = check uploads with ffprobe before queueing, 0 = skip (tests with fake files)   [1]

Run:  uvicorn autosync.serving.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import collections
import json
import math
import os
import logging
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import wave
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool     # (FastAPI's own dependency) ffprobe off the event loop

from autosync import constants as C
from autosync import media
from autosync.media import MAX_SHIFT_S
from autosync.serving import results as saved
from autosync.serving.process import run_media, start_media

browser_audio = partial(media.browser_audio, runner=run_media)
shift_and_mux = partial(media.shift_and_mux, runner=run_media)

ROOT = Path(__file__).resolve().parents[3]
GUI = Path(__file__).resolve().parent
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mpg", ".mpeg", ".3gp"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma", ".mp4", ".mov", ".webm", ".amr"}
FFMPEG_MISSING = "FFmpeg is missing from the server. Install FFmpeg and add it to PATH, then try again."


def cfg(name: str, default: str) -> str:
    return os.environ.get(name, default)


MODE_COOKIE = "autosync_mode"


def _developer(request: Request) -> bool:
    return (cfg("AUTOSYNC_DEV", "") == "1" and request.cookies.get(MODE_COOKIE) == "developer"
            and request.headers.get("X-AutoSync-Mode") != "user")


def settings() -> Dict[str, str]:
    return {"syncnet": cfg("AUTOSYNC_SYNCNET", "/opt/syncnet_python"),
            "ckpt": cfg("AUTOSYNC_CKPT", "/models/best.pt"),
            "conf": cfg("AUTOSYNC_CONF", "/models/confidence.json"),
            "work": cfg("AUTOSYNC_WORK", "/tmp/autosync_jobs"),
            "tool": cfg("AUTOSYNC_TOOL", str(ROOT / "scripts" / "autosync_sync.py")),
            "max_mb": cfg("AUTOSYNC_MAX_MB", "500"),
            "results": cfg("AUTOSYNC_RESULTS", ""),
            "enhance": cfg("AUTOSYNC_ENHANCE", "none"),
            "keep_hours": cfg("AUTOSYNC_KEEP_HOURS", "6"),
            "feedback_log": cfg("AUTOSYNC_FEEDBACK_LOG", "")}


def num(name: str, default: float) -> float:
    """A number from the environment; a missing, empty or wrong value gives the default (the server still starts)."""
    try:
        v = float(os.environ.get(name, ""))
        return v if math.isfinite(v) and v >= 0 else default
    except ValueError:
        return default


def limits() -> Dict[str, float]:
    return {"max_seconds": num("AUTOSYNC_MAX_SECONDS", 600.0), "max_queue": int(num("AUTOSYNC_MAX_QUEUE", 5)),
            "rate_per_min": int(num("AUTOSYNC_RATE_PER_MIN", 6))}


def probe_state() -> Dict[str, object]:
    """Are the uploads checked with ffprobe before a job is queued? (no ffprobe: skipped, never a crash)"""
    found = shutil.which("ffprobe") is not None
    if cfg("AUTOSYNC_PROBE", "1").strip().lower() in ("0", "false", "no", "off"):
        return {"ffprobe_found": found, "upload_checks": False, "note": "off: AUTOSYNC_PROBE=0"}
    if not found:
        return {"ffprobe_found": False, "upload_checks": False,
                "note": "off: ffprobe was not found, so uploads are not checked before the job starts"}
    return {"ffprobe_found": True, "upload_checks": True, "note": "on"}


def ffprobe(path: Path) -> Optional[dict]:
    """{"video": bool, "audio": bool, "duration": seconds or None}, or None when ffprobe cannot read the file."""
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,duration",
                            "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
        if p.returncode != 0:
            return None
        info = json.loads(p.stdout or "{}")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    streams = info.get("streams") or []
    kinds = {s.get("codec_type") for s in streams}
    durs = []
    for x in [info.get("format", {}).get("duration")] + [s.get("duration") for s in streams]:
        try:
            if x is not None and math.isfinite(float(x)) and float(x) > 0:
                durs.append(float(x))
        except (TypeError, ValueError):
            pass
    if not kinds - {None}:
        return None                                             # not a media file ffprobe understands
    return {"video": "video" in kinds, "audio": "audio" in kinds, "duration": durs[0] if durs else None}


def check_upload(path: Path, kind: str, max_seconds: float):
    """Raise a plain 400 / 413 when the file cannot be used. kind: "video" or "audio"."""
    noun = "video file" if kind == "video" else "audio file"
    info = ffprobe(path)
    if info is None:
        example = ".mp4 or .mov" if kind == "video" else ".wav, .mp3 or .m4a"
        raise HTTPException(400, f"The {noun} could not be read; please upload a normal {kind} file (for example "
                                 f"{example}).")
    if not info[kind]:
        what = "no picture (no video stream)" if kind == "video" else "no sound (no audio stream)"
        raise HTTPException(400, f"The {noun} has {what}; please upload a file that contains {kind}.")
    d = info["duration"]
    if d is not None and d < C.MIN_OVERLAP_S:
        raise HTTPException(400, f"The {noun} is too short ({d:.1f} s); AutoSync needs at least "
                                 f"{C.MIN_OVERLAP_S:g} seconds.")
    if d is not None and max_seconds > 0 and d > max_seconds:
        raise HTTPException(413, f"The {noun} is too long ({d:.0f} s); this server accepts at most "
                                 f"{max_seconds:g} seconds.")


class RateLimiter:
    """Sliding window per client: at most `limit` accepted requests in any `window` seconds. In memory only (the
    client IP addresses are never written anywhere)."""

    def __init__(self, window: float = 60.0, clock=time.monotonic):
        self.window, self.clock = window, clock
        self.hits: Dict[str, "collections.deque[float]"] = {}
        self.lock = threading.Lock()

    def hit(self, key: str, limit: int) -> Optional[int]:
        """Record one request. None if allowed, else the seconds to wait (for Retry-After)."""
        if limit <= 0:
            return None
        now = self.clock()
        with self.lock:
            if len(self.hits) > 10000:                          # forget clients that have gone quiet
                self.hits = {k: q for k, q in self.hits.items() if q and now - q[-1] < self.window}
            q = self.hits.setdefault(key, collections.deque())
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= limit:
                return max(1, math.ceil(q[0] + self.window - now))
            q.append(now)
            return None


def missing_files(s: Dict[str, str]):
    need = {"trained head (AUTOSYNC_CKPT)": s["ckpt"], "calibrator (AUTOSYNC_CONF)": s["conf"],
            "SyncNet weights": str(Path(s["syncnet"]) / "data" / "syncnet_v2.model"),
            "face detector weights": str(Path(s["syncnet"]) / "detectors" / "s3fd" / "weights" / "sfd_face.pth"),
            "tool script": s["tool"]}
    return {k: v for k, v in need.items() if not Path(v).is_file()}


ACTIVE_STATUSES = {"queued", "running"}
JOB_ID = re.compile(r"[0-9a-f]{12}")
STEP_LINE = re.compile(r"^\s*(\d+)/(\d+)\s+(.+)")
LOGGER = logging.getLogger(__name__)


def _stop_tree(process: subprocess.Popen):
    process.stdin.close()
    process.wait(timeout=10)


class Jobs:
    """One FIFO worker, with atomic job snapshots and a separate append-only log per job."""

    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.lock = threading.RLock()
        self.pending: collections.deque[str] = collections.deque()
        self.worker: Optional[threading.Thread] = None
        self.processes: dict[str, subprocess.Popen] = {}
        self.closing = False
        self.rate = RateLimiter(60.0)
        self.feedback_lock = threading.Lock()

    def restore(self, work: Path):
        with self.lock:
            self.closing = False
            for path in sorted(work.glob("*/job.json")):
                jid = path.parent.name
                if not JOB_ID.fullmatch(jid) or jid in self.jobs:
                    continue
                try:
                    job = json.loads(path.read_text(encoding="utf-8"))
                    if job["id"] != jid or job["status"] not in ACTIVE_STATUSES | {
                        "done", "failed", "cancelled", "interrupted"
                    }:
                        continue
                    job["dir"] = str(path.parent)
                    log = path.with_name("job.log")
                    job["log"] = log.read_text(encoding="utf-8").splitlines() if log.is_file() else []
                    if job["log"] and job["status"] == "running":
                        job["last_log_at"] = log.stat().st_mtime
                    if job["status"] == "running":
                        self._finish(job, "interrupted", "AutoSync stopped before this job finished.")
                        self._discard_media(job)
                    elif job["status"] == "cancelled":
                        self._discard_media(job)
                    self.jobs[jid] = job
                except (OSError, TypeError, ValueError, KeyError):
                    LOGGER.warning("Could not restore AutoSync job %s", jid, exc_info=True)
            self.pending = collections.deque(
                job["id"] for job in sorted(self.jobs.values(), key=lambda job: job["created"])
                if job["status"] == "queued"
            )
            self.cleanup(float(settings()["keep_hours"]))
            self._start_locked()

    def _save(self, job: dict):
        path = Path(job["dir"]) / "job.json"
        tmp = path.with_suffix(".tmp")
        data = {key: value for key, value in job.items() if key != "log" and not key.startswith("_")}
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def _write_log(self, job: dict, line: str):
        with (Path(job["dir"]) / "job.log").open("a", encoding="utf-8") as log:
            log.write(line + "\n")
        job["log"].append(line)
        job["last_log_at"] = time.time()

    def _record_output(self, job: dict, line: str):
        self._write_log(job, line)
        match = STEP_LINE.match(line)
        if match:
            number, total, label = match.groups()
            step = {"number": int(number), "total": int(total), "text": label,
                    "started": job["last_log_at"], "finished": None}
            if job["steps"]:
                job["steps"][-1]["finished"] = step["started"]
            job["steps"].append(step)
            self._save(job)

    def _finish(self, job: dict, status: str, error: Optional[str] = None):
        now = time.time()
        job.update(status=status, finished=now, error=error)
        if job.get("started") is not None:
            job["seconds"] = round(now - job["started"], 1)
        if job.get("steps"):
            job["steps"][-1]["finished"] = now
        try:
            self._save(job)
        except OSError:
            LOGGER.exception("Could not save terminal state for AutoSync job %s", job["id"])

    def _discard_media(self, job: dict):
        for name in ("in", "out", "temp"):
            folder = Path(job["dir"]) / name
            for attempt in range(3):
                try:
                    shutil.rmtree(folder)
                    break
                except FileNotFoundError:
                    break
                except OSError:
                    if attempt == 2:
                        LOGGER.warning("Could not remove %s for AutoSync job %s", name, job["id"], exc_info=True)
                    else:
                        time.sleep(0.1)

    def _start_locked(self):
        if self.pending and not self.closing and self.worker is None:
            self.worker = threading.Thread(target=self._loop, daemon=True)
            self.worker.start()

    def waiting(self) -> int:
        with self.lock:
            return len(self.pending)

    def add(self, job: dict, max_queue: int = 0) -> bool:
        with self.lock:
            if self.closing or (max_queue > 0 and len(self.pending) >= max_queue):
                return False
            self._save(job)
            self.jobs[job["id"]] = job
            self.pending.append(job["id"])
            self._start_locked()
            return True

    def add_saved(self, job: dict, log: list[str]):
        with self.lock:
            for line in log:
                self._write_log(job, line)
            self._save(job)
            self.jobs[job["id"]] = job

    def get(self, jid: str) -> Optional[dict]:
        with self.lock:
            return self.jobs.get(jid)

    def remove(self, jid: str) -> bool:
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                return True
            if job["status"] == "running":
                return False
            if jid in self.pending:
                self.pending.remove(jid)
            self.jobs.pop(jid)
            shutil.rmtree(job["dir"], ignore_errors=True)
            return True

    def cleanup(self, keep_hours: float):
        cutoff = time.time() - keep_hours * 3600
        with self.lock:
            old = [jid for jid, job in self.jobs.items() if job["status"] not in ACTIVE_STATUSES
                   and (job.get("finished") or job["created"]) < cutoff]
            for jid in old:
                self.remove(jid)

    def cancel(self, job: dict, status: str = "cancelled") -> bool:
        with self.lock:
            jid = job["id"]
            if self.jobs.get(jid) is not job:
                return False
            if job["status"] == status:
                return True
            if job["status"] not in ACTIVE_STATUSES:
                return False
            if jid in self.pending:
                self.pending.remove(jid)
            process = self.processes.get(jid)
            if process is not None:
                _stop_tree(process)
            error = "AutoSync stopped before this job finished." if status == "interrupted" else None
            self._finish(job, status, error)
            self._discard_media(job)
            return True

    def shutdown(self):
        with self.lock:
            self.closing = True
            for jid in list(self.processes):
                try:
                    self.cancel(self.jobs[jid], "interrupted")
                except (OSError, subprocess.SubprocessError):
                    LOGGER.exception("Could not stop AutoSync job %s at shutdown", jid)
            worker = self.worker
        if worker is not None:
            worker.join(timeout=12)

    def _loop(self):
        while True:
            with self.lock:
                if not self.pending or self.closing:
                    self.worker = None
                    return
                job = self.jobs[self.pending.popleft()]
                try:
                    process = self._launch(job)
                except Exception as exc:
                    self._record_failure(job, exc)
                    continue
            self._run(job, process)

    def _launch(self, job: dict) -> subprocess.Popen:
        s = settings()
        d = Path(job["dir"]).resolve()
        out = d / "out"
        temp = d / "temp"
        temp.mkdir(exist_ok=True)
        cmd = [sys.executable, "-u", s["tool"], "--video", job["video"], "--audio", job["audio"],
               "--syncnet", s["syncnet"], "--ckpt", s["ckpt"], "--conf", s["conf"], "--out", str(out)]
        if not job["use_camera_sound"]:
            cmd.append("--no-gcc")
        if s["enhance"] not in ("", "none"):
            cmd += ["--enhance", s["enhance"]]
        job["status"], job["started"] = "running", time.time()
        self._save(job)
        env = {**os.environ, "TMP": str(temp), "TEMP": str(temp), "TMPDIR": str(temp)}
        process = start_media(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
            cwd=str(ROOT), bufsize=1, env=env,
        )
        self.processes[job["id"]] = process
        return process

    def _record_failure(self, job: dict, exc: Exception):
        msg = f"{type(exc).__name__}: {exc}".replace(str(job["dir"]), "")
        self._finish(job, "failed", _short(msg))

    def _run(self, job: dict, process: subprocess.Popen):
        last = ""
        try:
            with process.stdout:
                for raw in process.stdout:
                    line = raw.rstrip("\r\n")
                    for root in {str(job["dir"]), str(Path(job["dir"]).resolve())}:
                        line = line.replace(root + "/", "").replace(root + "\\", "").replace(root, "")
                    with self.lock:
                        if job["status"] != "running":
                            break
                        self._record_output(job, line)
                    last = line.strip() or last
            process.wait()
            with self.lock:
                if job["status"] != "running":
                    return
                rep = Path(job["dir"]) / "out" / "report.json"
                if process.returncode == 0 and rep.is_file():
                    job["report"] = json.loads(rep.read_text())
                    job["original_offset_s"] = job["report"].get("offset_s")
                    for key in ("video", "audio", "synced_video", "before_video", "after_video"):
                        if isinstance(job["report"].get(key), str):
                            job["report"][key] = Path(job["report"][key]).name
                    self._finish(job, "done")
                else:
                    self._finish(job, "failed", _short(last or f"the tool stopped (exit code {process.returncode})"))
        except Exception as exc:
            with self.lock:
                if job["status"] == "running":
                    try:
                        _stop_tree(process)
                    except (OSError, subprocess.SubprocessError):
                        LOGGER.exception("Could not stop failed AutoSync job %s", job["id"])
                    self._record_failure(job, exc)
        finally:
            process.stdin.close()
            with self.lock:
                self.processes.pop(job["id"], None)


def _short(text: str, n: int = 300) -> str:
    """One line, at most n characters."""
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n - 1] + "…"


JOBS = Jobs()


@asynccontextmanager
async def _lifespan(_app):
    jobs = JOBS
    await run_in_threadpool(jobs.restore, Path(settings()["work"]))
    try:
        yield
    finally:
        await run_in_threadpool(jobs.shutdown)


app = FastAPI(lifespan=_lifespan, title="AutoSync API", version="1.0",
              description="Is this separate audio file the sound of this video? If yes, how far is it shifted? "
                          "Returns the decision (auto / review / no match), the offset, a calibrated confidence and "
                          "BEFORE / AFTER videos.")
app.mount("/static", StaticFiles(directory=GUI / "static"), name="static")


@app.middleware("http")
async def private_diagnostics(request: Request, call_next):
    path = request.url.path.rstrip("/")
    docs = path in {"/openapi.json", "/redoc", "/docs", "/docs/oauth2-redirect"}
    dev_asset = path.startswith("/dev/")
    dev_api = path == "/api/results" or path.startswith("/api/results/") or re.match(
        r"^/api/jobs/[^/]+/(?:files|feedback)(?:/|$)", path
    )
    if (docs or dev_asset or dev_api) and not _developer(request):
        return JSONResponse({"detail": "Not found"}, status_code=404, headers={"Cache-Control": "no-store"})
    response = await call_next(request)
    if path in {"", "/user", "/dev", "/health", "/mode"} or docs or dev_asset or path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
        response.headers.add_vary_header("Cookie, X-AutoSync-Mode")
        response.headers["X-AutoSync-Mode"] = "developer" if _developer(request) else "user"
    return response


def _safe_ext(name: Optional[str], allowed) -> str:
    ext = Path(name or "").suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"file type {ext or '(none)'} not accepted; use one of {sorted(allowed)}")
    return ext


async def _save(upload: UploadFile, dst: Path, max_mb: float):
    n = 0
    with open(dst, "wb") as f:
        while True:
            chunk = await upload.read(1 << 20)
            if not chunk:
                break
            n += len(chunk)
            if n > max_mb * (1 << 20):
                raise HTTPException(413, f"{upload.filename}: larger than {max_mb:.0f} MB")
            f.write(chunk)
    if n == 0:
        raise HTTPException(400, f"{upload.filename}: empty file")


def _job_summary(job: dict, developer: bool = False) -> dict:
    jid = job["id"]
    waiting_position = JOBS.pending.index(jid) + 1 if jid in JOBS.pending else None
    running = any(other["status"] == "running" for other in JOBS.jobs.values())
    steps = job.get("steps", [])
    started = job.get("started")
    seconds = round(time.time() - started, 1) if started is not None and job["status"] == "running" else job.get("seconds")
    names = {kind: str(name or "").replace("\\", "/").rsplit("/", 1)[-1]
             for kind, name in job.get("names", {}).items()}
    return {"job_id": jid, "status": job["status"], "queue_position": waiting_position,
            "position": waiting_position + int(running) if waiting_position else (1 if job["status"] == "running" else None),
            "names": names, "sizes": job.get("sizes", {}), "created": job["created"],
            "started": started, "finished": job.get("finished"), "seconds": seconds,
            **({"current_step": dict(steps[-1]) if steps else None,
                "last_log_at": job.get("last_log_at"), "error": job.get("error")} if developer else {})}


USER_OUTCOMES = {
    "auto": ("Synced", "Synced automatically", "The audio and video line up and are ready to use."),
    "review": ("Review", "Needs a person to check",
               "We couldn't be sure the audio and video line up, so please review the result before using it."),
    "no_match": ("No match", "Not the same recording",
                 "The audio and video don't seem to belong together, so try another recording."),
}
NUDGE_STEP_S = C.FRAME_MS / 1000
NUDGE_STEPS = {
    "later-half": (-0.5, "−0.5 s"),
    "later": (-NUDGE_STEP_S, "−1 frame"),
    "later-small": (-0.01, "−10 ms"),
    "earlier-small": (0.01, "+10 ms"),
    "earlier": (NUDGE_STEP_S, "+1 frame"),
    "earlier-half": (0.5, "+0.5 s"),
}


def _nudge_buttons() -> str:
    return "\n".join(
        f'<button type="button" class="ghost" data-direction="{name}" data-d="{step}">{label}</button>'
        for name, (step, label) in NUDGE_STEPS.items()
    )


def _preview_files(job: dict) -> dict[str, Path]:
    out = Path(job["dir"]) / "out"
    choices = {}
    for name, pattern in (("before.mp4", "1_BEFORE_*.mp4"), ("after.mp4", "2_AFTER_*.mp4"), ("synced.mp4", "synced.mp4")):
        media = next((path for path in sorted(out.glob(pattern)) if path.is_file()), None)
        if media:
            choices[name] = media
    adjusted_name = (job.get("adjusted") or {}).get("file")
    if adjusted_name and (out / adjusted_name).is_file():
        choices.update({"after.mp4": out / adjusted_name, "synced.mp4": out / adjusted_name})
    return choices


def _original_offset(job: dict) -> Optional[float]:
    if "original_offset_s" in job:
        return job["original_offset_s"]
    return (job.get("report") or {}).get("offset_s")


def _best_guess(job: dict) -> Optional[float]:
    """The offset of the face track with the highest match probability, for "Sync anyway" on a no-match result."""
    report = job.get("report") or {}
    if report.get("status") != "no_match":
        return None
    tracks = [t for t in report.get("tracks") or []
              if isinstance(t.get("tau_s"), (int, float)) and isinstance(t.get("match_p"), (int, float))]
    if not tracks:
        return None
    tau = float(max(tracks, key=lambda t: t["match_p"])["tau_s"])
    return round(tau, 4) if abs(tau) <= MAX_SHIFT_S else None       # also refuses NaN


def _job_payload(job: dict, developer: bool = False) -> dict:
    out = Path(job["dir"]) / "out"
    with JOBS.lock:
        summary = _job_summary(job, developer)
        if job["status"] == "done":
            report = job.get("report") or {}
            badge, title, reason = USER_OUTCOMES.get(report.get("status"), USER_OUTCOMES["review"])
            media = _preview_files(job)
            result = {"job_id": job["id"], "status": "done", "outcome": {"badge": badge, "title": title, "reason": reason},
                      "media": list(media), "can_nudge": "after.mp4" in media and bool(job.get("video") and job.get("audio")),
                      "version": job.get("media_revision", "original"),
                      "forced": bool(job.get("forced")),
                      "can_force": (not job.get("forced") and _best_guess(job) is not None
                                    and bool(job.get("video") and job.get("audio")))}
            original = _original_offset(job) or 0
            current = (job.get("adjusted") or {}).get("offset_s", original)
            result["can_reset"] = result["can_nudge"] and current != original
            if "before.mp4" in media and job.get("video") and job.get("audio"):
                result["edit"] = {"original_s": original, "current_s": current}
            if not developer:
                return result
            summary.update(result)
            summary["nudge"] = {"step_ms": C.FRAME_MS, "total_ms": round((current - original) * 1000, 1)}
        if not developer:
            status = summary["status"]
            step = job.get("steps", [])
            number = step[-1]["number"] if step else 0
            last_activity = job.get("last_log_at") or job.get("started")
            phase = 3 if number >= 5 else 2 if number >= 2 else number
            public = {**summary, "phase": phase,
                      "taking_longer": status == "running" and last_activity is not None
                      and time.time() - last_activity >= 180}
            return public
        files = sorted(p.name for p in out.glob("*") if not p.name.startswith(".") and p.suffix in (".mp4", ".json"))
        return {**summary, "use_camera_sound": job["use_camera_sound"],
                "log": [line[-300:] for line in job["log"] if line][-40:], "full_log": list(job["log"]),
                "steps": [dict(step) for step in job.get("steps", [])], "report": job.get("report"),
                "files": files, "adjusted": job.get("adjusted"), "saved_run": job.get("saved_run")}


DECISION_RULE = [
    "auto (synced automatically): face model confidence >= face_auto AND match probability >= face_match, "
    "or camera-sound (GCC-PHAT) confidence >= gcc_auto",
    "no_match: every face's match probability < face_nomatch",
    "review (a person checks, with the best guess and the +/- buttons): everything in between, and when two faces, "
    "or a face and the camera sound, give offsets more than 2 frames (80 ms) apart",
    "face_auto is set on the Calib split so that 95 % of automatic answers are within {window} "
    "(the window of error); face_nomatch was raised by hand after the final tests, to reject more wrong audio",
]


def window_text(window_ms: float) -> str:
    """'2 frames (80 ms)' for the window of error the confidence file was fitted for (28 Nov: 80 ms; older files: 40 ms)."""
    fr = round(window_ms / C.FRAME_MS)
    return f"{fr} frame{'s' if fr != 1 else ''} ({window_ms:g} ms)"


def _job_page(jid: Optional[str]) -> str:
    return f"/?job={jid}" if jid and JOB_ID.fullmatch(jid) else "/"


def _mode_response(mode: str, destination: str) -> RedirectResponse:
    response = RedirectResponse(destination, status_code=303)
    response.set_cookie(MODE_COOKIE, mode, max_age=365 * 24 * 60 * 60, path="/", httponly=True, samesite="lax")
    return response


def _mode_return_page(request: Request) -> str:
    try:
        referrer = urlsplit(request.headers.get("referer", ""))
    except ValueError:
        return "/"
    origin = urlsplit(str(request.url))
    if (referrer.scheme, referrer.netloc) == (origin.scheme, origin.netloc) and referrer.path in {"/", "/user"}:
        return referrer.path + ("?" + referrer.query if referrer.query else "")
    return "/"


@app.get("/mode", include_in_schema=False)
def switch_mode(request: Request, selection: Optional[str] = Query(None, alias="set")):
    if selection is None:
        mode = "user" if _developer(request) else "developer"
    else:
        mode = "developer" if selection == "dev" else "user"
    if cfg("AUTOSYNC_DEV", "") != "1":
        mode = "user"
    return _mode_response(mode, _mode_return_page(request))


@app.post("/mode", include_in_schema=False)
def select_mode(mode: str = Form(...), job: Optional[str] = Form(None)):
    if mode not in {"user", "developer"}:
        raise HTTPException(400, "Unknown mode")
    if mode == "developer" and cfg("AUTOSYNC_DEV", "") != "1":
        raise HTTPException(404, "Not found")
    return _mode_response(mode, _job_page(job))


@app.get("/", response_class=HTMLResponse)
@app.get("/user", response_class=HTMLResponse, include_in_schema=False)
def page(request: Request):
    return _gui_page(_developer(request))


@app.get("/dev", include_in_schema=False)
def developer_page(job: Optional[str] = None):
    return select_mode("developer", job)


@app.get("/dev/assets/diagnostics.js", include_in_schema=False)
def developer_script():
    return FileResponse(GUI / "diagnostics.js", media_type="text/javascript")


def _gui_page(developer: bool) -> str:
    assets = {f"{name}_version": sha256((GUI / "static" / asset).read_bytes()).hexdigest()[:12]
              for name, asset in (("theme", "theme.css"), ("sync", "sync.js"))}
    progress = (GUI / "progress.html").read_text(encoding="utf-8").rstrip()
    progress = progress.replace(
        "<!-- developer log -->", '<pre id="log" tabindex="0" aria-label="Job log"></pre>' if developer else ""
    )
    preview = (GUI / "preview.html").read_text(encoding="utf-8").rstrip()
    preview = preview.replace(
        "<!-- report link -->",
        '<a id="dl_report" href="#">Download report.json</a>' if developer else "",
    )
    touch = (GUI / "touch.html").read_text(encoding="utf-8").rstrip().replace(
        "<!-- nudge buttons -->", _nudge_buttons()
    ).replace("<!-- verification note -->", '<p class="note hidden" id="t_tol"></p>' if developer else "")
    history = (GUI / "history.html").read_text(encoding="utf-8").rstrip()
    filename = "dev.html" if developer else "index.html"
    content = (GUI / filename).read_text(encoding="utf-8").rstrip().replace(
        "  <!-- job progress -->", progress
    ).replace("  <!-- video previews -->", preview).replace(
        "  <!-- final touch -->", touch
    ).replace("  <!-- job history -->", history)
    if developer:
        version = sha256((GUI / "diagnostics.js").read_bytes()).hexdigest()[:12]
        diagnostic_script = f'<script src="/dev/assets/diagnostics.js?v={version}" defer></script>'
        saved_tab = '<button type="button" id="tab_saved" aria-pressed="false">Saved results (validation)</button>'
    else:
        diagnostic_script = saved_tab = ""
    return (GUI / "dashboard.html").read_text(encoding="utf-8").format(
        **assets,
        diagnostic_script=diagnostic_script,
        mode="developer" if developer else "user",
        title="Developer tools" if developer else "Sync your video",
        subtitle="Sync a video, inspect the decision, or open a saved run." if developer
        else "Line up a separate audio recording with your video.",
        dev_badge='<span class="badge dev-badge">DEV</span>' if developer else "",
        user_pressed=str(not developer).lower(),
        developer_pressed=str(developer).lower(),
        developer_hidden="" if cfg("AUTOSYNC_DEV", "") == "1" else " hidden",
        tab_group='role="group"' if developer else 'role="tablist"',
        sync_tab='aria-pressed="true"' if developer else 'role="tab" aria-selected="true"',
        saved_tab=saved_tab,
        content=content,
    )


@app.get("/health")
def health(request: Request):
    developer = _developer(request)
    miss = missing_files(settings())
    body = {"ok": not miss, **({"missing": miss} if developer else {})}
    return JSONResponse(body, status_code=200 if not miss else 503)


@app.get("/api/info")
def info(request: Request):
    developer = _developer(request)
    s = settings()
    if not developer:
        return {"ready": not missing_files(s), "keep_hours": float(s["keep_hours"])}
    th = None
    window_ms = float(C.FRAME_MS)                          # files fitted before 28 Nov: the window was 1 frame
    try:
        c = json.loads(Path(s["conf"]).read_text())
        th = {"face_auto": c["m1"].get("theta"), "face_match": c["m1"].get("theta_match"),
              "face_nomatch": c["m1"].get("theta_nomatch"), "gcc_auto": c.get("gcc_phat", {}).get("theta")}
        window_ms = float(c["m1"].get("tol_frames", 1)) * C.FRAME_MS
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        device = "unknown"
    rule = [t.replace("{window}", window_text(window_ms)) for t in DECISION_RULE]
    return {"decision_rule": rule, "window_ms": window_ms, "results_enabled": bool(s["results"]), "sound_cleaner": s["enhance"],
            "model": os.environ.get("AUTOSYNC_MODEL_NAME") or Path(s["ckpt"]).parent.name or Path(s["ckpt"]).name, "calibrator": Path(s["conf"]).name,
            "thresholds": th, "device": device, "max_upload_mb": float(s["max_mb"]),
            "keep_hours": float(s["keep_hours"]), "missing": missing_files(s),
            "checks": probe_state(), "limits": limits(), "min_seconds": C.MIN_OVERLAP_S,
            "feedback_enabled": bool(s["feedback_log"]),
            "model_path": str(Path(s["ckpt"]).resolve()), "confidence_path": str(Path(s["conf"]).resolve())}


QUEUE_RETRY_S = 60          # Retry-After when the queue is full (a job takes about 1-3 minutes on a GPU)


def _rate_limit(request: Request):
    """429 + Retry-After when this client has sent too many POSTs in the last 60 s (AUTOSYNC_RATE_PER_MIN)."""
    limit = limits()["rate_per_min"]
    wait_s = JOBS.rate.hit(request.client.host if request.client else "unknown", limit)
    if wait_s is not None:
        raise HTTPException(429, f"Too many requests: this server accepts {limit} per minute from one computer; "
                                 f"please try again in {wait_s} seconds.", headers={"Retry-After": str(wait_s)})


def _queue_full():
    raise HTTPException(503, f"The server is busy: {JOBS.waiting()} jobs are already waiting; please try again in "
                             f"a minute.", headers={"Retry-After": str(QUEUE_RETRY_S)})


@app.post("/api/sync", status_code=202)
async def sync(request: Request,
               video: UploadFile = File(..., description="the video (its own sound, if any, is optional)"),
               audio: UploadFile = File(..., description="the separately recorded audio file"),
               use_camera_sound: bool = Form(True, description="use the video's own sound if it has one")):
    developer = _developer(request)
    _rate_limit(request)
    s = settings()
    miss = missing_files(s)
    if miss:
        detail = f"server not ready, missing: {', '.join(miss)}" if developer else "Sync is unavailable. Ask the person who set up AutoSync for help."
        raise HTTPException(503, detail)
    lim = limits()
    if lim["max_queue"] > 0 and JOBS.waiting() >= lim["max_queue"]:
        _queue_full()                                         # before the upload is written to disk
    JOBS.cleanup(float(s["keep_hours"]))
    jid = uuid.uuid4().hex[:12]
    d = Path(s["work"]).resolve() / jid
    (d / "in").mkdir(parents=True, exist_ok=True)
    try:
        vpath = d / "in" / ("video" + _safe_ext(video.filename, VIDEO_EXT))
        apath = d / "in" / ("audio" + _safe_ext(audio.filename, AUDIO_EXT))
        await _save(video, vpath, float(s["max_mb"]))
        await _save(audio, apath, float(s["max_mb"]))
        if probe_state()["upload_checks"]:
            if not developer and shutil.which("ffmpeg") is None:
                raise HTTPException(503, FFMPEG_MISSING)
            await run_in_threadpool(check_upload, vpath, "video", lim["max_seconds"])
            await run_in_threadpool(check_upload, apath, "audio", lim["max_seconds"])
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    except Exception:  # noqa: BLE001  (never a stack trace for the user)
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, "The uploaded files could not be checked; please try again with other files.")
    job = {"id": jid, "dir": str(d), "video": str(vpath), "audio": str(apath), "use_camera_sound": use_camera_sound,
           "status": "queued", "created": time.time(), "log": [], "steps": [],
           "names": {"video": video.filename, "audio": audio.filename},
           "sizes": {"video": vpath.stat().st_size, "audio": apath.stat().st_size}}
    try:
        added = JOBS.add(job, lim["max_queue"])
    except OSError as exc:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(500, "The sync could not be saved on the server.") from exc
    if not added:                                           # filled up while this upload was being checked
        shutil.rmtree(d, ignore_errors=True)
        _queue_full()
    return {"job_id": jid, "status": "queued", "poll": f"/api/jobs/{jid}"}


def _job_or_404(jid: str) -> dict:
    if not JOB_ID.fullmatch(jid):
        raise HTTPException(404, "no such job")
    job = JOBS.get(jid)
    if job is None:
        raise HTTPException(404, "no such job (finished jobs are deleted after a few hours)")
    return job


@app.get("/api/jobs")
def job_history(request: Request):
    developer = _developer(request)
    JOBS.cleanup(float(settings()["keep_hours"]))
    with JOBS.lock:
        return [_job_summary(job, developer) for job in sorted(JOBS.jobs.values(), key=lambda item: item["created"], reverse=True)]


@app.get("/api/jobs/active")
def active_jobs(request: Request):
    developer = _developer(request)
    with JOBS.lock:
        running = next((job for job in JOBS.jobs.values() if job["status"] == "running"), None)
        return {"running": _job_summary(running, developer) if running else None,
                "queued": [_job_summary(JOBS.jobs[jid], developer) for jid in JOBS.pending]}


@app.get("/api/jobs/{jid}")
def job_status(request: Request, jid: str):
    developer = _developer(request)
    return _job_payload(_job_or_404(jid), developer)


@app.post("/api/jobs/{jid}/cancel")
def job_cancel(request: Request, jid: str):
    developer = _developer(request)
    job = _job_or_404(jid)
    try:
        cancelled = JOBS.cancel(job)
    except (OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(500, "AutoSync could not stop this sync. Please try again.") from exc
    if not cancelled:
        raise HTTPException(409, "Only a queued or running sync can be stopped.")
    return _job_payload(job, developer)


@app.get("/api/jobs/{jid}/media/{name}")
def preview_media(jid: str, name: str, download: bool = False):
    job = _job_or_404(jid)
    _done_or_409(job)
    path = _preview_files(job).get(name)
    if path is None:
        raise HTTPException(404, "No such video")
    return FileResponse(path, media_type="video/mp4", filename=name if download else None)


@app.get("/api/jobs/{jid}/files/{name}")
def job_file(jid: str, name: str, download: bool = False):
    job = _job_or_404(jid)
    # a plain file name only (saved runs are opened through symlinks the server made, so no resolve() check)
    if "/" in name or "\\" in name or name.startswith(".") or "\x00" in name:
        raise HTTPException(404, "no such file")
    p = Path(job["dir"]) / "out" / name
    if not p.is_file() or p.suffix not in (".mp4", ".json"):
        raise HTTPException(404, "no such file")
    media = "video/mp4" if p.suffix == ".mp4" else "application/json"
    return FileResponse(p, media_type=media, filename=p.name if download else None)


def _done_or_409(job: dict):
    if job["status"] != "done":
        raise HTTPException(409, "the job has not finished")


@app.get("/api/jobs/{jid}/audio")
def job_audio(jid: str, direct: bool = False):
    """The audio file in a format every browser plays: the page plays it next to the muted video, moved by the
    offset the person is trying out, so each +/- press is heard at once (nothing is rendered)."""
    job = _job_or_404(jid)
    _done_or_409(job)
    if not job.get("audio"):
        raise HTTPException(404, "this run has no audio file to preview")
    recording = Path(job["audio"])
    if direct and recording.suffix.lower() == ".wav":
        try:
            with wave.open(str(recording)) as wav:
                if wav.getnframes() and wav.getsampwidth() in (1, 2, 3, 4):
                    return FileResponse(recording, media_type="audio/wav")
        except (OSError, EOFError, wave.Error):
            pass
    dst = Path(job["dir"]) / "in" / "preview_audio.m4a"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with job.setdefault("_audio_lock", threading.Lock()):
        if not dst.is_file():
            try:
                browser_audio(job["audio"], dst)
            except FileNotFoundError as exc:
                raise HTTPException(503, FFMPEG_MISSING) from exc
            except (OSError, RuntimeError, subprocess.SubprocessError):
                dst.unlink(missing_ok=True)
                raise HTTPException(422, "this audio file cannot be converted for the preview")
    return FileResponse(dst, media_type="audio/mp4")


@app.post("/api/jobs/{jid}/adjust")
def job_adjust(request: Request, jid: str,
               offset_s: float = Form(..., description="audio-file time under the first video frame, s")):
    """The user's final touch: render the video with the offset chosen by hand (+/- buttons). Same convention and
    same ffmpeg step as the tool (positive: the audio file started earlier, its start is cut)."""
    job = _job_or_404(jid)
    _done_or_409(job)
    if not (job.get("video") and job.get("audio")):
        raise HTTPException(404, "this run has no video and audio file to adjust")
    lock = job.setdefault("_adjust_lock", threading.Lock())
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "A video update is in progress.", headers={"Retry-After": "1"})
    try:
        _rate_limit(request)
        if not (abs(offset_s) <= MAX_SHIFT_S):       # also refuses NaN
            raise HTTPException(400, f"Choose an audio shift between -{MAX_SHIFT_S:g} and +{MAX_SHIFT_S:g} seconds.")
        target = round(offset_s, 4)
        digits = 3 if target == round(target, 3) else 4
        updated = _render_adjustment(job, target, digits)
        return updated if _developer(request) else {**_job_payload(job), **updated}
    finally:
        lock.release()


@app.post("/api/jobs/{jid}/nudge/{direction}")
def job_nudge(request: Request, jid: str, direction: str,
              step_ms: Optional[int] = Query(default=None, ge=1, le=5000)):
    if direction not in NUDGE_STEPS or (step_ms is not None and direction not in {"earlier", "later"}):
        raise HTTPException(404, "Unknown audio control")
    job = _job_or_404(jid)
    _done_or_409(job)
    with job.setdefault("_adjust_lock", threading.Lock()):
        if not (job.get("video") and job.get("audio") and "after.mp4" in _preview_files(job)):
            raise HTTPException(409, "This video cannot be adjusted")
        original = _original_offset(job) or 0
        current = (job.get("adjusted") or {}).get("offset_s", original)
        step, _ = NUDGE_STEPS[direction]
        if step_ms is not None:
            step = math.copysign(step_ms / 1000, step)
        target = round(current + step, 4)
        if abs(target) > MAX_SHIFT_S:
            raise HTTPException(400, "This video cannot be adjusted any further")
        _render_adjustment(job, target, digits=4)
        developer = _developer(request)
        payload = _job_payload(job, developer)
        if developer:
            payload["nudge"]["step_ms"] = round(abs(step) * 1000)
        return payload


@app.post("/api/jobs/{jid}/reset")
def job_reset(request: Request, jid: str):
    job = _job_or_404(jid)
    _done_or_409(job)
    with job.setdefault("_adjust_lock", threading.Lock()):
        with JOBS.lock:
            if JOBS.jobs.get(jid) is not job:
                raise HTTPException(404, "No such job")
            original = _original_offset(job) or 0
            if (job.get("adjusted") or {}).get("offset_s", original) != original:
                revision = uuid.uuid4().hex
                restored = {**job, "media_revision": revision}
                del restored["adjusted"]
                # Publish the original output again without encoding it a second time.
                JOBS._save(restored)
                del job["adjusted"]
                job["media_revision"] = revision
                _remove_old_adjustments(job)
            return _job_payload(job, _developer(request))


@app.post("/api/jobs/{jid}/force")
def job_force(request: Request, jid: str):
    """"Sync anyway": the person asks to see a no-match pair synced at the best guess. The decision is not changed
    (still "no match", no synced.mp4 from the tool); the best guess becomes the starting point of the +/- controls."""
    job = _job_or_404(jid)
    _done_or_409(job)
    lock = job.setdefault("_adjust_lock", threading.Lock())
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "A video update is in progress.", headers={"Retry-After": "1"})
    try:
        if job.get("forced"):
            return _job_payload(job, _developer(request))
        target = _best_guess(job)
        if target is None or not (job.get("video") and job.get("audio")):
            raise HTTPException(409, "This result cannot be synced anyway.")
        _rate_limit(request)
        out = Path(job["dir"]) / "out"
        _render_video(job, target, out / f"2_AFTER_tool_moved_audio_{target:+.3f}s_forced_NO_MATCH.mp4")
        with JOBS.lock:
            if JOBS.jobs.get(job["id"]) is not job:
                raise HTTPException(404, "No such job")
            job.pop("adjusted", None)                      # a hand-made version from before gives way to the guess
            job.update(forced=True, original_offset_s=target, media_revision=uuid.uuid4().hex)
            JOBS._write_log(job, f"synced anyway (no match): offset {target:+.3f} s")
            JOBS._save(job)
        _remove_old_adjustments(job)
        return _job_payload(job, _developer(request))
    finally:
        lock.release()


def _render_video(job: dict, offset_s: float, dst: Path):
    """The job's picture + its audio file moved by offset_s; dst appears only when it is complete."""
    pending = dst.parent / f".render-{uuid.uuid4().hex}.mp4"
    try:
        duration = (ffprobe(Path(job["audio"])) or {}).get("duration") if offset_s > 0 else None
        if duration is not None and offset_s >= duration:
            run_media(["ffmpeg", "-y", "-v", "error", "-i", job["video"], "-f", "lavfi", "-i",
                       "anullsrc=r=48000:cl=stereo", "-map", "0:v:0", "-map", "1:a:0",
                       "-c:v", "copy", "-c:a", "aac", "-shortest", str(pending)])
        else:
            shift_and_mux(job["video"], job["audio"], offset_s, pending)
        pending.replace(dst)
    except FileNotFoundError as exc:
        if shutil.which("ffmpeg") is None:
            raise HTTPException(503, FFMPEG_MISSING) from exc
        raise HTTPException(422, "Could not make the updated video. Please try again.") from exc
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise HTTPException(422, "Could not make the updated video. Please try again.") from exc
    finally:
        pending.unlink(missing_ok=True)


def _render_adjustment(job: dict, offset_s: float, digits: int = 3) -> dict:
    """Render under the job's adjustment lock and publish only the completed video."""
    out = Path(job["dir"]) / "out"
    dst = out / f"3_ADJUSTED_by_hand_{offset_s:+.{digits}f}s.mp4"
    revision = uuid.uuid4().hex
    _render_video(job, offset_s, dst)
    tool = _original_offset(job)
    adjusted = {"offset_s": offset_s, "tool_offset_s": tool,
                "change_s": None if tool is None else round(offset_s - float(tool), 3), "file": dst.name}
    with JOBS.lock:
        if JOBS.jobs.get(job["id"]) is job:
            job["adjusted"] = adjusted
            job["media_revision"] = revision
            JOBS._write_log(job, f"adjusted by hand: offset {offset_s:+.3f} s -> {dst.name}")
            JOBS._save(job)
    _remove_old_adjustments(job, keep=dst)
    return adjusted


def _remove_old_adjustments(job: dict, keep: Optional[Path] = None):
    for old in (Path(job["dir"]) / "out").glob("3_ADJUSTED_*.mp4"):
        if old != keep:
            try:
                old.unlink()
            except OSError:
                LOGGER.info("Could not remove an older render for AutoSync job %s", job["id"])


FEEDBACK_ANSWERS = ("yes", "no", "unsure")


@app.post("/api/jobs/{jid}/feedback")
def job_feedback(jid: str,
                   correct: str = Form(..., description="was the tool's answer right? yes | no | unsure"),
                 offset_s: Optional[float] = Form(None, description="the right offset, if the person knows it, s"),
                 comment: Optional[str] = Form(None, description="a short note, at most 500 characters")):
    """Optional feedback log (only when AUTOSYNC_FEEDBACK_LOG is set): one JSON line per answer. It holds the job id,
    the UTC time, the tool's decision and offset and the three fields; no file names, no IP address, no media."""
    path = settings()["feedback_log"]
    if not path:
        raise HTTPException(404, "Feedback is not turned on on this server.")
    job = _job_or_404(jid)
    _done_or_409(job)
    answer = (correct or "").strip().lower()
    if answer not in FEEDBACK_ANSWERS:
        raise HTTPException(400, "The answer must be yes, no or unsure.")
    if offset_s is not None and not (abs(offset_s) <= MAX_SHIFT_S):   # also refuses NaN
        raise HTTPException(400, f"offset_s must be between -{MAX_SHIFT_S:.0f} and +{MAX_SHIFT_S:.0f} s")
    comment = (comment or "").strip() or None
    if comment is not None and len(comment) > 500:
        raise HTTPException(400, "The comment is too long; please keep it under 500 characters.")
    rep = job.get("report") or {}
    tool_off = rep.get("offset_s")
    line = {"job_id": job["id"], "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tool_decision": rep.get("status"), "tool_match": rep.get("match"),
            "tool_offset_s": tool_off if isinstance(tool_off, (int, float)) else None,
            "correct": answer, "offset_s": None if offset_s is None else round(offset_s, 3), "comment": comment}
    try:
        with JOBS.feedback_lock:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
    except OSError:
        raise HTTPException(500, "The feedback could not be saved on the server.")
    return {"saved": True}


@app.get("/api/results")
def results_list(refresh: bool = False):
    spec = settings()["results"]
    if not spec:
        return {"enabled": False, "tables": [], "runs": []}
    try:
        window_frames = int(json.loads(Path(settings()["conf"]).read_text())["m1"].get("tol_frames", 1))
    except Exception:  # noqa: BLE001
        window_frames = 1
    return saved.list_results(spec, refresh=refresh, window_frames=window_frames)


@app.post("/api/results/open")
def results_open(run: str = Form(...), truth_s: Optional[float] = Form(None)):
    """Open a saved run like a finished job. Files are linked when supported, or copied into the job folder.
    When the run has no BEFORE / AFTER videos, they are made from its video and audio file."""
    s = settings()
    d = saved.resolve_run(s["results"], run) if s["results"] else None
    if d is None:
        raise HTTPException(404, "no such saved run")
    try:
        rep = json.loads((d / "report.json").read_text())
    except Exception:  # noqa: BLE001
        raise HTTPException(422, "this run's report.json cannot be read")
    jid = uuid.uuid4().hex[:12]
    jd = Path(s["work"]).resolve() / jid
    out = jd / "out"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(d.iterdir()):
        if f.is_file() and f.suffix in (".mp4", ".json"):
            target = out / f.name
            try:
                os.symlink(f.resolve(), target)
            except OSError:
                try:
                    os.link(f, target)
                except OSError:
                    shutil.copyfile(f, target)
    pick = lambda k: rep.get(k) if isinstance(rep.get(k), str) and Path(rep[k]).is_file() else None  # noqa: E731
    before = next(iter(sorted(d.glob("1_BEFORE_*.mp4"))), None)
    video, audio = pick("video"), pick("audio")
    if not (video and audio) and before is not None:       # the BEFORE video holds the picture and the audio file
        video = audio = str(before)
    log = [f"opened the saved run {d.name}"]
    if video and audio and before is None:
        try:
            shift_and_mux(video, audio, 0.0, out / "1_BEFORE_video_with_the_audio_file_as_given.mp4")
            if rep.get("offset_s") is not None and rep.get("status") != "no_match":
                label = "synced" if rep.get("status") == "auto" else "best_guess_NEEDS_REVIEW"
                shift_and_mux(video, audio, float(rep["offset_s"]),
                              out / f"2_AFTER_tool_moved_audio_{float(rep['offset_s']):+.3f}s_{label}.mp4")
            log.append("made the BEFORE / AFTER videos for this run")
        except (OSError, RuntimeError, subprocess.SubprocessError):
            log.append("could not make the BEFORE / AFTER videos for this run")
    for k in ("video", "audio", "synced_video", "before_video", "after_video"):
        if isinstance(rep.get(k), str):
            rep[k] = Path(rep[k]).name
    if truth_s is not None and truth_s == truth_s:
        rep["truth_s"] = round(float(truth_s), 4)
    now = time.time()
    inputs = {kind: Path(path) for kind, path in (("video", video), ("audio", audio)) if path}
    job = {"id": jid, "dir": str(jd), "video": video, "audio": audio, "use_camera_sound": None, "status": "done",
           "created": now, "finished": now, "log": [], "steps": [], "report": rep, "seconds": 0.0, "saved_run": run,
           "original_offset_s": rep.get("offset_s"),
           "names": {kind: path.name for kind, path in inputs.items()},
           "sizes": {kind: path.stat().st_size for kind, path in inputs.items()}}
    JOBS.add_saved(job, log)
    return {"job_id": jid}


@app.delete("/api/jobs/{jid}")
def job_delete(jid: str):
    _job_or_404(jid)
    if not JOBS.remove(jid):
        raise HTTPException(409, "the job is running; delete it when it has finished")
    return {"deleted": jid}
