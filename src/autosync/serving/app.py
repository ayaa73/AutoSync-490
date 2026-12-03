"""AutoSync web API + page (course requirement: "a Dockerized API exposing the core inference" and "a minimal but
functional interface").

The API does no ML itself: every job runs the same final tool as the notebook (scripts/autosync_sync.py), so the
API, the Colab step 18 and the reported tests all use one code path. Layers: data processing + model logic live in
src/autosync and scripts/, evaluation in scripts/evaluate.py, serving here.

Endpoints
  GET  /                      the web page (upload a video + an audio file, watch BEFORE / AFTER, download)
  GET  /dev                   the developer dashboard, when AUTOSYNC_DEV=1
  GET  /health                200 when the model files are present ({"ok": true, ...})
  GET  /api/info              model files, thresholds, window of error (window_ms: 80 from 28 Nov), device, upload checks
                              (ffprobe found?), limits, feedback on/off
  POST /api/sync              form fields: video (file), audio (file), use_camera_sound (true/false) -> {"job_id"}
                              Checked BEFORE the job is queued, each error is {"detail": "<one plain sentence>"}:
                              400 a file cannot be read, has no video / no audio stream, or is shorter than
                              MIN_OVERLAP_S (2 s); 413 a file is longer than AUTOSYNC_MAX_SECONDS; 503 + Retry-After
                              when AUTOSYNC_MAX_QUEUE jobs are already waiting; 429 + Retry-After over the rate limit.
                              (the probe checks need ffprobe; without it they are skipped and /api/info says so)
  GET  /api/jobs/{id}         {"status": queued|running|done|failed, "log": [...], "report": {...}, "files": [...],
                               "error": last non-empty line of the tool's output (<= 300 characters) when failed}
  GET  /api/jobs/{id}/files/{name}   download one output video (1_BEFORE_*, 2_AFTER_*, synced.mp4, 3_ADJUSTED_*)
                              or report.json
  GET  /api/jobs/{id}/audio   the audio file as AAC (.m4a), for live browser preview
  POST /api/jobs/{id}/adjust  form field offset_s -> writes 3_ADJUSTED_by_hand_<offset>s_<render>.mp4 (the user's final touch:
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
outside the job folder. One job runs at a time (one GPU / CPU); others wait in a queue. The rate limiter keeps client
IP addresses in memory only (never written to a file); the feedback log has no IP, no file names and no media.

Configuration (environment variables)
  AUTOSYNC_DEV       1 = enable the developer dashboard                                        [off]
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

import asyncio
import collections
import json
import math
import os
import queue
import re
import shutil
import subprocess
import wave
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool     # (FastAPI's own dependency) ffprobe off the event loop
from starlette.exceptions import HTTPException as StarletteHTTPException

from autosync import constants as C
from autosync.media import MAX_SHIFT_S, shift_and_mux
from autosync.serving import playback, results as saved
from autosync.serving.process import media_process, run_media

ROOT = Path(__file__).resolve().parents[3]
STATIC = Path(__file__).resolve().parent / "static"
PROGRESS_STEP = re.compile(r"^([1-5])/5\s")
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mpg", ".mpeg", ".3gp"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma", ".mp4", ".mov", ".webm", ".amr"}


def cfg(name: str, default: str) -> str:
    return os.environ.get(name, default)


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
    def duration(x):
        try:
            value = float(x)
            return value if math.isfinite(value) and value > 0 else None
        except (TypeError, ValueError):
            return None
    if not kinds - {None}:
        return None                                             # not a media file ffprobe understands
    container = duration(info.get("format", {}).get("duration"))
    lengths = {}
    for stream in streams:
        lengths.setdefault(stream.get("codec_type"), duration(stream.get("duration")) or container)
    return {"video": "video" in kinds, "audio": "audio" in kinds,
            "duration": container or lengths.get("video") or lengths.get("audio"),
            "video_duration": lengths.get("video"), "audio_duration": lengths.get("audio")}


def check_upload(path: Path, kind: str, max_seconds: float, customer: bool = False):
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
    stream_duration = info.get(f"{kind}_duration") or d
    if customer and stream_duration is None:
        raise HTTPException(400, f"The duration of the {noun} could not be read. Choose another file.")
    if stream_duration is not None and stream_duration < C.MIN_OVERLAP_S:
        raise HTTPException(400, f"The {noun} is too short ({stream_duration:.1f} s); AutoSync needs at least "
                                 f"{C.MIN_OVERLAP_S:g} seconds.")
    if d is not None and max_seconds > 0 and d > max_seconds:
        raise HTTPException(413, f"The {noun} is too long ({d:.0f} s); this server accepts at most "
                                 f"{max_seconds:g} seconds.")
    return stream_duration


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


class Jobs:
    """In-memory job table + one worker thread (jobs run one after another). It also holds the rate limiter, so all
    in-memory server state lives (and is reset) in one place."""

    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.lock = threading.Lock()
        self.q: "queue.Queue[str]" = queue.Queue()
        self.worker: Optional[threading.Thread] = None
        self.rate = RateLimiter(60.0)
        self.feedback_lock = threading.Lock()

    def start(self):
        with self.lock:
            if self.worker is None or not self.worker.is_alive():
                self.worker = threading.Thread(target=self._loop, daemon=True)
                self.worker.start()

    def waiting(self) -> int:
        with self.lock:
            return sum(1 for j in self.jobs.values() if j["status"] == "queued")

    def add(self, job: dict, max_queue: int = 0) -> bool:
        """Queue the job; False (not queued) when max_queue > 0 jobs are already waiting."""
        with self.lock:
            if max_queue > 0 and sum(1 for j in self.jobs.values() if j["status"] == "queued") >= max_queue:
                return False
            self.jobs[job["id"]] = job
        self.q.put(job["id"])
        self.start()
        return True

    def get(self, jid: str) -> Optional[dict]:
        with self.lock:
            return self.jobs.get(jid)

    def remove(self, jid: str):
        with self.lock:
            job = self.jobs.get(jid)
            if job is None or job["status"] == "running":
                return None
            lock = job.setdefault("_adjust_lock", threading.Lock())
            if not lock.acquire(blocking=False):
                return None
            del self.jobs[jid]
        try:
            shutil.rmtree(job["dir"], ignore_errors=True)
            return job
        finally:
            lock.release()

    def cleanup(self, keep_hours: float):
        now = time.time()
        with self.lock:
            old = [j for j, job in self.jobs.items()
                   if job["status"] in ("done", "failed") and now - job["created"] > keep_hours * 3600]
        for j in old:
            self.remove(j)

    def _loop(self):
        while True:
            jid = self.q.get()
            with self.lock:
                job = self.jobs.get(jid)
                if job is not None:
                    job["status"], job["started"] = "running", time.time()
            if job is not None:
                self._run(job)

    def _run(self, job: dict):
        s = settings()
        d = Path(job["dir"])
        out = d / "out"
        cmd = [sys.executable, "-u", s["tool"], "--video", job["video"], "--audio", job["audio"],
               "--syncnet", s["syncnet"], "--ckpt", s["ckpt"], "--conf", s["conf"], "--out", str(out)]
        if not job["use_camera_sound"]:
            cmd.append("--no-gcc")
        if s["enhance"] not in ("", "none"):
            cmd += ["--enhance", s["enhance"]]
        last = ""                                                # last non-empty line of the tool's output
        try:
            with media_process(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               cwd=str(ROOT), bufsize=1) as p:
                for line in p.stdout:
                    line = line.rstrip().replace(str(d) + "/", "").replace(str(d), "")   # no server paths
                    if line.split("\r")[-1].strip():
                        last = line.split("\r")[-1].strip()
                    if line and not line.startswith("\r"):
                        step = PROGRESS_STEP.match(line)
                        if step:
                            job["step"] = max(job.get("step", 0), int(step[1]))
                        job["log"].append(line[-300:])
                        del job["log"][:-200]
                p.wait()
            rep = out / "report.json"
            if p.returncode == 0 and rep.is_file():
                job["report"] = json.loads(rep.read_text())
                for k in ("video", "audio", "synced_video", "before_video", "after_video"):
                    if isinstance(job["report"].get(k), str):          # no server paths in the answer
                        job["report"][k] = Path(job["report"][k]).name
                job["status"] = "done"
            else:
                job["error"] = _short(last or f"the tool stopped (exit code {p.returncode})")
                job["status"] = "failed"
        except Exception as e:  # noqa: BLE001  (any failure is reported to the user, the server keeps running)
            msg = f"{type(e).__name__}: {e}".replace(str(d) + "/", "").replace(str(d), "")
            job["log"].append(_short(msg))
            job["error"], job["status"] = _short(msg), "failed"
        job["seconds"] = round(time.time() - job["started"], 1)


def _short(text: str, n: int = 300) -> str:
    """One line, at most n characters."""
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n - 1] + "…"


JOBS = Jobs()


def _clean_startup_jobs():
    s = settings()
    cutoff = time.time() - float(s["keep_hours"]) * 3600
    for directory in Path(s["work"]).glob("*"):
        if re.fullmatch(r"[0-9a-f]{12}", directory.name) and directory.is_dir() and not directory.is_symlink():
            with suppress(OSError):
                if directory.stat().st_mtime < cutoff:
                    shutil.rmtree(directory, ignore_errors=True)


@asynccontextmanager
async def _lifespan(_app):
    await run_in_threadpool(_clean_startup_jobs)
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()

    def handle_reset(active_loop, context):
        error, handle = context.get("exception"), context.get("handle")
        if (isinstance(error, ConnectionResetError) and getattr(error, "winerror", None) == 10054
                and "_ProactorBasePipeTransport._call_connection_lost" in repr(handle)):
            return
        if previous:
            previous(active_loop, context)
        else:
            active_loop.default_exception_handler(context)

    async def cleanup():
        while True:
            await asyncio.sleep(900)
            await run_in_threadpool(JOBS.cleanup, float(settings()["keep_hours"]))

    if os.name == "nt":
        loop.set_exception_handler(handle_reset)
    task = asyncio.create_task(cleanup())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        if os.name == "nt":
            loop.set_exception_handler(previous)


app = FastAPI(title="AutoSync API", version="1.0", lifespan=_lifespan,
              description="Is this separate audio file the sound of this video? If yes, how far is it shifted? "
                          "Returns the decision (auto / review / no match), the offset, a calibrated confidence and "
                          "BEFORE / AFTER videos.")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

CUSTOMER_MESSAGES = {
    "busy": "The service is busy. Please wait a moment and try again.",
    "too_big": "One of your files is too large. Please choose a smaller file.",
    "too_long": "One of your files is too long. Please choose a shorter file.",
    "too_short": "One of your files is too short. Please choose a longer recording.",
    "file_type": "Please choose a readable video and audio recording in a supported format.",
    "ffmpeg_missing": "FFmpeg is missing from the server. Install FFmpeg and add it to PATH, then try again.",
    "shift_range": f"Choose an audio shift between -{MAX_SHIFT_S:g} and +{MAX_SHIFT_S:g} seconds.",
    "media_check": "Media checking is unavailable. Make sure FFmpeg and FFprobe are installed.",
    "no_face": "We couldn’t find a face to follow. Please try a video with a clearly visible face.",
    "expired": "This job is no longer available. Please upload your files again.",
    "export_busy": "An export is already in progress. Please wait for it to finish.",
    "export_failed": "Couldn’t export this video as MP4. Try an MP4 source that uses H.264.",
    "preview_failed": "Couldn’t prepare the preview. Please try again.",
    "invalid": "Some information is missing or invalid. Check your files or shift and try again.",
    "failed": "Something went wrong with this video. Please try another file or try again.",
}


def _customer_error(detail: str, status: int = 0) -> str:
    message = detail.lower()
    if "media checking is unavailable" in message:
        return "media_check"
    if "ffmpeg is missing" in message:
        return "ffmpeg_missing"
    if "offset_s must be between" in message:
        return "shift_range"
    if status in (429, 503):
        return "busy"
    if "no such job" in message:
        return "expired"
    if "export is already in progress" in message:
        return "export_busy"
    if "export this video" in message or "clip duration could not be read" in message:
        return "export_failed"
    if "preview" in message and status in (404, 422):
        return "preview_failed"
    if status == 413:
        return "too_long" if "too long" in message else "too_big"
    if "too short" in message or "at least 2 s long" in message:
        return "too_short"
    if any(marker in message for marker in ("file type", "could not be read", "no video stream", "no audio stream", "empty file")):
        return "file_type"
    if re.search(r"no usable face|no faces? (?:found|detected)|^\s*0 face track\(s\)", message):
        return "no_face"
    return "failed"


@app.exception_handler(StarletteHTTPException)
async def _page_http_error(request: Request, exc: StarletteHTTPException):
    if request.query_params.get("view") == "customer" and request.url.path.startswith("/api/"):
        code = _customer_error(str(exc.detail), exc.status_code)
        return JSONResponse({"code": code, "message": CUSTOMER_MESSAGES[code]},
                            status_code=exc.status_code, headers=exc.headers)
    return await http_exception_handler(request, exc)


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError):
    if request.query_params.get("view") == "customer":
        return JSONResponse({"code": "invalid", "message": CUSTOMER_MESSAGES["invalid"]}, status_code=422)
    return await request_validation_exception_handler(request, exc)


@app.exception_handler(Exception)
async def _unexpected_error(request: Request, _exc: Exception):
    message = CUSTOMER_MESSAGES["failed"]
    body = {"code": "failed", "message": message} if request.query_params.get("view") == "customer" else {"detail": message}
    return JSONResponse(body, status_code=500)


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


def _developer_enabled() -> bool:
    return cfg("AUTOSYNC_DEV", "") == "1"


def _public(job: dict) -> dict:
    out = Path(job["dir"]) / "out"
    files = sorted(p.name for p in out.glob("*") if p.suffix in (".mp4", ".json")) if out.is_dir() else []
    pos = None
    if job["status"] == "queued":
        with JOBS.lock:
            waiting = [j for j in JOBS.jobs.values() if j["status"] == "queued"]
        waiting.sort(key=lambda j: j["created"])
        pos = 1 + [j["id"] for j in waiting].index(job["id"]) if job in waiting else None
    return {"job_id": job["id"], "status": job["status"], "queue_position": pos,
            "use_camera_sound": job["use_camera_sound"], "log": job["log"][-40:], "report": job.get("report"),
            "error": job.get("error"), "seconds": job.get("seconds"), "files": files, "adjusted": job.get("adjusted"),
            "saved_run": job.get("saved_run")}


DECISION_RULE = [
    "auto (synced automatically): face model confidence >= face_auto AND match probability >= face_match, "
    "or camera-sound (GCC-PHAT) confidence >= gcc_auto",
    "no_match: every face's match probability < face_nomatch",
    "review (a person checks, with the best guess and the +/- buttons): everything in between, and when two faces, "
    "or a face and the camera sound, give offsets more than 2 frames (80 ms) apart",
    "face_auto is set on the Calib split so that 95 % of automatic answers are within {window} "
    "(the window of error); face_nomatch so that at most 5 % of true pairs fall below it",
]


def window_text(window_ms: float) -> str:
    """'2 frames (80 ms)' for the window of error the confidence file was fitted for (28 Nov: 80 ms; older files: 40 ms)."""
    fr = round(window_ms / C.FRAME_MS)
    return f"{fr} frame{'s' if fr != 1 else ''} ({window_ms:g} ms)"


@app.get("/", response_class=HTMLResponse)
def page():
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/dev", response_class=HTMLResponse, include_in_schema=False)
def developer_page():
    if not _developer_enabled():
        raise HTTPException(404, "Not Found")
    return HTMLResponse((STATIC.parent / "dev.html").read_text(encoding="utf-8"),
                        headers={"Cache-Control": "no-store"})


@app.get("/health")
def health():
    miss = missing_files(settings())
    body = {"ok": not miss, "missing": miss}
    return JSONResponse(body, status_code=200 if not miss else 503)


@app.get("/api/info")
def info():
    s = settings()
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
            "feedback_enabled": bool(s["feedback_log"])}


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
    _rate_limit(request)
    s = settings()
    miss = missing_files(s)
    if miss:
        raise HTTPException(503, f"server not ready, missing: {', '.join(miss)}")
    lim = limits()
    if lim["max_queue"] > 0 and JOBS.waiting() >= lim["max_queue"]:
        _queue_full()                                         # before the upload is written to disk
    JOBS.cleanup(float(s["keep_hours"]))
    jid = uuid.uuid4().hex[:12]
    d = Path(s["work"]) / jid
    customer = request.query_params.get("view") == "customer"
    durations = {}
    try:
        (d / "in").mkdir(parents=True, exist_ok=True)
        vpath = d / "in" / ("video" + _safe_ext(video.filename, VIDEO_EXT))
        apath = d / "in" / ("audio" + _safe_ext(audio.filename, AUDIO_EXT))
        await _save(video, vpath, float(s["max_mb"]))
        await _save(audio, apath, float(s["max_mb"]))
        probe = probe_state()
        if probe["upload_checks"]:
            if customer and shutil.which("ffmpeg") is None:
                raise HTTPException(503, CUSTOMER_MESSAGES["ffmpeg_missing"])
            durations["video"] = await run_in_threadpool(check_upload, vpath, "video", lim["max_seconds"], customer)
            durations["audio"] = await run_in_threadpool(check_upload, apath, "audio", lim["max_seconds"], customer)
        elif customer and not probe["ffprobe_found"] and cfg("AUTOSYNC_PROBE", "1").strip().lower() not in ("0", "false", "no", "off"):
            raise HTTPException(503, "Media checking is unavailable. Make sure FFmpeg and FFprobe are installed.")
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    except Exception:  # noqa: BLE001  (never a stack trace for the user)
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, "The uploaded files could not be checked; please try again with other files.")
    job = {"id": jid, "dir": str(d), "video": str(vpath), "audio": str(apath), "use_camera_sound": use_camera_sound,
           "status": "queued", "created": time.time(), "log": [],
           "names": {"video": video.filename, "audio": audio.filename}, "durations": durations}
    if not JOBS.add(job, lim["max_queue"]):                  # filled up while this upload was being checked
        shutil.rmtree(d, ignore_errors=True)
        _queue_full()
    return {"job_id": jid, "status": "queued", "poll": f"/api/jobs/{jid}"}


def _job_or_404(jid: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{12}", jid):
        raise HTTPException(404, "no such job")
    job = JOBS.get(jid)
    if job is None:
        raise HTTPException(404, "no such job (finished jobs are deleted after a few hours)")
    return job


def _customer_files(job: dict) -> dict:
    out = Path(job["dir"]) / "out"
    before = next(iter(sorted(out.glob("1_BEFORE_*.mp4"))), None)
    after = out / "synced.mp4"
    if not after.is_file():
        after = next(iter(sorted(out.glob("2_AFTER_*.mp4"))), None)
    adjusted = job.get("adjusted")
    return {"before.mp4": before, "after.mp4": after,
            "shifted.mp4": out / adjusted["file"] if adjusted else None}


@app.get("/api/jobs/{jid}")
def job_status(jid: str, view: str = ""):
    job = _job_or_404(jid)
    if view == "customer" or not _developer_enabled():
        status = job["status"]
        body = {"status": status, "step": job.get("step", 0)}
        if status == "done":
            report = job.get("report") or {}
            if _customer_files(job)["after.mp4"] is not None and report.get("offset_s") is not None:
                body["shift_ms"] = round(report["offset_s"] * 1000)
                duration = job.get("durations", {}).get("video")
                body["max_shift_ms"] = int(min(duration or MAX_SHIFT_S, MAX_SHIFT_S) * 1000)
                body["names"] = {kind: str(name or "").replace("\\", "/").rsplit("/", 1)[-1]
                                 for kind, name in job.get("names", {}).items()}
            else:
                body.update(status="failed", code=_customer_error(str(report.get("reason", ""))))
        elif status == "failed":
            lines = [job.get("error") or "", *reversed(job["log"][:])]
            code = next((code for line in lines if (code := _customer_error(line)) != "failed"), "failed")
            body["code"] = code
        if body["status"] == "failed":
            body["message"] = CUSTOMER_MESSAGES[body["code"]]
        return body
    body = _public(job)
    if view == "developer":
        body["log"] = job["log"][:]
    return body


@app.get("/api/jobs/{jid}/files/{name}")
def job_file(jid: str, name: str, download: bool = False, view: str = "", render: Optional[str] = None):
    job = _job_or_404(jid)
    if view == "customer" or not _developer_enabled():
        _done_or_409(job)
        if name == "preview.mp4":
            source = _customer_files(job)["after.mp4"]
            if source is None:
                raise HTTPException(404, "The video preview is unavailable.")
            path = Path(job["dir"]) / "in" / "preview-video.mp4"
            with job.setdefault("_video_lock", threading.Lock()):
                if not path.is_file():
                    try:
                        playback.preview_video(source, path)
                    except (OSError, RuntimeError, subprocess.SubprocessError):
                        _discard(path)
                        raise HTTPException(422, "The video preview could not be prepared. Please try again.")
        elif name == "original.mp4" and job.get("video"):
            path = Path(job["video"])
            return FileResponse(path, headers={"Cache-Control": "no-store"})
        elif name == "shifted.mp4" and render is not None:
            if not re.fullmatch(r"[0-9a-f]{32}", render):
                raise HTTPException(404, "no such file")
            out = Path(job["dir"]) / "out"
            path = next(out.glob(f"3_ADJUSTED_by_hand_*_{render}.mp4"), None)
        else:
            path = _customer_files(job).get(name)
        if path is None or not path.is_file():
            raise HTTPException(404, "no such file")
        return FileResponse(path, media_type="video/mp4", filename="synced-video.mp4" if download else None,
                            headers={"Cache-Control": "no-store"})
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


def _discard(path: Path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass  # A Windows media stream can keep the file open until the browser releases it.


@app.get("/api/jobs/{jid}/audio")
def job_audio(jid: str, view: str = "", transcode: bool = False):
    """The audio file in a format every browser plays: the page plays it next to the muted video, moved by the
    offset the person is trying out, so each +/- press is heard at once (nothing is rendered)."""
    job = _job_or_404(jid)
    _done_or_409(job)
    if not job.get("audio"):
        raise HTTPException(404, "this run has no audio file to preview")
    source = Path(job["audio"])
    if view == "customer" and not transcode and source.suffix.lower() == ".wav":
        # PCM WAV already plays in browsers and supports seeking by byte range.
        try:
            with wave.open(str(source)) as recording:
                if recording.getsampwidth() in (1, 2, 3, 4) and recording.getnframes():
                    return FileResponse(source, media_type="audio/wav", headers={"Cache-Control": "no-store"})
        except (OSError, EOFError, wave.Error):
            pass
    dst = Path(job["dir"]) / "in" / "preview_audio.m4a"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with job.setdefault("_audio_lock", threading.Lock()):
        if not dst.is_file():
            try:
                playback.preview_audio(str(source), dst)
            except (OSError, RuntimeError, subprocess.SubprocessError):
                _discard(dst)
                raise HTTPException(422, "this audio file cannot be converted for the preview")
    return FileResponse(dst, media_type="audio/mp4")


@app.post("/api/jobs/{jid}/adjust")
def job_adjust(request: Request, jid: str,
               offset_s: float = Form(..., description="audio-file time under the first video frame, s"),
               view: str = ""):
    """The user's final touch: render the video with the offset chosen by hand (+/- buttons). Same convention and
    same ffmpeg step as the tool (positive: the audio file started earlier, its start is cut)."""
    job = _job_or_404(jid)
    _done_or_409(job)
    if not (job.get("video") and job.get("audio")):
        raise HTTPException(404, "this run has no video and audio file to adjust")
    out = Path(job["dir"]) / "out"
    render = uuid.uuid4().hex
    lock = job.setdefault("_adjust_lock", threading.Lock())
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "An export is already in progress. Please wait for it to finish.",
                            headers={"Retry-After": "1"})
    try:
        _rate_limit(request)
        if not (abs(offset_s) <= MAX_SHIFT_S):       # also refuses NaN
            raise HTTPException(400, f"offset_s must be between -{MAX_SHIFT_S:.0f} and +{MAX_SHIFT_S:.0f} s")
        offset_s = round(offset_s, 3)
        # Keep serving the current render until the browser has had a chance to switch.
        current = (job.get("adjusted") or {}).get("file")
        for old in out.glob("3_ADJUSTED_*.mp4"):
            if old.name != current:
                _discard(old)
        pending = out.parent / f".adjusting-{render}.mp4"
        try:
            durations = job.setdefault("durations", {})
            for kind in ("video", "audio"):
                if not durations.get(kind):
                    info = ffprobe(Path(job[kind])) or {}
                    durations[kind] = info.get(f"{kind}_duration") or info.get("duration")
            if not all(durations.values()):
                raise HTTPException(422, "The clip duration could not be read. Try uploading the files again.")
            dst = out / f"3_ADJUSTED_by_hand_{offset_s:+.3f}s_{render}.mp4"
            playback.export_video(job["video"], job["audio"], offset_s, durations["video"], durations["audio"], pending)
            pending.replace(dst)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            _discard(pending)
            if isinstance(error, FileNotFoundError) and shutil.which("ffmpeg") is None:
                raise HTTPException(503, CUSTOMER_MESSAGES["ffmpeg_missing"])
            raise HTTPException(422, "Couldn’t export this video as MP4. Try an MP4 source that uses H.264.")
        tool = (job.get("report") or {}).get("offset_s")
        adjusted = {"offset_s": offset_s, "tool_offset_s": tool,
                    "change_s": None if tool is None else round(offset_s - float(tool), 3), "file": dst.name}
        job["adjusted"] = adjusted
        job["log"].append(f"adjusted by hand: offset {offset_s:+.3f} s -> {dst.name}")
    finally:
        lock.release()
    return {"shift_ms": round(offset_s * 1000), "render": render} if view == "customer" else adjusted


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
    """Open a saved run like a finished job. Its files are linked into a job folder when supported; when the run has no
    BEFORE / AFTER videos (e.g. step 18b), they are made from its video and audio file."""
    s = settings()
    d = saved.resolve_run(s["results"], run) if s["results"] else None
    if d is None:
        raise HTTPException(404, "no such saved run")
    try:
        rep = json.loads((d / "report.json").read_text())
    except Exception:  # noqa: BLE001
        raise HTTPException(422, "this run's report.json cannot be read")
    jid = uuid.uuid4().hex[:12]
    jd = Path(s["work"]) / jid
    out = jd / "out"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(d.iterdir()):
        if f.is_file() and f.suffix in (".mp4", ".json"):
            target = out / f.name
            try:
                os.symlink(f, target)
            except OSError as error:
                if getattr(error, "winerror", None) != 1314:
                    raise
                shutil.copyfile(f, target)
    pick = lambda k: rep.get(k) if isinstance(rep.get(k), str) and Path(rep[k]).is_file() else None  # noqa: E731
    before = next(iter(sorted(d.glob("1_BEFORE_*.mp4"))), None)
    video, audio = pick("video"), pick("audio")
    if not (video and audio) and before is not None:       # the BEFORE video holds the picture and the audio file
        video = audio = str(before)
    log = [f"opened the saved run {d.name}"]
    if video and audio and before is None:
        try:
            shift_and_mux(video, audio, 0.0, out / "1_BEFORE_video_with_the_audio_file_as_given.mp4", runner=run_media)
            if rep.get("offset_s") is not None and rep.get("status") != "no_match":
                label = "synced" if rep.get("status") == "auto" else "best_guess_NEEDS_REVIEW"
                shift_and_mux(video, audio, float(rep["offset_s"]),
                              out / f"2_AFTER_tool_moved_audio_{float(rep['offset_s']):+.3f}s_{label}.mp4", runner=run_media)
            log.append("made the BEFORE / AFTER videos for this run")
        except (OSError, RuntimeError, subprocess.SubprocessError):
            log.append("could not make the BEFORE / AFTER videos for this run")
    for k in ("video", "audio", "synced_video", "before_video", "after_video"):
        if isinstance(rep.get(k), str):
            rep[k] = Path(rep[k]).name
    if truth_s is not None and truth_s == truth_s:
        rep["truth_s"] = round(float(truth_s), 4)
    job = {"id": jid, "dir": str(jd), "video": video, "audio": audio, "use_camera_sound": None, "status": "done",
           "created": time.time(), "log": log, "report": rep, "seconds": 0.0, "saved_run": run}
    with JOBS.lock:
        JOBS.jobs[jid] = job
    return {"job_id": jid}


@app.delete("/api/jobs/{jid}")
def job_delete(jid: str):
    job = _job_or_404(jid)
    if job["status"] == "running":
        raise HTTPException(409, "the job is running; delete it when it has finished")
    if JOBS.remove(jid) is None:
        raise HTTPException(409, "The job is busy. Please wait and try again.")
    return {"deleted": jid}
