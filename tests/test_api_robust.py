"""(23 Nov, step 20-API) A more robust web API: upload checks before queueing (400 / 413), a full queue (503), the
rate limit (429), the "error" field of failed jobs, the optional feedback log and scripts/load_test.py.
Same fake-tool setup as tests/test_api.py: no SyncNet, no GPU, no model weights. Tiny media made with ffmpeg."""
import importlib.util
import json
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

# FAKE_MODE (env, inherited by the tool's process): "" = a good run, "fail" = long output then exit 1,
# "silent" = exit 3 with no output. FAKE_SLEEP = seconds to wait first (to keep jobs in the queue).
FAKE_TOOL = r'''
import argparse, json, os, sys, time
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("--video", "--audio", "--syncnet", "--ckpt", "--conf", "--out"):
    ap.add_argument(k)
ap.add_argument("--no-gcc", action="store_true")
ap.add_argument("--enhance", default="none")
a = ap.parse_args()
time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
mode = os.environ.get("FAKE_MODE", "")
if mode == "fail":
    print("1/5 converting")
    print("2/5 finding faces")
    print("RuntimeError: the face detector stopped " + "x" * 500)
    print("")
    print("   ")
    sys.exit(1)
if mode == "silent":
    sys.exit(3)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
print("1/5 converting"); print("5/5 deciding")
(out / "1_BEFORE_video_with_the_audio_file_as_given.mp4").write_bytes(b"before")
(out / "synced.mp4").write_bytes(b"synced")
rep = {"match": "yes", "status": "auto", "offset_s": 2.0, "confidence": 0.93, "method": "face model (track 0)",
       "reason": "test", "video": a.video, "audio": a.audio, "synced_video": str(out / "synced.mp4")}
(out / "report.json").write_text(json.dumps(rep))
'''

NEW_ENV = ("AUTOSYNC_PROBE", "AUTOSYNC_MAX_SECONDS", "AUTOSYNC_MAX_QUEUE", "AUTOSYNC_RATE_PER_MIN",
           "AUTOSYNC_FEEDBACK_LOG", "FAKE_MODE", "FAKE_SLEEP", "AUTOSYNC_RESULTS", "AUTOSYNC_ENHANCE")


@pytest.fixture()
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOSYNC_DEV", "1")
    sn = tmp_path / "sn"
    (sn / "data").mkdir(parents=True)
    (sn / "detectors" / "s3fd" / "weights").mkdir(parents=True)
    (sn / "data" / "syncnet_v2.model").write_bytes(b"x")
    (sn / "detectors" / "s3fd" / "weights" / "sfd_face.pth").write_bytes(b"x")
    (tmp_path / "best.pt").write_bytes(b"x")
    (tmp_path / "conf.json").write_text(json.dumps({"m1": {"theta": 0.846, "theta_match": 0.6, "theta_nomatch": 0.2}}))
    tool = tmp_path / "fake_tool.py"
    tool.write_text(FAKE_TOOL)
    for k in NEW_ENV:
        monkeypatch.delenv(k, raising=False)                # defaults unless a test sets them
    for k, v in {"AUTOSYNC_SYNCNET": sn, "AUTOSYNC_CKPT": tmp_path / "best.pt", "AUTOSYNC_CONF": tmp_path / "conf.json",
                 "AUTOSYNC_WORK": tmp_path / "jobs", "AUTOSYNC_TOOL": tool, "AUTOSYNC_MAX_MB": "5"}.items():
        monkeypatch.setenv(k, str(v))
    sys.path.insert(0, str(REPO / "src"))
    from autosync.serving import app as appmod
    appmod.JOBS = appmod.Jobs()                             # fresh jobs AND a fresh rate limiter
    c = TestClient(appmod.app)
    c.post("/mode", data={"mode": "developer"})
    return c, tmp_path, appmod


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    """Tiny real files: a 3 s video (picture only), a 3 s tone, a 1 s tone, and a corrupt "video"."""
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("ffmpeg / ffprobe not installed")
    d = tmp_path_factory.mktemp("media")

    def ff(*a):
        subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, a)], check=True)
    ff("-f", "lavfi", "-i", "testsrc=size=64x64:rate=25:duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p",
       d / "video3s.mp4")
    ff("-f", "lavfi", "-i", "sine=frequency=440:duration=3", d / "tone3s.wav")
    ff("-f", "lavfi", "-i", "sine=frequency=440:duration=1", d / "tone1s.wav")
    return {"video": (d / "video3s.mp4").read_bytes(), "audio": (d / "tone3s.wav").read_bytes(),
            "short_audio": (d / "tone1s.wav").read_bytes(), "corrupt": b"\x00\x01 this is not a video " * 200}


def post(c, video=("talk.mp4", b"vid"), audio=("rec.wav", b"aud")):
    return c.post("/api/sync", files={"video": (video[0], video[1], "video/mp4"),
                                      "audio": (audio[0], audio[1], "audio/wav")})


def wait(c, jid, timeout=30, until=("done", "failed")):
    t0 = time.time()
    while time.time() - t0 < timeout:
        b = c.get(f"/api/jobs/{jid}").json()
        if b["status"] in until:
            return b
        time.sleep(0.05)
    raise AssertionError(f"job did not reach {until}")


def plain(r):
    """A plain one-sentence error: JSON {"detail": str}, no stack trace, no server path."""
    d = r.json()["detail"]
    assert isinstance(d, str) and "Traceback" not in d and "/tmp" not in d and len(d) < 200, d
    return d


def no_job_folders(tmp):
    jobs = tmp / "jobs"
    return not jobs.exists() or not any(jobs.iterdir())


# ---- 1. upload checks, before the job is queued ---------------------------------------------------------------

def test_corrupt_video_gives_400(api, media):
    c, tmp, appmod = api
    r = post(c, ("talk.mp4", media["corrupt"]), ("rec.wav", media["audio"]))
    assert r.status_code == 400
    assert "video file could not be read" in plain(r)
    assert no_job_folders(tmp) and appmod.JOBS.jobs == {}           # nothing queued, upload deleted


def test_short_audio_gives_400(api, media):
    c, tmp, appmod = api
    r = post(c, ("talk.mp4", media["video"]), ("rec.wav", media["short_audio"]))
    assert r.status_code == 400
    assert "too short" in plain(r) and "2 seconds" in r.json()["detail"]
    assert no_job_folders(tmp) and appmod.JOBS.jobs == {}


def test_missing_streams_give_400(api, media):
    c, _, _ = api
    r = post(c, ("talk.mp4", media["audio"]), ("rec.wav", media["audio"]))          # "video" with sound only
    assert r.status_code == 400 and "no picture" in plain(r)
    r = post(c, ("talk.mp4", media["video"]), ("rec.mp4", media["video"]))          # "audio" with a picture only
    assert r.status_code == 400 and "no sound" in plain(r)
    r = post(c, ("talk.mp4", media["video"]), ("rec.wav", media["corrupt"]))
    assert r.status_code == 400 and "audio file could not be read" in plain(r)


def test_too_long_gives_413(api, media, monkeypatch):
    c, tmp, _ = api
    monkeypatch.setenv("AUTOSYNC_MAX_SECONDS", "2.5")
    r = post(c, ("talk.mp4", media["video"]), ("rec.wav", media["audio"]))
    assert r.status_code == 413 and "too long" in plain(r)
    assert no_job_folders(tmp)


def test_good_files_pass_the_checks(api, media):
    c, _, _ = api
    r = post(c, ("talk.mp4", media["video"]), ("rec.wav", media["audio"]))
    assert r.status_code == 202, r.text
    assert wait(c, r.json()["job_id"])["status"] == "done"


def test_no_ffprobe_skips_the_checks(api, monkeypatch):
    c, _, appmod = api
    real = shutil.which
    monkeypatch.setattr(appmod.shutil, "which", lambda n, *a, **k: None if n == "ffprobe" else real(n, *a, **k))
    chk = c.get("/api/info").json()["checks"]
    assert chk["ffprobe_found"] is False and chk["upload_checks"] is False and "ffprobe" in chk["note"]
    r = post(c)                                                     # fake bytes are not checked: queued, no crash
    assert r.status_code == 202
    wait(c, r.json()["job_id"])


def test_info_shows_checks_limits_and_feedback(api, monkeypatch):
    c, tmp, _ = api
    i = c.get("/api/info").json()
    assert i["limits"] == {"max_seconds": 600.0, "max_queue": 5, "rate_per_min": 6}
    assert i["min_seconds"] == 2.0 and i["feedback_enabled"] is False
    assert i["thresholds"]["face_auto"] == 0.846                    # the old keys are still there
    monkeypatch.setenv("AUTOSYNC_MAX_QUEUE", "not a number")        # a wrong value: the default, no crash
    assert c.get("/api/info").json()["limits"]["max_queue"] == 5


# ---- 2. queue full -> 503 ---------------------------------------------------------------------------------------

def test_full_queue_gives_503(api, monkeypatch):
    c, _, _ = api
    monkeypatch.setenv("AUTOSYNC_PROBE", "0")
    monkeypatch.setenv("AUTOSYNC_MAX_QUEUE", "1")
    monkeypatch.setenv("FAKE_SLEEP", "1.0")
    a = post(c).json()["job_id"]
    wait(c, a, until=("running",))                                  # job A runs, the queue is empty
    rb = post(c)
    assert rb.status_code == 202                                    # job B waits (1 in the queue)
    rc = post(c)
    assert rc.status_code == 503 and int(rc.headers["retry-after"]) > 0
    assert "busy" in plain(rc)
    for j in (a, rb.json()["job_id"]):
        assert wait(c, j)["status"] == "done"
    assert post(c).status_code == 202                               # room again


def test_queue_is_checked_again_when_the_job_is_added(tmp_path, monkeypatch):
    """Two uploads checked at the same time can both pass the early check; Jobs.add checks again under its lock."""
    sys.path.insert(0, str(REPO / "src"))
    from autosync.serving import app as appmod
    jobs = appmod.Jobs()
    monkeypatch.setattr(jobs, "_start_locked", lambda: None)         # no worker: the jobs stay queued

    def mk(i):
        jid = f"{i:012x}"
        folder = tmp_path / jid
        folder.mkdir()
        return {"id": jid, "dir": str(folder), "status": "queued", "created": time.time()}
    assert jobs.add(mk(1), max_queue=2) and jobs.add(mk(2), max_queue=2)
    assert jobs.add(mk(3), max_queue=2) is False and len(jobs.jobs) == 2
    assert jobs.add(mk(4), max_queue=0) is True                     # 0 = no limit


# ---- 3. rate limit -> 429 ---------------------------------------------------------------------------------------

def test_seventh_post_in_a_minute_gives_429(api, monkeypatch):
    c, _, _ = api
    monkeypatch.setenv("AUTOSYNC_PROBE", "0")
    monkeypatch.setenv("AUTOSYNC_MAX_QUEUE", "0")
    codes = [post(c).status_code for _ in range(6)]
    assert codes == [202] * 6
    r = post(c)
    assert r.status_code == 429
    assert 1 <= int(r.headers["retry-after"]) <= 60
    assert "Too many requests" in plain(r)


def test_rate_limit_zero_means_no_limit(api, monkeypatch):
    c, _, _ = api
    monkeypatch.setenv("AUTOSYNC_PROBE", "0")
    monkeypatch.setenv("AUTOSYNC_MAX_QUEUE", "0")
    monkeypatch.setenv("AUTOSYNC_RATE_PER_MIN", "0")
    assert [post(c).status_code for _ in range(10)] == [202] * 10


def test_adjust_counts_toward_the_same_limit(api, monkeypatch):
    c, _, _ = api
    monkeypatch.setenv("AUTOSYNC_PROBE", "0")
    monkeypatch.setenv("AUTOSYNC_RATE_PER_MIN", "3")
    jid = post(c).json()["job_id"]
    wait(c, jid)
    assert c.post(f"/api/jobs/{jid}/adjust", data={"offset_s": "1e9"}).status_code == 400      # 2nd request
    assert c.post(f"/api/jobs/{jid}/adjust", data={"offset_s": "1e9"}).status_code == 400      # 3rd
    r = c.post(f"/api/jobs/{jid}/adjust", data={"offset_s": "0"})
    assert r.status_code == 429 and "retry-after" in r.headers
    assert post(c).status_code == 429
    assert c.get(f"/api/jobs/{jid}").status_code == 200             # GETs are never limited


def test_sliding_window():
    sys.path.insert(0, str(REPO / "src"))
    from autosync.serving import app as appmod
    now = [1000.0]
    rl = appmod.RateLimiter(60.0, clock=lambda: now[0])
    assert [rl.hit("a", 2) for _ in range(2)] == [None, None]
    now[0] += 20
    assert rl.hit("a", 2) == 40                                     # the first hit leaves the window in 40 s
    assert rl.hit("b", 2) is None                                   # another client is not affected
    now[0] += 40
    assert rl.hit("a", 2) is None                                   # 60 s later: allowed again


# ---- 4. failed jobs carry a short "error" --------------------------------------------------------------------

def test_failing_tool_gives_failed_with_error(api, monkeypatch):
    c, _, _ = api
    monkeypatch.setenv("AUTOSYNC_PROBE", "0")
    monkeypatch.setenv("FAKE_MODE", "fail")
    b = wait(c, post(c).json()["job_id"])
    assert b["status"] == "failed"
    assert b["error"].startswith("RuntimeError: the face detector stopped") and len(b["error"]) <= 300
    assert "2/5 finding faces" in b["log"]                          # the log stays as it was
    monkeypatch.setenv("FAKE_MODE", "silent")
    b = wait(c, post(c).json()["job_id"])
    assert b["status"] == "failed" and b["error"] == "the tool stopped (exit code 3)"


# ---- 5. feedback log ----------------------------------------------------------------------------------------------

def test_feedback_off_gives_404(api, monkeypatch):
    c, _, _ = api
    monkeypatch.setenv("AUTOSYNC_PROBE", "0")
    jid = post(c).json()["job_id"]
    wait(c, jid)
    r = c.post(f"/api/jobs/{jid}/feedback", data={"correct": "yes"})
    assert r.status_code == 404 and "not turned on" in plain(r)


def test_feedback_writes_one_line_without_file_names(api, monkeypatch):
    c, tmp, _ = api
    log = tmp / "fb" / "feedback.jsonl"
    monkeypatch.setenv("AUTOSYNC_PROBE", "0")
    monkeypatch.setenv("AUTOSYNC_FEEDBACK_LOG", str(log))
    assert c.get("/api/info").json()["feedback_enabled"] is True
    r = post(c, ("secret_holiday.mp4", b"vid"), ("secret_recorder.wav", b"aud"))
    jid = r.json()["job_id"]
    wait(c, jid)
    r = c.post(f"/api/jobs/{jid}/feedback", data={"correct": "no", "offset_s": "2.04", "comment": "a bit late"})
    assert r.status_code == 200 and r.json() == {"saved": True}
    # refused answers write nothing
    assert c.post(f"/api/jobs/{jid}/feedback", data={"correct": "maybe"}).status_code == 400
    assert c.post(f"/api/jobs/{jid}/feedback", data={"correct": "yes", "comment": "x" * 501}).status_code == 400
    assert c.post(f"/api/jobs/{jid}/feedback", data={"correct": "yes", "offset_s": "1e9"}).status_code == 400
    assert c.post("/api/jobs/000000000000/feedback", data={"correct": "yes"}).status_code == 404
    text = log.read_text()
    lines = text.splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["job_id"] == jid and row["time_utc"].endswith("Z")
    assert row["tool_decision"] == "auto" and row["tool_offset_s"] == 2.0
    assert row["correct"] == "no" and row["offset_s"] == 2.04 and row["comment"] == "a bit late"
    for leak in ("secret", ".mp4", ".wav", "video.", "audio.", "testclient", "127.0.0.1", str(tmp)):
        assert leak not in text, leak


# ---- 6. scripts/load_test.py against a real test server ---------------------------------------------------------

def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_load_test_script(api, monkeypatch):
    uvicorn = pytest.importorskip("uvicorn")
    _, tmp, appmod = api
    monkeypatch.setenv("AUTOSYNC_PROBE", "0")
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(appmod.app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    t0 = time.time()
    while not server.started and time.time() - t0 < 10:
        time.sleep(0.05)
    assert server.started
    try:
        spec = importlib.util.spec_from_file_location("load_test", REPO / "scripts" / "load_test.py")
        lt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lt)
        (tmp / "v.mp4").write_bytes(b"vid")
        (tmp / "a.wav").write_bytes(b"aud")
        out = tmp / "load.json"
        lt.main(["--url", f"http://127.0.0.1:{port}", "--video", str(tmp / "v.mp4"), "--audio", str(tmp / "a.wav"),
                 "--clients", "2", "--requests", "1", "--poll", "0.1", "--timeout", "60", "--out", str(out)])
    finally:
        server.should_exit = True
        th.join(10)
    s = json.loads(out.read_text())
    assert s["status_codes_by_endpoint"]["health"] == {"200": 2}
    assert s["status_codes_by_endpoint"]["sync"] == {"202": 2}
    assert s["jobs"] == {"done": 2, "failed": 0, "timeout": 0}
    assert s["latency_s"]["health"]["n"] == 2 and s["latency_s"]["post_sync"]["p95"] is not None
    assert s["job_total_s"]["n"] == 2 and s["job_total_s"]["p50"] > 0


def test_load_test_counts_429_and_503_without_crashing():
    spec = importlib.util.spec_from_file_location("load_test", REPO / "scripts" / "load_test.py")
    lt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lt)
    res = lt.Results()
    for st in (202, 429, 503, "error"):
        res.code("sync", st, 0.1)
    assert res.codes["sync"] == {"202": 1, "429": 1, "503": 1, "error": 1}
    assert lt.pct([1, 2, 3, 4], 50) == 2 and lt.pct([1, 2, 3, 4], 95) == 4 and lt.pct([], 50) is None
