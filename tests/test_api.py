"""(19 Nov) The web API (src/autosync/serving/app.py) with a fake tool script, so no SyncNet or GPU is needed."""
import json
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

FAKE_TOOL = r'''
import argparse, json, sys
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("--video", "--audio", "--syncnet", "--ckpt", "--conf", "--out"):
    ap.add_argument(k)
ap.add_argument("--no-gcc", action="store_true")
ap.add_argument("--enhance", default="none")
a = ap.parse_args()
if Path(a.audio).read_bytes().startswith(b"FAIL"):
    print("the video and the audio file must each be at least 2 s long"); sys.exit(1)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
print("1/5 converting"); print("5/5 deciding")
(out / "1_BEFORE_video_with_the_audio_file_as_given.mp4").write_bytes(b"before")
(out / "2_AFTER_tool_moved_audio_+2.000s_synced.mp4").write_bytes(b"after")
(out / "synced.mp4").write_bytes(b"synced")
rep = {"match": "yes", "status": "auto", "offset_s": 2.0, "confidence": 0.93, "method": "face model (track 0)",
       "reason": "no_gcc" if a.no_gcc else "with_gcc", "video": a.video, "sound_cleaner": a.enhance, "synced_video": str(out / "synced.mp4"),
       "thresholds": {"face_auto": 0.846}}
(out / "report.json").write_text(json.dumps(rep))
'''


@pytest.fixture()
def client(tmp_path, monkeypatch):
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
    for k, v in {"AUTOSYNC_SYNCNET": sn, "AUTOSYNC_CKPT": tmp_path / "best.pt", "AUTOSYNC_CONF": tmp_path / "conf.json",
                 "AUTOSYNC_WORK": tmp_path / "jobs", "AUTOSYNC_TOOL": tool, "AUTOSYNC_MAX_MB": "1",
                 "AUTOSYNC_PROBE": "0"}.items():          # (23 Nov) fake bytes as media: skip the ffprobe upload checks
        monkeypatch.setenv(k, str(v))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from autosync.serving import app as appmod
    appmod.JOBS = appmod.Jobs()
    c = TestClient(appmod.app)
    c.post("/mode", data={"mode": "developer"})
    return c, tmp_path


def wait(c, jid, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        b = c.get(f"/api/jobs/{jid}").json()
        if b["status"] in ("done", "failed"):
            return b
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_health_page_and_info(client):
    c, _ = client
    assert c.get("/health").json()["ok"] is True
    assert "AutoSync" in c.get("/").text
    i = c.get("/api/info").json()
    assert i["thresholds"]["face_auto"] == 0.846 and i["missing"] == {}


def test_sync_job_end_to_end(client):
    c, tmp = client
    r = c.post("/api/sync", files={"video": ("talk.mp4", b"vid", "video/mp4"), "audio": ("rec.wav", b"aud", "audio/wav")},
               data={"use_camera_sound": "false"})
    assert r.status_code == 202
    b = wait(c, r.json()["job_id"])
    assert b["status"] == "done", b
    rep = b["report"]
    assert rep["status"] == "auto" and rep["offset_s"] == 2.0
    assert rep["reason"] == "no_gcc"                       # the tick box reaches the tool as --no-gcc
    assert rep["video"] == "video.mp4" and rep["synced_video"] == "synced.mp4"   # no server paths leak
    assert "1_BEFORE_video_with_the_audio_file_as_given.mp4" in b["files"]
    f = c.get(f"/api/jobs/{b['job_id']}/files/synced.mp4")
    assert f.status_code == 200 and f.content == b"synced"
    assert c.get(f"/api/jobs/{b['job_id']}/files/..%2F..%2Fbest.pt").status_code == 404
    assert c.delete(f"/api/jobs/{b['job_id']}").status_code == 200
    assert c.get(f"/api/jobs/{b['job_id']}").status_code == 404
    assert not (tmp / "jobs" / b["job_id"]).exists()       # uploads really deleted


@pytest.fixture()
def review_job(client, monkeypatch):
    from autosync.serving import app

    c, tmp = client
    worker = tmp / "fake_tool.py"
    worker.write_text(worker.read_text().replace(
        'rep = {"match": "yes", "status": "auto", "offset_s": 2.0, "confidence": 0.93,',
        'print("===== AutoSync ====="); print("no camera sound")\n'
        'rep = {"match": "unsure", "status": "review", "offset_s": 2.9665, "confidence": 0.41,'
    ).replace("0.846}}", "0.823}}"))
    job = c.post("/api/sync", files={"video": ("clip.mp4", b"vid"), "audio": ("clip.wav", b"aud")}).json()["job_id"]
    assert wait(c, job)["status"] == "done"
    rendered = []

    def render(_video, _audio, shift, dest):
        rendered.append(shift)
        dest.write_bytes(f"render {len(rendered)}".encode())

    monkeypatch.setattr(app, "shift_and_mux", render)
    monkeypatch.setattr(app, "browser_audio", lambda _audio, dest: dest.write_bytes(b"preview audio"))
    c.cookies.clear()
    return c, job, rendered


STEPS = ("−0.5 s", "−1 frame", "−10 ms", "+10 ms", "+1 frame", "+0.5 s")
PRIVATE_TERMS = ("confidence", "threshold", "0.823", "±80", "face model", "track", "decided by", "report.json", "decision details")


def test_user_output_keeps_editing_and_history_without_diagnostics(review_job):
    c, job, rendered = review_job
    path = f"/api/jobs/{job}"
    html = c.get("/").text
    assert 'value="user" aria-pressed="true"' in html
    assert html.index('id="v_after"') < html.index('id="quick_nudge"') < html.index('id="touch"')
    for label in STEPS:
        assert html.count(f">{label}</button>") == 1
    for text in ("Final touch", "Offset now", "Make this version", "Back to AutoSync's answer", "1 frame = 40 ms", "Job history"):
        assert text in html
    assert 'id="t_tol"' not in html
    payload = c.get(path).json()
    assert payload["can_nudge"] is True
    assert payload["outcome"]["title"] == "Needs a person to check"
    assert payload["outcome"]["reason"] == (
        "We couldn't be sure the audio and video line up, so please review the result before using it."
    )
    for url in ("/", "/user", "/static/sync.js", "/api/info", "/health", "/api/jobs", "/api/jobs/active", path):
        response = c.get(url)
        assert response.status_code == 200
        assert not any(token in response.text.lower() for token in PRIVATE_TERMS), url
    assert payload["edit"] == {"original_s": 2.9665, "current_s": 2.9665}
    entry, = c.get("/api/jobs").json()
    assert entry["job_id"] == job and entry["names"]["video"] == "clip.mp4" and entry["status"] == "done"
    assert entry["created"] and entry["position"] is None
    assert c.get(f"/?job={job}").status_code == 200
    assert c.get(f"{path}/files/report.json?view=developer").status_code == 404
    assert c.get("/dev/assets/diagnostics.js").status_code == 404
    assert c.get("/openapi.json").status_code == 404
    assert c.get(f"{path}/audio").content == b"preview audio"

    for invalid in ("0", "5001", "3.5", "abc"):
        assert c.post(f"{path}/nudge/earlier", params={"step_ms": invalid}).status_code == 422
    assert rendered == []
    nudges = [("earlier", None), ("later", 10), ("earlier", 500), ("later", 37), ("later", 500), ("earlier", 7)]
    for index, (direction, step) in enumerate(nudges, 1):
        response = c.post(f"{path}/nudge/{direction}", params={} if step is None else {"step_ms": step})
        assert response.status_code == 200, response.text
        updated = response.json()
        assert set(updated) == set(payload)
        assert updated["version"] != payload["version"]
        assert not any(token in response.text.lower() for token in PRIVATE_TERMS)
        assert c.get(f"{path}/media/after.mp4").content == f"render {index}".encode()
        download = c.get(f"{path}/media/synced.mp4?download=true")
        assert download.content == f"render {index}".encode()
        assert 'filename="synced.mp4"' in download.headers["content-disposition"]
        payload = updated
    assert rendered == [3.0065, 2.9965, 3.4965, 3.4595, 2.9595, 2.9665]
    manual = c.post(f"{path}/adjust", data={"offset_s": "3.0065"})
    assert manual.status_code == 200 and manual.json()["edit"]["current_s"] == 3.0065
    assert not any(token in manual.text.lower() for token in PRIVATE_TERMS)
    assert c.get(f"{path}/media/synced.mp4").content == b"render 7"


@pytest.mark.parametrize("mode", ["user", "developer"])
def test_reset_restores_the_original_review_output(review_job, mode):
    c, job, rendered = review_job
    c.post("/mode", data={"mode": mode})
    path = f"/api/jobs/{job}"
    after = f"{path}/media/after.mp4"
    download = f"{path}/media/synced.mp4?download=true"
    original_after = c.get(after).content
    original_download = c.get(download).content
    original = c.get(path).json()
    assert original["outcome"]["badge"] == "Review"
    assert original["can_reset"] is False

    # Returning to the same value with opposite nudges leaves nothing to reset.
    for direction, can_reset in (("earlier", True), ("later", False)):
        response = c.post(f"{path}/nudge/{direction}", params={"step_ms": 17})
        assert response.status_code == 200
        assert response.json()["can_reset"] is can_reset

    for endpoint, params, form, expected in (
        ("nudge/later", {"step_ms": 500}, {}, 2.4665),
        ("adjust", {}, {"offset_s": "3.2165"}, 3.2165),
    ):
        changed = c.post(f"{path}/{endpoint}", params=params, data=form)
        assert changed.status_code == 200
        assert rendered[-1] == expected
        edited = c.get(path).json()
        assert edited["can_reset"] is True
        assert c.get(after).content != original_after

        response = c.post(f"{path}/reset")
        assert response.status_code == 200
        restored = response.json()
        assert restored["can_reset"] is False
        assert restored["edit"] == original["edit"] == {"original_s": 2.9665, "current_s": 2.9665}
        assert restored["version"] != edited["version"]
        assert c.get(path).json() == restored
        assert c.get(after).content == original_after
        assert c.get(download).content == original_download
        assert c.post(f"{path}/reset").json()["version"] == restored["version"]
        if mode == "developer":
            assert restored["nudge"]["total_ms"] == 0
            assert restored["report"]["offset_s"] == 2.9665
            assert restored["adjusted"] is None
        else:
            assert not any(token in response.text.lower() for token in PRIVATE_TERMS)
    assert rendered == [2.9835, 2.9665, 2.4665, 3.2165]


def test_flag_off_keeps_job_state_and_history_public_even_with_developer_cookie(review_job, monkeypatch):
    from autosync.serving import app

    c, jid, _ = review_job
    path = f"/api/jobs/{jid}"
    assert c.get("/dev").status_code == 200
    assert c.get(path).json()["report"]["thresholds"]
    assert c.get(path + "/files/report.json").status_code == 200
    with app.JOBS.lock:
        app.JOBS.jobs[jid]["names"]["video"] = "C:\\private\\clip.mp4"
    monkeypatch.delenv("AUTOSYNC_DEV")
    for query in ("", "?view=developer", "?view=forged"):
        for endpoint in (path, "/api/jobs", "/api/jobs/active"):
            response = c.get(endpoint + query, headers={"X-AutoSync-Mode": "developer"})
            assert response.status_code == 200
            assert not any(term in response.text for term in ("full_log", "thresholds", "report", "private"))
        assert c.get(path + "/files/report.json" + query).status_code == 404
    assert c.get("/api/jobs").json()[0]["names"]["video"] == "clip.mp4"
    assert c.get("/dev").status_code == 404
    assert c.post("/mode", data={"mode": "developer"}).status_code == 404
    switch = c.get("/mode?set=dev", follow_redirects=False)
    assert switch.status_code == 303 and switch.cookies["autosync_mode"] == "user"


def test_pcm_preview_uses_byte_ranges_without_conversion(review_job):
    from autosync.serving import app

    c, jid, _ = review_job
    with wave.open(app.JOBS.get(jid)["audio"], "wb") as recording:
        recording.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        recording.writeframes(b"\x00" * 100)
    response = c.get(f"/api/jobs/{jid}/audio?direct=true", headers={"Range": "bytes=0-11"})
    assert response.status_code == 206
    assert response.headers["content-type"] == "audio/wav"
    assert response.content.startswith(b"RIFF") and response.content[8:] == b"WAVE"


def test_export_burst_retries_latest_offset(review_job, monkeypatch):
    from autosync.serving import app

    c, jid, _ = review_job
    url = f"/api/jobs/{jid}/adjust"
    started, release = Event(), Event()

    def render(_video, _audio, shift, destination):
        started.set()
        assert release.wait(10)
        destination.write_bytes(str(shift).encode())

    monkeypatch.setattr(app, "shift_and_mux", render)
    with ThreadPoolExecutor() as pool:
        first = pool.submit(c.post, url, data={"offset_s": "0"})
        try:
            assert started.wait(5)
            for ms in range(10, 500, 10):
                response = c.post(url, data={"offset_s": str(ms / 1000)})
                assert response.status_code == 409 and response.headers["Retry-After"] == "1"
        finally:
            release.set()
        assert first.result(timeout=10).status_code == 200
    response = c.post(url, data={"offset_s": "0.49"})
    assert response.status_code == 200
    result = response.json()
    assert {"offset_s", "tool_offset_s", "change_s", "file"} <= result.keys()
    assert result["offset_s"] == 0.49
    assert c.get(f"/api/jobs/{jid}/media/synced.mp4").content == b"0.49"


def test_get_mode_switch_persists_and_changes_job_responses(review_job):
    c, job, _ = review_job
    path = f"/api/jobs/{job}"
    job_page = f"/user?job={job}"
    assert 'value="user" aria-pressed="true"' in c.get(job_page).text

    referrer = str(c.base_url).rstrip("/") + job_page
    switched = c.get("/mode?set=dev", headers={"Referer": referrer}, follow_redirects=False)
    assert switched.status_code == 303 and switched.headers["location"] == job_page
    cookie = switched.headers["set-cookie"]
    for attribute in ("autosync_mode=developer", "Path=/", "SameSite=lax", "HttpOnly", "Max-Age=31536000"):
        assert attribute in cookie
    for _ in range(2):
        html = c.get(job_page).text
        assert ">DEV</span>" in html and "Decision details" in html and "Download report.json" in html
        assert c.get(path).json()["report"]["confidence"] == 0.41
    assert c.get(f"{path}/files/report.json").status_code == 200

    for target, expected in (
        ("/mode?set=user", "user"),
        ("/mode", "developer"),
        ("/mode", "user"),
        ("/mode?set=dev", "developer"),
        ("/mode?set=invalid", "user"),
        ("/mode?set=dev", "developer"),
        ("/mode?set=", "user"),
        ("/mode?set=developer", "user"),
    ):
        switched = c.get(target, follow_redirects=False)
        assert switched.status_code == 303 and switched.headers["location"] == "/"
        assert switched.cookies["autosync_mode"] == expected
        if expected == "user":
            for url in (job_page, path, "/api/info", "/api/jobs"):
                assert not any(term in c.get(url).text.lower() for term in PRIVATE_TERMS), url
            assert c.get(f"{path}/files/report.json").status_code == 404


@pytest.mark.parametrize("referrer", ["https://outside.example/", "http://[", "http://testserver/mode?set=dev"])
def test_get_mode_switch_falls_back_to_root_for_other_referrers(client, referrer):
    c, _ = client
    response = c.get("/mode?set=user", headers={"Referer": referrer}, follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"] == "/"


def test_developer_mode_persists_and_includes_diagnostics_and_nudge_details(review_job):
    c, job, _ = review_job
    path = f"/api/jobs/{job}"
    switched = c.post("/mode", data={"mode": "developer", "job": job}, follow_redirects=False)
    assert switched.status_code == 303 and switched.headers["location"] == f"/?job={job}"
    assert "HttpOnly" in switched.headers["set-cookie"]
    for route in (switched.headers["location"], "/user", "/dev"):
        html = c.get(route).text
        assert 'value="developer" aria-pressed="true"' in html and ">DEV</span>" in html
        assert 'id="t_tol"' in html and "Decision details" in html and "Job history" in html
        for label in STEPS:
            assert html.count(f">{label}</button>") == 1
    raw = c.get(path).json()
    assert raw["report"]["offset_s"] == 2.9665 and raw["report"]["confidence"] == 0.41
    assert raw["report"]["method"] == "face model (track 0)"
    assert {"5/5 deciding", "===== AutoSync =====", "no camera sound"} <= set(raw["full_log"])
    assert raw["nudge"] == {"step_ms": 40, "total_ms": 0}
    assert c.get(f"{path}/files/report.json").json()["thresholds"]["face_auto"] == 0.823
    assert c.post(f"{path}/nudge/earlier").json()["nudge"] == {"step_ms": 40, "total_ms": 40}
    assert c.post(f"{path}/nudge/later", params={"step_ms": 20}).json()["nudge"] == {"step_ms": 20, "total_ms": 20}
    assert "report" not in c.get(path, headers={"X-AutoSync-Mode": "user"}).json()
    assert c.get("/dev/assets/diagnostics.js", headers={"X-AutoSync-Mode": "user"}).status_code == 404
    c.post("/mode", data={"mode": "user"})
    assert 'value="user" aria-pressed="true"' in c.get("/").text
    assert "report" not in c.get(path).json()


def test_camera_sound_default_and_failure_reported(client):
    c, _ = client
    r = c.post("/api/sync", files={"video": ("a.mov", b"v", "video/quicktime"), "audio": ("b.m4a", b"a", "audio/mp4")})
    assert wait(c, r.json()["job_id"])["report"]["reason"] == "with_gcc"
    r = c.post("/api/sync", files={"video": ("a.mp4", b"v", "video/mp4"), "audio": ("b.wav", b"FAIL", "audio/wav")})
    b = wait(c, r.json()["job_id"])
    assert b["status"] == "failed" and "2 s" in b["error"]


def test_rejects_bad_uploads(client):
    c, _ = client
    r = c.post("/api/sync", files={"video": ("x.exe", b"v", "application/octet-stream"), "audio": ("b.wav", b"a", "audio/wav")})
    assert r.status_code == 400
    big = b"0" * (2 << 20)                                 # AUTOSYNC_MAX_MB = 1
    r = c.post("/api/sync", files={"video": ("a.mp4", big, "video/mp4"), "audio": ("b.wav", b"a", "audio/wav")})
    assert r.status_code == 413
    assert c.get("/api/jobs/zzz").status_code == 404


def test_not_ready_without_model(client, monkeypatch):
    c, tmp = client
    monkeypatch.setenv("AUTOSYNC_CKPT", str(tmp / "missing.pt"))
    assert c.get("/health").status_code == 503
    r = c.post("/api/sync", files={"video": ("a.mp4", b"v", "video/mp4"), "audio": ("b.wav", b"a", "audio/wav")})
    assert r.status_code == 503


def _real_media(tmp):
    """A 2 s test video (25 fps) and a 3 s tone, made with ffmpeg."""
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    v, a = tmp / "real.mp4", tmp / "real.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=25:duration=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(v)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", str(a)], check=True)
    return v.read_bytes(), a.read_bytes()


def test_user_accepts_silent_video_and_preserves_large_offset(client, monkeypatch):
    c, tmp = client
    video, audio = _real_media(tmp)
    c.cookies.clear()
    monkeypatch.setenv("AUTOSYNC_PROBE", "1")
    files = {"video": ("silent.mp4", video), "audio": ("track.wav", audio)}
    response = c.post("/api/sync", files=files)
    assert response.status_code == 202
    jid = response.json()["job_id"]
    wait(c, jid)
    path = f"/api/jobs/{jid}/adjust"
    result = c.post(path, data={"offset_s": "11"})
    assert result.status_code == 200 and result.json()["offset_s"] == 11
    assert abs(_duration(tmp / "jobs" / jid / "out" / result.json()["file"]) - 2.0) < .15
    invalid = c.post(path, data={"offset_s": "601"})
    assert invalid.status_code == 400 and "-600 and +600 seconds" in invalid.json()["detail"]


def test_user_message_identifies_missing_ffmpeg(client, monkeypatch):
    from autosync.serving import app

    c, _ = client
    c.cookies.clear()
    monkeypatch.setenv("AUTOSYNC_PROBE", "1")
    monkeypatch.setattr(app.shutil, "which", lambda name: name if name == "ffprobe" else None)
    response = c.post("/api/sync", files={"video": ("clip.mp4", b"vid"), "audio": ("clip.wav", b"aud")})
    assert response.status_code == 503 and "FFmpeg is missing" in response.json()["detail"]


def _duration(path):
    import subprocess
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return float(p.stdout.strip())


def test_final_touch_adjust_and_preview_audio(client):
    """(20 Nov, professor) the +/- buttons: the page previews with /audio and renders with /adjust."""
    c, tmp = client
    vid, aud = _real_media(tmp)
    r = c.post("/api/sync", files={"video": ("talk.mp4", vid, "video/mp4"), "audio": ("rec.wav", aud, "audio/wav")})
    b = wait(c, r.json()["job_id"])
    jid = b["job_id"]
    a = c.get(f"/api/jobs/{jid}/audio")
    assert a.status_code == 200 and a.headers["content-type"].startswith("audio/mp4") and len(a.content) > 100
    r1 = c.post(f"/api/jobs/{jid}/adjust", data={"offset_s": "2.04"})
    assert r1.status_code == 200, r1.text
    j = r1.json()
    assert j["file"] == "3_ADJUSTED_by_hand_+2.040s.mp4" and j["tool_offset_s"] == 2.0 and j["change_s"] == 0.04
    f1 = tmp / "jobs" / jid / "out" / j["file"]
    assert abs(_duration(f1) - 2.0) < 0.15                 # the video's length, the audio cut at its start
    r2 = c.post(f"/api/jobs/{jid}/adjust", data={"offset_s": "-0.3"})
    assert r2.json()["file"] == "3_ADJUSTED_by_hand_-0.300s.mp4"
    files = c.get(f"/api/jobs/{jid}").json()["files"]
    assert "3_ADJUSTED_by_hand_-0.300s.mp4" in files and j["file"] not in files     # only the latest is kept
    assert c.get(f"/api/jobs/{jid}").json()["adjusted"]["offset_s"] == -0.3
    assert c.get(f"/api/jobs/{jid}/files/3_ADJUSTED_by_hand_-0.300s.mp4").status_code == 200
    assert c.post(f"/api/jobs/{jid}/adjust", data={"offset_s": "1e9"}).status_code == 400
    assert c.post(f"/api/jobs/{jid}/adjust", data={"offset_s": "nan"}).status_code in (400, 422)
    assert c.post("/api/jobs/000000000000/adjust", data={"offset_s": "0"}).status_code == 404


def test_info_has_the_decision_rule(client):
    c, _ = client
    rule = c.get("/api/info").json()["decision_rule"]
    assert any(x.startswith("auto") for x in rule) and any("no_match" in x for x in rule)


def test_info_gives_the_window_of_error(client):
    """(28 Nov) an old confidence file means a 40 ms window; one refitted for 80 ms says so in /api/info and in the rule."""
    c, tmp = client
    info = c.get("/api/info").json()
    assert info["window_ms"] == 40 and any("1 frame (40 ms)" in x for x in info["decision_rule"])
    (tmp / "conf.json").write_text(json.dumps({"m1": {"theta": 0.75, "theta_match": 0.6, "theta_nomatch": 0.2, "tol_frames": 2}}))
    info = c.get("/api/info").json()
    assert info["window_ms"] == 80 and any("2 frames (80 ms)" in x for x in info["decision_rule"])
    assert not any("{window}" in x for x in info["decision_rule"])


def test_audio_filter_sign():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from autosync.media import audio_filter
    assert audio_filter(1.5).startswith("atrim=start=1.5000")      # audio file started earlier: cut its start
    assert audio_filter(-0.25).startswith("adelay=250")            # started later: silence before it


def _saved_tree(tmp):
    """A small copy of what the notebook saves: a 6-case run (tool_out) and a known-shift run (wild_out)."""
    import shutil as sh
    import subprocess
    if not sh.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    vid, aud = _real_media(tmp)
    t, w = tmp / "tool_out", tmp / "wild_out"
    six = t / "six_cases" / "m1"
    c2 = six / "2_silent_video_plus_audio"
    c2.mkdir(parents=True)
    (tmp / "real.mp4").write_bytes(vid)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp / "real.mp4"), "-i", str(tmp / "real.wav"), "-map", "0:v",
                    "-map", "1:a", "-shortest", "-c:v", "copy", str(c2 / "1_BEFORE_video_with_the_audio_file_as_given.mp4")],
                   check=True)
    (c2 / "report.json").write_text(json.dumps({"status": "review", "offset_s": 0.52, "confidence": 0.7,
                                                "method": "face model (track 0)", "video": "/gone/v.mp4", "audio": "/gone/a.wav"}))
    (six / "six_cases.json").write_text(json.dumps({"rows": [
        {"case": "2", "name": "silent video + audio (lips)", "expected": "offset = case 1", "status": "review",
         "offset_s": 0.52, "reference_s": 0.5, "confidence": 0.7, "passed": True, "note": ""},
        {"case": "3", "name": "wrong audio", "expected": "no match", "status": "no_match", "offset_s": None,
         "reference_s": None, "confidence": 0.1, "passed": True, "note": ""}]}))
    other = t / "phone_tests" / "selfie" / "m1"
    other.mkdir(parents=True)
    (other / "report.json").write_text(json.dumps({"status": "auto", "offset_s": 1.7, "confidence": 0.9, "method": "x"}))
    clip = w / "m1" / "clipA"
    run = clip / "shift+1.0"
    run.mkdir(parents=True)
    (clip / "clip.mp4").write_bytes(vid)
    (clip / "shift+1.0.wav").write_bytes(aud)
    (run / "report.json").write_text(json.dumps({"status": "auto", "offset_s": 1.04, "confidence": 0.9, "method": "face",
                                                 "video": str(clip / "clip.mp4"), "audio": str(clip / "shift+1.0.wav")}))
    (w / "m1" / "wild_results.csv").write_text(
        "video,case,expected_tau,found_tau,err,err_rel,match,status,confidence,method\n"
        "clipA,shift+1.0,1.0,1.04,1.0,,yes,auto,0.9,face\n")
    (w / "m1" / "wild_summary.json").write_text(json.dumps({"within_1f": 1.0, "auto": 1.0}))
    return t, w


def test_saved_results_listed_and_opened(client, monkeypatch):
    """(20 Nov, rabab) the validation runs on the web page: listed, opened like a job, +/- works on them."""
    import os
    c, tmp = client
    assert c.get("/api/results").json()["enabled"] is False and c.get("/api/info").json()["results_enabled"] is False
    t, w = _saved_tree(tmp)
    monkeypatch.setenv("AUTOSYNC_RESULTS", f"{t}{os.pathsep}{w}")
    b = c.get("/api/results?refresh=true").json()
    kinds = {x["kind"]: x for x in b["tables"]}
    six, ks = kinds["six_cases"], kinds["known_shifts"]
    assert six["summary"] == {"passed": 2, "total": 2, "mode": None}
    assert six["rows"][0]["run"] == "0/six_cases/m1/2_silent_video_plus_audio" and six["rows"][1]["run"] is None
    assert ks["rows"][0]["run"] == "1/m1/clipA/shift+1.0" and ks["rows"][0]["passed"] is True
    assert [r["run"] for r in b["runs"]] == ["0/phone_tests/selfie/m1"]       # not listed twice

    # a 6-case run: its saved BEFORE video is used (the original files are gone), truth shown
    j = c.post("/api/results/open", data={"run": six["rows"][0]["run"], "truth_s": "0.5"}).json()["job_id"]
    s = c.get(f"/api/jobs/{j}").json()
    assert s["status"] == "done" and s["report"]["truth_s"] == 0.5 and s["saved_run"].startswith("0/")
    assert "1_BEFORE_video_with_the_audio_file_as_given.mp4" in s["files"]
    assert c.get(f"/api/jobs/{j}/files/1_BEFORE_video_with_the_audio_file_as_given.mp4").status_code == 200
    assert c.get(f"/api/jobs/{j}/audio").status_code == 200
    r = c.post(f"/api/jobs/{j}/adjust", data={"offset_s": "0.48"})
    assert r.status_code == 200 and r.json()["change_s"] == -0.04
    # the saved folder is untouched
    assert sorted(p.name for p in (t / "six_cases" / "m1" / "2_silent_video_plus_audio").iterdir()) == \
        ["1_BEFORE_video_with_the_audio_file_as_given.mp4", "report.json"]

    # a known-shift run without videos: BEFORE / AFTER are made from its clip and audio file
    j2 = c.post("/api/results/open", data={"run": ks["rows"][0]["run"]}).json()["job_id"]
    f2 = c.get(f"/api/jobs/{j2}").json()["files"]
    assert "1_BEFORE_video_with_the_audio_file_as_given.mp4" in f2 and "2_AFTER_tool_moved_audio_+1.040s_synced.mp4" in f2
    assert not list((w / "m1" / "clipA" / "shift+1.0").glob("*.mp4"))

    for bad in ("0/../tool_out/phone_tests/selfie/m1", "0/../../etc", "7/x", "0//etc", "0/phone_tests", "x"):
        assert c.post("/api/results/open", data={"run": bad}).status_code == 404, bad


def test_saved_results_use_the_window_of_error(client, monkeypatch):
    """(28 Nov) a 2-frame error is wrong in a 40 ms window and right in an 80 ms window."""
    import os
    from autosync.serving import results as saved
    c, tmp = client
    t, w = _saved_tree(tmp)
    (w / "m1" / "wild_results.csv").write_text(
        "video,case,expected_tau,found_tau,err,err_rel,match,status,confidence,method\n"
        "clipA,shift+1.0,1.0,1.08,2.0,,yes,auto,0.9,face\n")
    spec = f"{t}{os.pathsep}{w}"
    def rows(win):
        b = saved.list_results(spec, refresh=True, window_frames=win)
        return next(x for x in b["tables"] if x["kind"] == "known_shifts")
    assert rows(1)["rows"][0]["passed"] is False and rows(1)["summary"]["within_window"] == 0.0
    assert rows(2)["rows"][0]["passed"] is True and rows(2)["summary"]["within_window"] == 1.0
    assert rows(2)["summary"]["window_frames"] == 2


def test_sound_cleaner_setting_reaches_the_tool(client, monkeypatch):
    c, _ = client
    r = c.post("/api/sync", files={"video": ("a.mp4", b"v", "video/mp4"), "audio": ("b.wav", b"a", "audio/wav")})
    assert wait(c, r.json()["job_id"])["report"]["sound_cleaner"] == "none"      # default: no cleaner, no flag
    monkeypatch.setenv("AUTOSYNC_ENHANCE", "dfn")
    assert c.get("/api/info").json()["sound_cleaner"] == "dfn"
    r = c.post("/api/sync", files={"video": ("a.mp4", b"v", "video/mp4"), "audio": ("b.wav", b"a", "audio/wav")})
    assert wait(c, r.json()["job_id"])["report"]["sound_cleaner"] == "dfn"


def no_match_job(client, monkeypatch, tracks):
    from autosync.serving import app

    c, tmp = client
    tool = tmp / "fake_tool.py"
    tool.write_text(tool.read_text().replace(
        '(out / "report.json").write_text',
        'for p in list(out.glob("2_AFTER_*")) + [out / "synced.mp4"]: p.unlink()\n'
        'rep = {"match": "no", "status": "no_match", "offset_s": None, "confidence": 0.03, "tracks": ' + repr(tracks) + '}\n'
        '(out / "report.json").write_text'
    ))
    jid = c.post("/api/sync", files={"video": ("a.mp4", b"vid"), "audio": ("b.wav", b"aud")}).json()["job_id"]
    assert wait(c, jid)["status"] == "done"
    rendered = []

    def render(_video, _audio, shift, dest):
        rendered.append(shift)
        dest.write_bytes(b"render")

    monkeypatch.setattr(app, "shift_and_mux", render)
    c.cookies.clear()                                                # the User page
    return c, f"/api/jobs/{jid}", rendered


def test_sync_anyway_uses_the_best_match_and_stays_no_match(client, monkeypatch):
    tracks = [{"track": 0, "tau_s": -0.5, "match_p": 0.1}, {"track": 1, "tau_s": 1.457, "match_p": 0.362}]
    c, path, rendered = no_match_job(client, monkeypatch, tracks)
    b = c.get(path).json()
    assert b["can_force"] and not b["forced"] and "after.mp4" not in b["media"] and not rendered
    b = c.post(path + "/force").json()
    assert rendered == [1.457]
    assert b["forced"] and not b["can_force"] and b["outcome"]["badge"] == "No match"
    assert "after.mp4" in b["media"] and "synced.mp4" not in b["media"]
    assert b["edit"] == {"original_s": 1.457, "current_s": 1.457} and b["can_nudge"] and not b["can_reset"]
    assert c.post(path + "/force").status_code == 200 and rendered == [1.457]      # a second press renders nothing
    assert c.post(path + "/nudge/earlier").json()["can_reset"]
    assert c.post(path + "/reset").json()["edit"]["current_s"] == 1.457


def test_sync_anyway_is_refused_without_a_face(client, monkeypatch):
    c, path, rendered = no_match_job(client, monkeypatch, [])
    assert not c.get(path).json()["can_force"]
    assert c.post(path + "/force").status_code == 409 and not rendered


def test_sync_anyway_is_refused_for_other_answers(review_job):
    c, job, rendered = review_job
    assert not c.get(f"/api/jobs/{job}").json()["can_force"]
    assert c.post(f"/api/jobs/{job}/force").status_code == 409 and not rendered

