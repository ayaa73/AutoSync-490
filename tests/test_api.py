"""(19 Nov) The web API (src/autosync/serving/app.py) with a fake tool script, so no SyncNet or GPU is needed."""
import json
import sys
import time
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
    return TestClient(appmod.app), tmp_path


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


def test_dashboards_declare_icons_and_customer_assets_omit_diagnostics(client):
    c, _ = client
    for page in ("/", "/dev"):
        assert 'rel="icon" href="data:,"' in c.get(page).text
    css = c.get("/static/dashboard.css").text
    assert not any(selector in css for selector in (".badge.auto", ".badge.review", ".badge.no_match"))
    js = c.get("/static/customer.js").text
    assert "TimeoutError" not in js and "TypeError" not in js


def test_customer_status_and_media_exclude_diagnostics(client, monkeypatch):
    from autosync.serving import app as appmod

    c, _ = client
    files = {"video": ("video.mp4", b"vid"), "audio": ("audio.wav", b"aud")}
    reply = c.post("/api/sync?view=customer", files=files)
    path = f"/api/jobs/{reply.json()['job_id']}"
    assert wait(c, reply.json()['job_id'])["report"]["confidence"] == 0.93
    assert c.get(path + "?view=customer").json() == {"status": "done", "step": 5, "shift_ms": 2000,
                                                   "max_shift_ms": 600000, "names": {"video": "video.mp4", "audio": "audio.wav"}}
    assert c.get(path + "/files/after.mp4?view=customer").content == b"synced"
    assert c.get(path + "/files/before.mp4?view=customer").content == b"before"
    assert c.get(path + "/files/report.json?view=customer").status_code == 404

    def render(_video, _audio, offset, _video_duration, _audio_duration, destination):
        destination.write_bytes(b"shifted")
        if offset < 0:
            raise RuntimeError("renderer diagnostic")

    monkeypatch.setattr(appmod, "ffprobe", lambda _: {"duration": 3.0})
    monkeypatch.setattr(appmod.playback, "export_video", render)
    adjusted = c.post(path + "/adjust?view=customer", data={"offset_s": "2.02"}).json()
    assert adjusted["shift_ms"] == 2020
    failed = c.post(path + "/adjust?view=customer", data={"offset_s": "-1"})
    assert failed.status_code == 422 and failed.json()["code"] == "export_failed"
    assert "renderer diagnostic" not in failed.text
    assert c.get(path + "/files/shifted.mp4?view=customer").content == b"shifted"
    assert c.get(path + f"/files/shifted.mp4?view=customer&render={adjusted['render']}").content == b"shifted"

    files["audio"] = ("audio.exe", b"aud")
    assert c.post("/api/sync?view=customer", files=files).json()["code"] == "file_type"
    assert "file type" in c.post("/api/sync", files=files).json()["detail"]
    files["audio"] = ("audio.wav", b"FAIL")
    jid = c.post("/api/sync?view=customer", files=files).json()["job_id"]
    assert "2 s long" in wait(c, jid)["error"]
    failed = c.get(f"/api/jobs/{jid}?view=customer").json()
    assert failed["status"] == "failed" and failed["code"] == "too_short" and failed["message"]


def test_developer_diagnostics_require_enabled_flag(client, monkeypatch):
    c, tmp = client
    response = c.post("/api/sync", files={"video": ("talk.mp4", b"vid"), "audio": ("rec.wav", b"aud")})
    jid = response.json()["job_id"]
    assert wait(c, jid)["status"] == "done"
    path = f"/api/jobs/{jid}"
    report_path = path + "/files/report.json"
    assert c.get(path + "?view=developer").json()["report"]["thresholds"] == {"face_auto": 0.846}
    assert c.get(report_path + "?view=developer").status_code == 200

    monkeypatch.delenv("AUTOSYNC_DEV")
    for query in ("", "?view=developer", "?view=legacy"):
        status = c.get(path + query)
        assert status.status_code == 200
        assert set(status.json()) == {"status", "step", "shift_ms", "max_shift_ms", "names"}
        assert str(tmp) not in status.text
        assert c.get(report_path + query).status_code == 404
    assert c.get("/dev").status_code == 404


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


def _duration(path):
    import subprocess
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return float(p.stdout.strip())


def test_customer_pcm_preview_serves_ranges_without_encoding(client, monkeypatch):
    from autosync.serving import app as appmod

    c, tmp = client
    video, audio = _real_media(tmp)
    reply = c.post("/api/sync", files={"video": ("clip.mp4", video), "audio": ("clip.wav", audio)})
    jid = reply.json()["job_id"]
    assert wait(c, jid)["status"] == "done"

    def no_encoding(*args, **kwargs):
        pytest.fail("customer PCM preview should not require conversion")

    monkeypatch.setattr(appmod.playback, "preview_audio", no_encoding)
    preview = c.get(f"/api/jobs/{jid}/audio?view=customer", headers={"Range": "bytes=0-11"})
    assert preview.status_code == 206
    assert preview.headers["content-type"] == "audio/wav"
    assert preview.content == audio[:12]


def test_final_touch_adjust_and_preview_audio(client):
    """(20 Nov, professor) the +/- buttons: the page previews with /audio and renders with /adjust."""
    c, tmp = client
    vid, aud = _real_media(tmp)
    r = c.post("/api/sync", files={"video": ("talk.mp4", vid, "video/mp4"), "audio": ("rec.wav", aud, "audio/wav")})
    b = wait(c, r.json()["job_id"])
    jid = b["job_id"]
    a = c.get(f"/api/jobs/{jid}/audio")
    assert a.status_code == 200 and a.headers["content-type"].startswith("audio/mp4") and len(a.content) > 100
    r1 = c.post(f"/api/jobs/{jid}/adjust", data={"offset_s": "1.96"})
    assert r1.status_code == 200, r1.text
    j = r1.json()
    assert j["file"].startswith("3_ADJUSTED_by_hand_+1.960s_") and j["tool_offset_s"] == 2.0 and j["change_s"] == -0.04
    f1 = tmp / "jobs" / jid / "out" / j["file"]
    assert abs(_duration(f1) - 2.0) < 0.15                 # the video's length, the audio cut at its start
    r2 = c.post(f"/api/jobs/{jid}/adjust", data={"offset_s": "-0.3"})
    second = r2.json()["file"]
    assert second.startswith("3_ADJUSTED_by_hand_-0.300s_")
    files = c.get(f"/api/jobs/{jid}").json()["files"]
    assert second in files and j["file"] in files  # the player may still need the previous render
    assert c.get(f"/api/jobs/{jid}").json()["adjusted"]["offset_s"] == -0.3
    assert c.get(f"/api/jobs/{jid}/files/{second}").status_code == 200
    for url in (f"/api/jobs/{jid}/files/{second}", f"/api/jobs/{jid}/audio"):
        ranged = c.get(url, headers={"Range": "bytes=0-7"})
        assert ranged.status_code == 206 and ranged.headers["Content-Range"].startswith("bytes 0-7/")
    assert c.post(f"/api/jobs/{jid}/adjust", data={"offset_s": "1e9"}).status_code == 400
    assert c.post(f"/api/jobs/{jid}/adjust", data={"offset_s": "nan"}).status_code in (400, 422)
    assert c.post("/api/jobs/000000000000/adjust", data={"offset_s": "0"}).status_code == 404


def test_adjust_while_previous_render_is_open(client, monkeypatch):
    from autosync.serving import app as appmod

    c, tmp = client
    reply = c.post("/api/sync", files={"video": ("v.mp4", b"vid"), "audio": ("a.wav", b"aud")})
    jid = reply.json()["job_id"]
    wait(c, jid)
    base = f"/api/jobs/{jid}"
    monkeypatch.setattr(appmod, "ffprobe", lambda _: {"duration": 2.0})
    monkeypatch.setattr(appmod.playback, "export_video",
                        lambda _v, _a, shift, _vd, _ad, dst: dst.write_bytes(str(shift).encode()))

    def adjust(shift):
        result = c.post(base + "/adjust", data={"offset_s": shift})
        assert result.status_code == 200
        return result.json()["file"]

    first = adjust("1")
    path = tmp / "jobs" / jid / "out" / first
    unlink = Path.unlink
    skipped = []
    with path.open("rb") as playing:
        def unlink_open_file(candidate, *args, **kwargs):
            if candidate == path and not playing.closed:
                skipped.append(candidate)
                raise PermissionError(13, "simulated Windows sharing violation", str(candidate))
            return unlink(candidate, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", unlink_open_file)
        second = adjust("1")
        assert first != second and not skipped
        third = adjust("2")  # now the first render is stale and pruning encounters the open handle
        assert third not in (first, second) and skipped == [path]
        render = first.rsplit("_", 1)[1].removesuffix(".mp4")
        assert c.get(base + f"/files/shifted.mp4?view=customer&render={render}").content == playing.read() == b"1.0"
    requested = adjust("3")
    assert not path.exists()
    assert c.get(base + f"/files/{requested}").content == b"3.0"
    assert c.get(base).json()["adjusted"]["offset_s"] == 3.0


def test_ordered_export_burst_can_retry_latest_offset(client, monkeypatch):
    from autosync.serving import app as appmod

    c, _ = client
    reply = c.post("/api/sync", files={"video": ("v.mp4", b"vid"), "audio": ("a.wav", b"aud")})
    jid = reply.json()["job_id"]
    wait(c, jid)
    url = f"/api/jobs/{jid}/adjust?view=customer"
    entered, release = Event(), Event()

    def export(_video, _audio, shift, _vd, _ad, destination):
        entered.set()
        assert release.wait(10)
        destination.write_bytes(str(shift).encode())

    monkeypatch.setattr(appmod, "ffprobe", lambda _: {"duration": 3.0})
    monkeypatch.setattr(appmod.playback, "export_video", export)
    with ThreadPoolExecutor() as executor:
        first = executor.submit(c.post, url, data={"offset_s": "0"})
        try:
            assert entered.wait(5)
            for milliseconds in range(10, 500, 10):
                repeat = c.post(url, data={"offset_s": str(milliseconds / 1000)})
                assert repeat.status_code == 409 and repeat.json()["code"] == "export_busy"
                assert repeat.headers["retry-after"] == "1"
        finally:
            release.set()
        assert first.result(timeout=10).status_code == 200
    latest = c.post(url, data={"offset_s": "0.49"})
    assert latest.status_code == 200
    assert latest.json()["shift_ms"] == 490
    published = c.get(f"/api/jobs/{jid}").json()["adjusted"]
    assert set(published) == {"offset_s", "tool_offset_s", "change_s", "file"}
    assert published["offset_s"] == 0.49
    assert c.get(f"/api/jobs/{jid}/files/shifted.mp4?view=customer").content == b"0.49"


def test_customer_accepts_video_without_audio(client, monkeypatch):
    c, tmp = client
    video, audio = _real_media(tmp)
    monkeypatch.setenv("AUTOSYNC_PROBE", "1")
    result = c.post("/api/sync?view=customer", files={"video": ("silent.mp4", video), "audio": ("a.wav", audio)})
    assert result.status_code == 202
    assert wait(c, result.json()["job_id"])["status"] == "done"


def test_customer_reports_missing_ffmpeg_and_offset_range(client, monkeypatch):
    from autosync.serving import app as appmod

    c, _ = client
    files = {"video": ("v.mp4", b"vid"), "audio": ("a.wav", b"aud")}
    reply = c.post("/api/sync?view=customer", files=files)
    jid = reply.json()["job_id"]
    assert wait(c, jid)["status"] == "done"
    invalid = c.post(f"/api/jobs/{jid}/adjust?view=customer", data={"offset_s": "601"})
    assert invalid.status_code == 400
    assert invalid.json()["code"] == "shift_range"
    assert "-600 and +600 seconds" in invalid.json()["message"]

    monkeypatch.setenv("AUTOSYNC_PROBE", "1")
    monkeypatch.setattr(appmod.shutil, "which", lambda name: name if name == "ffprobe" else None)
    unavailable = c.post("/api/sync?view=customer", files=files)
    assert unavailable.status_code == 503
    assert unavailable.json()["code"] == "ffmpeg_missing"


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
