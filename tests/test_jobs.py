"""Server-owned sync jobs, with fixture workers and no model dependencies."""
import json
import time

import pytest

from test_api import client, wait  # noqa: F401


def submit(c, name="take.mp4", audio=b"audio"):
    response = c.post("/api/sync", files={"video": (name, b"vid"), "audio": ("take.wav", audio)})
    assert response.status_code == 202, response.text
    return response.json()["job_id"]


def test_job_details_and_history_survive_restart(client, monkeypatch):
    from autosync.serving import app

    c, tmp = client
    jid = submit(c)
    result = wait(c, jid)
    assert result["report"]["offset_s"] == 2
    assert result["names"] == {"video": "take.mp4", "audio": "take.wav"}
    assert result["sizes"] == {"video": 3, "audio": 5}
    assert result["created"] <= result["started"] <= result["finished"]
    assert result["full_log"] == ["1/5 converting", "5/5 deciding"]
    assert [step["number"] for step in result["steps"]] == [1, 5]
    assert result["steps"][0]["finished"] == result["steps"][1]["started"]
    assert (tmp / "jobs" / jid / "job.json").is_file()
    monkeypatch.setattr(app, "JOBS", app.Jobs())
    with c:
        assert c.get(f"/api/jobs/{jid}").json() == result
        assert [row["job_id"] for row in c.get("/api/jobs").json()] == [jid]


@pytest.fixture()
def slow_worker(client):
    c, tmp = client
    script = tmp / "fake_tool.py"
    original = script.read_text()
    script.write_text(original.replace(
        'out = Path(a.out); out.mkdir(parents=True, exist_ok=True)',
        '''if Path(a.audio).read_bytes() == b"SLOW":
    import subprocess, time
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    print("2/5 finding and tracking every face", flush=True)
    print(f"child is {child.pid}", flush=True)
    time.sleep(60)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)''',
    ))
    jid = submit(c, "slow.mp4", b"SLOW")
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            active = c.get("/api/jobs/active").json()
            step = (active["running"] or {}).get("current_step")
            if step and step["number"] == 2:
                break
            time.sleep(0.05)
        else:
            pytest.fail("The slow fixture did not reach step 2")
        yield c, tmp, jid
    finally:
        c.post(f"/api/jobs/{jid}/cancel")


def test_active_jobs_and_cancel_queued(slow_worker):
    c, tmp, running = slow_worker
    queued = submit(c, "queued.mp4")
    active = c.get("/api/jobs/active").json()
    assert active["running"]["job_id"] == running
    assert active["running"]["current_step"]["text"] == "finding and tracking every face"
    assert active["queued"][0]["job_id"] == queued
    assert active["queued"][0]["position"] == 2
    response = c.post(f"/api/jobs/{queued}/cancel")
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "cancelled"
    assert c.get("/api/jobs/active").json()["queued"] == []
    assert not (tmp / "jobs" / queued / "in").exists()
    assert [row["job_id"] for row in c.get("/api/jobs").json()] == [queued, running]


def test_cancel_running_releases_child_and_starts_next_job(slow_worker):
    c, tmp, running = slow_worker
    queued = submit(c)
    response = c.post(f"/api/jobs/{running}/cancel")
    assert response.status_code == 200, response.text
    ended = response.json()
    assert ended["status"] == "cancelled" and ended["finished"] >= ended["started"]
    assert not any((tmp / "jobs" / running / name).exists() for name in ("in", "out", "temp"))
    # The child inherits the log pipe. The next job cannot start while that pipe is held open.
    assert wait(c, queued, timeout=15)["status"] == "done"
    assert c.get(f"/api/jobs/{running}").json()["status"] == "cancelled"


def test_restart_marks_running_job_interrupted(client, monkeypatch):
    from autosync.serving import app

    c, tmp = client
    jid = "000000000123"
    folder = tmp / "jobs" / jid
    (folder / "temp").mkdir(parents=True)
    (folder / "temp" / "partial.wav").write_bytes(b"partial work")
    now = time.time()
    (folder / "job.json").write_text(json.dumps({
        "id": jid, "created": now - 10, "started": now - 9, "status": "running",
        "use_camera_sound": True, "steps": [{"number": 2, "total": 5, "text": "tracking", "started": now - 5}],
    }), encoding="utf-8")
    (folder / "job.log").write_text("2/5 tracking\n", encoding="utf-8")
    monkeypatch.setattr(app, "JOBS", app.Jobs())
    with c:
        assert c.get("/api/jobs/active").json() == {"running": None, "queued": []}
        result = c.get(f"/api/jobs/{jid}").json()
        assert result["status"] == "interrupted"
        assert result["full_log"] == ["2/5 tracking"] and result["finished"] >= now
        assert json.loads((folder / "job.json").read_text())["status"] == "interrupted"
        assert not (folder / "temp").exists()
