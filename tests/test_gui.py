"""(28 Nov, GUI step) The web page shows the 80 ms window and the threshold from /api/info, and scripts/run_gui.py
starts it with one command. Same fake tool as tests/test_api.py: no GPU, model weights or SyncNet needed."""
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from test_api import FAKE_TOOL, client, wait  # noqa: E402,F401  (client is a pytest fixture)

REPO = Path(__file__).resolve().parents[1]
RUN_GUI = REPO / "scripts" / "run_gui.py"
GUI_SCRIPT = REPO / "src" / "autosync" / "serving" / "static" / "sync.js"


# ---- 1. the page ----------------------------------------------------------------------------------------------------

def test_dashboard_modes_declare_favicon(client):
    c, _ = client
    c.cookies.clear()
    for path in ("/", "/dev"):
        response = c.get(path)
        assert response.status_code == 200
        assert '<link rel="icon" href="data:,">' in response.text


def test_gui_modes_share_the_theme(client):
    c, _ = client
    theme_urls = set()
    for mode in ("user", "developer"):
        assert c.post("/mode", data={"mode": mode}).status_code == 200
        response = c.get("/")
        assert response.status_code == 200
        theme_link = re.search(r'href="(/static/theme\.css\?v=[0-9a-f]{12})"', response.text)
        assert theme_link
        theme_urls.add(theme_link.group(1))
        assert re.search(r'src="/static/sync\.js\?v=[0-9a-f]{12}"', response.text)
        assert f'value="{mode}" aria-pressed="true"' in response.text
        assert ('class="badge dev-badge"' in response.text) == (mode == "developer")
    assert len(theme_urls) == 1
    theme = c.get(theme_urls.pop())
    assert theme.status_code == 200
    assert theme.headers["content-type"].startswith("text/css")


def test_user_page_keeps_upload_progress_and_preview(client):
    c, _ = client
    c.post("/mode", data={"mode": "user"})
    html = c.get("/").text
    assert "within 1 frame (40 ms)" not in html            # the window now comes from api/info / the report
    assert "within 1 frame (right)" not in html and "Calib split are within 1 frame" not in html
    for i in ('id="missing_box"', 'id="video_pick"', 'id="audio_pick"', 'id="friendly_reason"'):
        assert i in html, i
    for ext in (".mp4", ".mov", ".mkv", ".webm", ".wav", ".mp3", ".m4a", ".flac"):
        assert ext in html, ext
    for i in ("go", "del", "v_before", "v_after", "job_steps", "quick_nudge", "touch", "job_history", "dl_synced"):
        assert f'id="{i}"' in html, i
    assert "http://" not in html.replace("http://www.w3.org", "") and "https://" not in html   # works offline


def test_after_controls_are_shared_and_default_to_one_frame(client):
    c, _ = client
    markup = []
    for mode in ("user", "developer"):
        c.post("/mode", data={"mode": mode})
        html = c.get("/").text
        controls = html[html.index('id="quick_nudge"'):html.index('id="nudge_message"')]
        assert controls.count("<button ") == 3
        assert 'aria-label="Shift audio later by 40 ms">−</button>' in controls
        assert 'aria-label="Shift audio earlier by 40 ms">+</button>' in controls
        assert controls.index('data-direction="earlier"') < controls.index('id="reset_after"') < controls.index("Shift by")
        assert 'title="Reset to AutoSync\'s answer"' in controls
        assert 'aria-label="Reset audio offset to AutoSync\'s answer" disabled>Reset</button>' in controls
        assert '<option value="40" selected>40 ms (1 frame)</option>' in controls
        assert re.findall(r'<option value="([^"]+)"', controls) == ["10", "20", "40", "80", "100", "250", "500", "1000", "custom"]
        assert 'min="1" max="5000" step="1"' in controls
        markup.append(controls)
    assert markup[0] == markup[1]


def test_info_window_80_with_tol_frames_2_and_40_without(client):
    """Backend behaviour the page relies on (only asserted here, not changed)."""
    c, tmp = client
    (tmp / "conf.json").write_text(json.dumps({"m1": {"theta": 0.75, "theta_match": 0.6, "theta_nomatch": 0.2, "tol_frames": 2}}))
    i = c.get("/api/info").json()
    assert i["window_ms"] == 80 and i["thresholds"]["face_auto"] == 0.75
    assert any("2 frames (80 ms)" in x for x in i["decision_rule"])
    (tmp / "conf.json").write_text(json.dumps({"m1": {"theta": 0.846, "theta_match": 0.6, "theta_nomatch": 0.2}}))
    assert c.get("/api/info").json()["window_ms"] == 40


def test_page_script_passes_a_syntax_check():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    p = subprocess.run([node, "--check", str(GUI_SCRIPT)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


# ---- 2. scripts/run_gui.py --------------------------------------------------------------------------------------------

def fake_install(tmp, tol_frames=2, theta=0.75):
    """models/best.pt, models/confidence_*.json and third_party/syncnet_python with the two weight files."""
    m = tmp / "models"
    m.mkdir(parents=True, exist_ok=True)
    (m / "best.pt").write_bytes(b"x")
    m1 = {"theta": theta, "theta_match": 0.6, "theta_nomatch": 0.2}
    if tol_frames is not None:
        m1["tol_frames"] = tol_frames
    conf = m / "confidence_fake_w80.json"
    conf.write_text(json.dumps({"m1": m1}))
    sn = tmp / "third_party" / "syncnet_python"
    (sn / "data").mkdir(parents=True, exist_ok=True)
    (sn / "detectors" / "s3fd" / "weights").mkdir(parents=True, exist_ok=True)
    (sn / "data" / "syncnet_v2.model").write_bytes(b"x")
    (sn / "detectors" / "s3fd" / "weights" / "sfd_face.pth").write_bytes(b"x")
    tool = tmp / "fake_tool.py"
    tool.write_text(FAKE_TOOL)
    return {"ckpt": m / "best.pt", "conf": conf, "syncnet": sn, "tool": tool}


def clean_env(tmp, tool):
    env = {k: v for k, v in os.environ.items() if not k.startswith("AUTOSYNC_")}
    env.update({"AUTOSYNC_TOOL": str(tool), "AUTOSYNC_WORK": str(tmp / "jobs"), "AUTOSYNC_PROBE": "0",
                "PYTHONUNBUFFERED": "1"})
    return env


def run_gui(args, env, timeout=60):
    return subprocess.run([sys.executable, str(RUN_GUI), *args], capture_output=True, text=True, env=env,
                          timeout=timeout, cwd=str(REPO))


def path_args(f):
    return ["--ckpt", str(f["ckpt"]), "--conf", str(f["conf"]), "--syncnet", str(f["syncnet"])]


def test_check_prints_paths_window_and_threshold(tmp_path):
    f = fake_install(tmp_path)
    p = run_gui(["--check", *path_args(f)], clean_env(tmp_path, f["tool"]))
    assert p.returncode == 0, p.stdout + p.stderr
    assert "80 ms (2 frames)" in p.stdout and ">= 0.75" in p.stdout
    assert str(f["ckpt"]) in p.stdout and "Traceback" not in p.stdout + p.stderr


def test_check_old_confidence_file_says_40_ms(tmp_path):
    f = fake_install(tmp_path, tol_frames=None, theta=0.831)
    p = run_gui(["--check", *path_args(f)], clean_env(tmp_path, f["tool"]))
    assert p.returncode == 0 and "40 ms (1 frame)" in p.stdout and ">= 0.831" in p.stdout


def test_missing_checkpoint_gives_exit_2_and_a_plain_sentence(tmp_path):
    f = fake_install(tmp_path)
    args = ["--check", "--ckpt", str(tmp_path / "nope" / "best.pt"), "--conf", str(f["conf"]), "--syncnet", str(f["syncnet"])]
    p = run_gui(args, clean_env(tmp_path, f["tool"]))
    out = p.stdout + p.stderr
    assert p.returncode == 2 and "Traceback" not in out
    assert "The trained model file (best.pt) was not found. I looked here:" in out and str(tmp_path / "nope") in out
    # without --check it also stops before starting anything
    p = run_gui(args[1:] + ["--no-browser"], clean_env(tmp_path, f["tool"]))
    assert p.returncode == 2 and "Traceback" not in p.stdout + p.stderr and "running at" not in p.stdout


def test_missing_syncnet_weights_are_named(tmp_path):
    f = fake_install(tmp_path)
    (f["syncnet"] / "data" / "syncnet_v2.model").unlink()
    p = run_gui(["--check", *path_args(f)], clean_env(tmp_path, f["tool"]))
    assert p.returncode == 2 and "syncnet_v2.model" in p.stdout and "Traceback" not in p.stdout + p.stderr


def _load_run_gui():
    spec = importlib.util.spec_from_file_location("run_gui", RUN_GUI)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_defaults_next_to_the_repository_prefer_w80(tmp_path):
    rg = _load_run_gui()
    f = fake_install(tmp_path)
    old = tmp_path / "models" / "confidence_m1.json"
    old.write_text(json.dumps({"m1": {"theta": 0.83}}))
    os.utime(old, (time.time() + 100, time.time() + 100))          # newer, but not fitted for 80 ms
    args = type("A", (), {"ckpt": None, "conf": None, "syncnet": None})()
    p = rg.resolve_paths(args, env={}, root=tmp_path)
    assert p["ckpt"][0] == f["ckpt"] and p["conf"][0] == f["conf"] and p["syncnet"][0] == f["syncnet"]
    # an environment variable wins over the default, an argument wins over both
    p = rg.resolve_paths(args, env={"AUTOSYNC_CONF": str(old)}, root=tmp_path)
    assert p["conf"][0] == old
    args.conf = str(f["conf"])
    assert rg.resolve_paths(args, env={"AUTOSYNC_CONF": str(old)}, root=tmp_path)["conf"][0] == f["conf"].resolve()


def _can_listen():
    try:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
        return True
    except OSError:
        return False


def _start(args, env):
    """Start run_gui.py; return (process, url) once it prints its address, else fail with its output."""
    proc = subprocess.Popen([sys.executable, "-u", str(RUN_GUI), *args], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=env, cwd=str(REPO))
    lines, t0 = [], time.time()
    while time.time() - t0 < 40:
        line = proc.stdout.readline()
        if not line:
            break
        lines.append(line)
        m = re.search(r"AutoSync is running at (http://\S+)", line)
        if m:
            return proc, m.group(1), lines
    proc.kill()
    raise AssertionError("run_gui.py did not start:\n" + "".join(lines))


def _get(url, timeout=5):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


@pytest.mark.skipif(not _can_listen(), reason="this sandbox does not allow sockets")
def test_run_gui_really_starts_and_answers(tmp_path):
    f = fake_install(tmp_path)
    proc, url, lines = _start(["--no-browser", "--port", "0", *path_args(f)], clean_env(tmp_path, f["tool"]))
    try:
        assert url.startswith("http://127.0.0.1:") and "(press Ctrl+C to stop)" in lines[-1]
        st, body = _get(url + "/health")
        assert st == 200 and json.loads(body)["ok"] is True
        st, body = _get(url + "/api/info")
        assert st == 200 and json.loads(body)["ready"] is True
        st, body = _get(url + "/")
        assert st == 200 and b'id="friendly_reason"' in body
        assert b'value="developer" aria-pressed="false">Developer</button>' in body
    finally:
        proc.terminate()
        out = proc.communicate(timeout=20)[0]
    full = "".join(lines) + out
    assert "Traceback" not in full
    assert '"GET /health' not in full and "127.0.0.1:" not in full.replace(url, "")   # no access log, no IP lines


@pytest.mark.skipif(not _can_listen(), reason="this sandbox does not allow sockets")
def test_busy_port_takes_the_next_one(tmp_path):
    f = fake_install(tmp_path)
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy = blocker.getsockname()[1]
    try:
        proc, url, lines = _start(["--no-browser", "--port", str(busy), *path_args(f)], clean_env(tmp_path, f["tool"]))
        try:
            assert f"Port {busy} is busy, so AutoSync uses port" in "".join(lines)
            assert not url.endswith(f":{busy}") and _get(url + "/health")[0] == 200
        finally:
            proc.terminate()
            proc.communicate(timeout=20)
    finally:
        blocker.close()


# ---- 3. the page in a real (headless) browser, when Playwright + Chromium are available -----------------------------

def _browser():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None
    return sync_playwright


@pytest.mark.skipif(not _can_listen(), reason="this sandbox does not allow sockets")
def test_page_in_a_browser_shows_the_80_ms_window(tmp_path):
    sp = _browser()
    if sp is None:
        pytest.skip("playwright is not installed")
    f = fake_install(tmp_path)
    proc, url, _ = _start(["--no-browser", "--port", "0", *path_args(f)], clean_env(tmp_path, f["tool"]))
    try:
        with sp() as p:
            try:
                b = p.chromium.launch()
            except Exception as e:  # noqa: BLE001
                pytest.skip(f"no Chromium: {e}")
            pg = b.new_page()
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            assert pg.request.post(url + "/mode", form={"mode": "developer"}).ok
            pg.goto(url + "/")
            pg.wait_for_selector("#strip_window")
            strip = pg.inner_text("#strip")
            assert "within 80 ms" in strip and "≥ 0.75" in strip and "model fake_w80" in strip
            assert "undefined" not in strip and "NaN" not in strip
            (tmp_path / "v.mp4").write_bytes(b"vid")
            (tmp_path / "a.wav").write_bytes(b"aud")
            pg.set_input_files("#in_video", str(tmp_path / "v.mp4"))
            pg.set_input_files("#in_audio", str(tmp_path / "a.wav"))
            assert "v.mp4" in pg.inner_text("#video_pick") and "KB" in pg.inner_text("#video_pick")
            pg.click("#go")
            pg.wait_for_selector("#result:not(.hidden)", timeout=30000)
            pg.get_by_text("Decision details", exact=True).click()
            assert "within 2 frames (80 ms)" in pg.inner_text("#rule_why")
            assert pg.inner_text("#t_tol") == "AutoSync counts an answer as right within ±80 ms (2 frames)"
            # the +/- buttons keep the focus after a click
            pg.click(".nudge button[data-d='0.04']")
            assert pg.evaluate("document.activeElement.dataset.d") == "0.04"
            assert errors == [], errors
            b.close()
    finally:
        proc.terminate()
        proc.communicate(timeout=20)


@pytest.mark.skipif(not _can_listen(), reason="this sandbox does not allow sockets")
def test_page_says_when_model_files_are_missing_and_when_the_program_closed(tmp_path):
    """The "closed" message: run_gui.py is stopped while the page polls a job. The missing-files box: api/info is
    answered by the browser with a missing file."""
    sp = _browser()
    if sp is None:
        pytest.skip("playwright is not installed")
    f = fake_install(tmp_path)
    slow = tmp_path / "slow_tool.py"                       # a job that runs long enough to stop the server under it
    slow.write_text("import time; time.sleep(30)\n")
    env = clean_env(tmp_path, slow)
    proc, url, _ = _start(["--no-browser", "--port", "0", *path_args(f)], env)
    try:
        with sp() as p:
            try:
                b = p.chromium.launch()
            except Exception as e:  # noqa: BLE001
                pytest.skip(f"no Chromium: {e}")
            pg = b.new_page()
            page_html = pg.goto(url + "/").text()
            pg.wait_for_selector("#f:not(.hidden)")
            assert pg.is_hidden("#missing_box") and pg.is_enabled("#go")
            (tmp_path / "v.mp4").write_bytes(b"vid")
            (tmp_path / "a.wav").write_bytes(b"aud")
            pg.set_input_files("#in_video", str(tmp_path / "v.mp4"))
            pg.set_input_files("#in_audio", str(tmp_path / "a.wav"))
            pg.click("#go")
            pg.wait_for_function("document.getElementById('state').textContent.startsWith('Working')", timeout=20000)
            proc.terminate()
            proc.communicate(timeout=20)
            pg.wait_for_function("document.getElementById('state').textContent.includes('The program was closed')",
                                 timeout=20000)
            assert pg.inner_text("#state") == ("Failed: The program was closed. Start it again with run_gui and "
                                               "reload this page.")
            # the missing-files box: same page, with api/info answering that a file is missing
            pg.route("**/api/info", lambda r: r.fulfill(status=200, content_type="application/json", body=json.dumps(
                {"ready": False})))
            # Reuse the script and page after the launcher stops.
            pg.route("**/static/sync.js?*", lambda r: r.fulfill(path=str(GUI_SCRIPT), content_type="text/javascript"))
            pg.route("**/", lambda r: r.fulfill(status=200, content_type="text/html", body=page_html))
            pg.goto(url + "/")
            pg.wait_for_selector("#missing_box:not(.hidden)")
            assert pg.inner_text("#missing_box") == "Sync is unavailable. Ask the person who set up AutoSync for help."
            assert pg.is_disabled("#go")
            b.close()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.communicate(timeout=20)
