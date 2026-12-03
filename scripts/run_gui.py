"""One-click start for the AutoSync window (GUI), 28 Nov.

    python scripts/run_gui.py            (or double-click run_gui.bat on Windows / run_gui.command on macOS or Linux)

It finds the model files, checks them, starts the web page on this computer (http://127.0.0.1:8000), waits until it
answers and opens it in the browser. After that everything is done in the page; press Ctrl+C here to stop.

Arguments (all optional):
  --port N        first port to try (default 8000); if it is busy, the next 9 are tried. 0 = any free port.
  --host H        default 127.0.0.1 (only this computer). 0.0.0.0 lets other computers on the network open it.
  --ckpt PATH     trained head, best.pt                    -> AUTOSYNC_CKPT     [models/best.pt]
  --conf PATH     confidence file                          -> AUTOSYNC_CONF     [newest models/confidence*.json, *_w80* first]
  --syncnet PATH  syncnet_python folder                    -> AUTOSYNC_SYNCNET  [third_party/syncnet_python]
  --results DIRS  saved runs for the "Saved results" tab   -> AUTOSYNC_RESULTS  (several: separated by ';' on Windows, ':' or ';' elsewhere)
  --no-browser    do not open the browser
  --check         only check and print the paths, the window of error and the threshold; do not start
  --no-access-log accepted for clarity; the access log is always off (it would print IP addresses)

A path given as an argument wins; otherwise an AUTOSYNC_* variable that is already set; otherwise the default above
(next to the repository root). Exit code 2 = something is missing (one plain sentence per missing item).
Standard library + uvicorn only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from ipaddress import ip_address
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAME_MS = 40.0
PORT_TRIES = 10


def newest_confidence(models: Path):
    """The newest models/confidence*.json; a file with "_w80" in its name (fitted for the 80 ms window) comes first."""
    files = [p for p in models.glob("confidence*.json") if p.is_file()] if models.is_dir() else []
    if not files:
        return None
    w80 = [p for p in files if "_w80" in p.name]
    return max(w80 or files, key=lambda p: (p.stat().st_mtime, p.name))


def resolve_paths(args, env=None, root: Path = ROOT):
    """{"ckpt", "conf", "syncnet"} -> (path, where it came from). Argument > environment variable > default."""
    env = os.environ if env is None else env
    models = root / "models"
    conf_default = newest_confidence(models) or models / "confidence*.json"
    table = {"ckpt": ("AUTOSYNC_CKPT", models / "best.pt"),
             "conf": ("AUTOSYNC_CONF", conf_default),
             "syncnet": ("AUTOSYNC_SYNCNET", root / "third_party" / "syncnet_python")}
    out = {}
    for key, (var, default) in table.items():
        given = getattr(args, key, None)
        if given:
            out[key] = (Path(given).expanduser().resolve(), "argument --" + key)
        elif env.get(var):
            out[key] = (Path(env[var]).expanduser(), "variable " + var)
        else:
            out[key] = (Path(default), "default")
    return out


def problems(paths) -> list:
    """One plain sentence per missing item (what it is and where it was looked for)."""
    msgs = []
    ckpt, conf, sn = paths["ckpt"][0], paths["conf"][0], paths["syncnet"][0]
    if not ckpt.is_file():
        msgs.append(f"The trained model file (best.pt) was not found. I looked here: {ckpt}  "
                    f"(put it there, or give its place with --ckpt).")
    if "*" in conf.name:
        msgs.append(f"No confidence file (confidence_<name>.json) was found in the folder {conf.parent}  "
                    f"(put it there, or give its place with --conf).")
    elif not conf.is_file():
        msgs.append(f"The confidence file was not found. I looked here: {conf}  (give its place with --conf).")
    else:
        try:
            json.loads(conf.read_text(encoding="utf-8"))["m1"]
        except Exception:  # noqa: BLE001  (a plain sentence, never a stack trace)
            msgs.append(f"The confidence file {conf} cannot be read (it is not a valid AutoSync confidence file).")
    if not sn.is_dir():
        msgs.append(f"The SyncNet folder (syncnet_python) was not found. I looked here: {sn}  "
                    f"(put it there, or give its place with --syncnet).")
    else:
        for rel, what in ((Path("data") / "syncnet_v2.model", "SyncNet weights (syncnet_v2.model)"),
                          (Path("detectors") / "s3fd" / "weights" / "sfd_face.pth", "face detector weights (sfd_face.pth)")):
            if not (sn / rel).is_file():
                msgs.append(f"The {what} were not found. I looked here: {sn / rel}  "
                            f"(download them into the SyncNet folder).")
    tool = Path(os.environ.get("AUTOSYNC_TOOL") or ROOT / "scripts" / "autosync_sync.py")
    if not tool.is_file():
        msgs.append(f"The AutoSync tool script was not found. I looked here: {tool}")
    for mod, pip in (("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("multipart", "python-multipart")):
        if importlib.util.find_spec(mod) is None:
            msgs.append(f"The Python package {pip} is not installed. Install it with:  pip install {pip}")
    return msgs


def window_and_threshold(conf: Path):
    """(window_ms, face_auto) read from the confidence file, as the server reads them; None when not there."""
    try:
        m1 = json.loads(conf.read_text(encoding="utf-8"))["m1"]
    except Exception:  # noqa: BLE001
        return None, None
    try:
        window = float(m1.get("tol_frames", 1)) * FRAME_MS
    except (TypeError, ValueError):
        window = None
    theta = m1.get("theta")
    return window, (float(theta) if isinstance(theta, (int, float)) else None)


def open_socket(host: str, port: int):
    """A listening-ready socket on the first free port of port .. port+9 (port 0: any free port). (sock, port)."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    tries = [0] if port == 0 else range(port, port + PORT_TRIES)
    for p in tries:
        s = socket.socket(family, socket.SOCK_STREAM)
        if os.name != "nt":                       # on Windows SO_REUSEADDR would let two servers share one port
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, p))
            return s, s.getsockname()[1]
        except OSError:
            s.close()
    return None, None


def say(text: str):
    print(text, flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Start the AutoSync window (GUI) on this computer.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--ckpt")
    ap.add_argument("--conf")
    ap.add_argument("--syncnet")
    ap.add_argument("--results")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-access-log", action="store_true", help="always on")
    args = ap.parse_args(argv)

    paths = resolve_paths(args)
    msgs = problems(paths)
    if args.check or msgs:
        for key, label in (("ckpt", "trained model  "), ("conf", "confidence file"), ("syncnet", "SyncNet folder ")):
            say(f"{label}  {paths[key][0]}   ({paths[key][1]})")
    if msgs:
        say("")
        say("AutoSync cannot start yet:")
        for m in msgs:
            say("  - " + m)
        return 2
    window, theta = window_and_threshold(paths["conf"][0])
    win_txt = f"{window:g} ms ({round(window / FRAME_MS)} frame{'s' if round(window / FRAME_MS) != 1 else ''})" \
        if window is not None else "not given in the confidence file"
    say(f"window of error   right answer = within {win_txt}")
    say(f"automatic answer  when the confidence is >= {theta:g}" if theta is not None
        else "automatic answer  (no threshold in the confidence file)")
    if args.check:
        say("All files found. Start without --check to open the page.")
        return 0

    # the server reads its settings from these variables (an argument always wins; a variable already set is kept)
    names = {"ckpt": "AUTOSYNC_CKPT", "conf": "AUTOSYNC_CONF", "syncnet": "AUTOSYNC_SYNCNET"}
    for key, var in names.items():
        os.environ[var] = str(paths[key][0])
    if args.results:
        os.environ["AUTOSYNC_RESULTS"] = args.results if os.name == "nt" else args.results.replace(";", ":")
    if not os.environ.get("AUTOSYNC_WORK"):
        os.environ["AUTOSYNC_WORK"] = str(Path(tempfile.gettempdir()) / "autosync_jobs")
    if not os.environ.get("AUTOSYNC_MODEL_NAME"):            # "confidence_m1_w80.json" -> model "m1_w80" on the page
        m = re.fullmatch(r"confidence[_-](.+)\.json", paths["conf"][0].name)
        if m and paths["ckpt"][0].parent.name in ("models", ""):
            os.environ["AUTOSYNC_MODEL_NAME"] = m.group(1)

    sock, port = open_socket(args.host, args.port)
    if sock is None:
        say(f"Ports {args.port} to {args.port + PORT_TRIES - 1} are all busy. Close the other program that uses them, "
            f"or start with another port, for example:  --port 9000")
        return 2
    if ip_address(sock.getsockname()[0]).is_loopback:
        os.environ.setdefault("AUTOSYNC_DEV", "1")
    if args.port and port != args.port:
        say(f"Port {args.port} is busy, so AutoSync uses port {port}.")
    if args.host in ("0.0.0.0", "::"):
        say("Note: --host " + args.host + " lets other computers on this network open the page.")
    url_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else (f"[{args.host}]" if ":" in args.host else args.host)
    url = f"http://{url_host}:{port}"

    sys.path.insert(0, str(ROOT / "src"))
    try:
        import uvicorn
        from autosync.serving.app import app
    except Exception as e:  # noqa: BLE001
        sock.close()
        say(f"The AutoSync page could not be loaded ({type(e).__name__}: {e}). Check that the project's packages "
            f"are installed (pip install -r docker/requirements-serve.txt).")
        return 2

    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=port, log_level="warning", access_log=False))
    result = {"code": 0}

    def wait_then_open():
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never through a proxy
        t0 = time.time()
        while time.time() - t0 < 30:
            if server.should_exit:
                return
            try:
                with opener.open(url + "/health", timeout=2) as r:
                    r.read()
                break
            except urllib.error.HTTPError:        # 503 still means the page answers
                break
            except OSError:
                time.sleep(0.2)
        else:
            say("The page did not answer within 30 seconds, so AutoSync was stopped. Please try again.")
            result["code"] = 1
            server.should_exit = True
            return
        if not args.no_browser:
            try:
                webbrowser.open(url)
            except Exception:  # noqa: BLE001
                pass
        say(f"AutoSync is running at {url}  (press Ctrl+C to stop)")

    threading.Thread(target=wait_then_open, daemon=True).start()
    try:
        server.run(sockets=[sock])
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
    say("AutoSync stopped.")
    return result["code"]


if __name__ == "__main__":
    sys.exit(main())
