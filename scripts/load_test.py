"""(23 Nov) Load test for the AutoSync API, standard library only (urllib + threading).

Each client, --requests times: GET /health, POST /api/sync with the two files, then polls GET /api/jobs/{id} until
the job is done or failed (or --timeout). 429 (rate limit) and 503 (queue full / not ready) are counted like any other
status code, not treated as a crash. Prints and saves (--out, JSON): the count of each HTTP status code, jobs done /
failed / timed out, p50 / p95 / max latency of /health and of the POST, and the total job time p50 / p95.

Note: the server allows AUTOSYNC_RATE_PER_MIN (default 6) POSTs per minute per IP, and all the clients of this script
share one IP, so with the defaults (4 clients x 3 requests = 12 POSTs) about half of the POSTs get 429. That is
the rate limiter working; set AUTOSYNC_RATE_PER_MIN=0 on the server to measure the queue alone.

  python scripts/load_test.py --url http://localhost:8000 --video talk.mp4 --audio rec.wav --out load.json
"""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from pathlib import Path


def http(method, url, body=None, headers=None, timeout=60.0):
    """(status, seconds, json body or None). Status "error" when the server could not be reached."""
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    except (urllib.error.URLError, OSError):
        return "error", time.perf_counter() - t0, None
    dt = time.perf_counter() - t0
    try:
        data = json.loads(raw or b"null")
    except ValueError:
        data = None
    return status, dt, data


def multipart(fields, files):
    """Encode form fields and files as multipart/form-data -> (body, content type)."""
    b = uuid.uuid4().hex
    out = []
    for k, v in fields.items():
        out.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, (name, content) in files.items():
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        out.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"; filename="{name}"\r\n'
                   f"Content-Type: {ctype}\r\n\r\n".encode() + content + b"\r\n")
    out.append(f"--{b}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={b}"


def pct(xs, p):
    """Nearest-rank percentile (None for an empty list)."""
    if not xs:
        return None
    s = sorted(xs)
    return s[max(0, min(len(s) - 1, math.ceil(p / 100 * len(s)) - 1))]


def stats(xs):
    r = lambda x: None if x is None else round(x, 4)  # noqa: E731
    return {"n": len(xs), "p50": r(pct(xs, 50)), "p95": r(pct(xs, 95)), "max": r(max(xs) if xs else None)}


class Results:
    def __init__(self):
        self.lock = threading.Lock()
        self.codes = {"health": Counter(), "sync": Counter(), "poll": Counter()}
        self.lat = {"health": [], "sync": []}
        self.job_s = []
        self.jobs = Counter()

    def code(self, kind, status, dt=None):
        with self.lock:
            self.codes[kind][str(status)] += 1
            if dt is not None and kind in self.lat and status != "error":
                self.lat[kind].append(dt)


def client(args, res: Results, body: bytes, ctype: str):
    base = args.url.rstrip("/")
    for _ in range(args.requests):
        st, dt, _b = http("GET", base + "/health", timeout=30)
        res.code("health", st, dt)
        t0 = time.perf_counter()
        st, dt, b = http("POST", base + "/api/sync", body, {"Content-Type": ctype}, timeout=args.timeout)
        res.code("sync", st, dt)
        if st != 202 or not isinstance(b, dict) or "job_id" not in b:
            continue                                     # 400 / 413 / 429 / 503 / error: counted, next request
        jid, final = b["job_id"], "timeout"
        while time.perf_counter() - t0 < args.timeout:
            st, _dt, j = http("GET", f"{base}/api/jobs/{jid}", timeout=30)
            res.code("poll", st)
            if st == 200 and isinstance(j, dict) and j.get("status") in ("done", "failed"):
                final = j["status"]
                break
            time.sleep(args.poll)
        with res.lock:
            res.jobs[final] += 1
            if final in ("done", "failed"):
                res.job_s.append(time.perf_counter() - t0)


def run(args) -> dict:
    video, audio = Path(args.video), Path(args.audio)
    body, ctype = multipart({"use_camera_sound": "true" if args.camera_sound else "false"},
                            {"video": (video.name, video.read_bytes()), "audio": (audio.name, audio.read_bytes())})
    res = Results()
    t0 = time.perf_counter()
    threads = [threading.Thread(target=client, args=(args, res, body, ctype), daemon=True) for _ in range(args.clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    total = Counter()
    for c in res.codes.values():
        total.update(c)
    return {"url": args.url, "clients": args.clients, "requests_per_client": args.requests,
            "upload_bytes": len(body), "wall_s": round(time.perf_counter() - t0, 2),
            "status_codes": dict(sorted(total.items())),
            "status_codes_by_endpoint": {k: dict(sorted(v.items())) for k, v in res.codes.items()},
            "jobs": {"done": res.jobs["done"], "failed": res.jobs["failed"], "timeout": res.jobs["timeout"]},
            "latency_s": {"health": stats(res.lat["health"]), "post_sync": stats(res.lat["sync"])},
            "job_total_s": {k: v for k, v in stats(res.job_s).items() if k != "max"}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--video", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--requests", type=int, default=3, help="per client")
    ap.add_argument("--timeout", type=float, default=600.0, help="per job, seconds")
    ap.add_argument("--poll", type=float, default=2.0, help="seconds between status checks")
    ap.add_argument("--no-camera-sound", dest="camera_sound", action="store_false")
    ap.add_argument("--out", default="load_test.json")
    args = ap.parse_args(argv)
    summary = run(args)
    print(json.dumps(summary, indent=2))
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"saved {args.out}")
    return summary


if __name__ == "__main__":
    main()
