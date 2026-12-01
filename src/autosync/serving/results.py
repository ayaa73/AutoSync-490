"""Saved results on the web page (rabab, 20 Nov: "I want the validation on the website, not in Drive").

The web page can list the runs that the notebook steps already saved and open any of them like a fresh job
(decision, rule table, BEFORE / AFTER, +/- final touch). Read-only: nothing in the result folders is changed.

Folders (AUTOSYNC_RESULTS, several separated by ':'; in Colab step 25: MyDrive/autosync/tool_out and wild_out):
  any folder with a report.json       one run of the tool (steps 18, 18f, 18h, 18b ...)
  six_cases.json                       the 6-case table (step 18h, scripts/demo_six_cases.py)
  wild_results.csv (+ wild_summary.json)  the known-shift table of a model (step 18b, scripts/wild_test.py)
Run ids are "<root index>/<path inside that root>", checked so they can never leave the root.
"""
from __future__ import annotations

import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

MAX_DEPTH = 6
CACHE_S = 60.0
_cache: Dict[str, tuple] = {}


def roots(spec: str) -> List[Path]:
    return [Path(p) for p in (spec or "").split(os.pathsep) if p.strip()]


def resolve_run(spec: str, run_id: str) -> Optional[Path]:
    """The run folder for an id, or None if the id is malformed, outside its root, or has no report.json."""
    m = re.fullmatch(r"(\d+)/([^\x00]*)", run_id or "")
    rs = roots(spec)
    if not m or int(m.group(1)) >= len(rs):
        return None
    root = rs[int(m.group(1))].resolve()
    rel = m.group(2)
    if any(part in ("..", "") for part in rel.split("/")) or rel.startswith("/"):
        return None
    d = (root / rel).resolve()
    if root not in d.parents or not (d / "report.json").is_file():
        return None
    return d


def _num(x) -> Optional[float]:
    try:
        return None if x in (None, "") else float(x)
    except (TypeError, ValueError):
        return None


def _walk(root: Path):
    """Folders under root holding report.json, six_cases.json or wild_results.csv (depth-limited)."""
    out = []
    base = len(root.parts)
    for d, subdirs, files in os.walk(root):
        depth = len(Path(d).parts) - base
        if depth >= MAX_DEPTH:
            subdirs[:] = []
        subdirs.sort()
        hit = {f for f in files if f in ("report.json", "six_cases.json", "wild_results.csv")}
        if hit:
            out.append((Path(d), hit))
    return out


def _run_row(rid: str, d: Path, root: Path) -> dict:
    try:
        r = json.loads((d / "report.json").read_text())
    except Exception:  # noqa: BLE001  (a half-written report is skipped, not fatal)
        r = {}
    return {"run": rid, "name": str(d.relative_to(root)), "status": r.get("status"), "offset_s": r.get("offset_s"),
            "confidence": r.get("confidence"), "method": r.get("method")}


def list_results(spec: str, refresh: bool = False, window_frames: int = 1) -> dict:
    """window_frames = the window of error that counts as right (28 Nov: 2 = 80 ms; it comes from the confidence file)."""
    now = time.time()
    ck = (spec, window_frames)
    if not refresh and ck in _cache and now - _cache[ck][0] < CACHE_S:
        return _cache[ck][1]
    tables, others = [], []
    for i, root in enumerate(roots(spec)):
        if not root.is_dir():
            continue
        root = root.resolve()
        found = _walk(root)
        covered = set()
        rid = lambda d: f"{i}/{d.relative_to(root).as_posix()}"   # noqa: E731
        for d, hit in found:
            if "six_cases.json" in hit:
                try:
                    js = json.loads((d / "six_cases.json").read_text())
                    rows = js["rows"]
                except Exception:  # noqa: BLE001
                    continue
                trows = []
                for r in rows:
                    sub = next((s for s in sorted(d.iterdir()) if s.is_dir() and s.name.startswith(f"{r['case']}_")
                                and (s / "report.json").is_file()), None)
                    if sub:
                        covered.add(sub)
                    trows.append({**{k: r.get(k) for k in ("case", "name", "expected", "status", "offset_s",
                                                              "reference_s", "confidence", "passed", "note")},
                                  "truth_s": r.get("reference_s"), "run": rid(sub) if sub else None})
                ref = d / "4ref_group_with_its_sound"
                if (ref / "report.json").is_file():
                    covered.add(ref)
                tables.append({"kind": "six_cases", "title": f"The 6 cases · {d.relative_to(root).as_posix()}",
                               "rows": trows, "summary": {"passed": sum(bool(r["passed"]) for r in trows),
                                                          "total": len(trows), "mode": js.get("mode")}})
            if "wild_results.csv" in hit:
                try:
                    rows = list(csv.DictReader(open(d / "wild_results.csv")))
                except Exception:  # noqa: BLE001
                    continue
                trows = []
                for r in rows:
                    sub = d / r.get("video", "") / r.get("case", "")
                    ok = (sub / "report.json").is_file()
                    if ok:
                        covered.add(sub)
                    err = _num(r.get("err"))
                    trows.append({"name": r.get("video"), "case": r.get("case"), "truth_s": _num(r.get("expected_tau")),
                                  "offset_s": _num(r.get("found_tau")), "err_frames": err, "status": r.get("status"),
                                  "confidence": _num(r.get("confidence")), "method": r.get("method"),
                                  "passed": None if r.get("case") == "mismatch" or err is None else abs(err) <= window_frames,
                                  "run": rid(sub) if ok else None})
                summ = {}
                if (d / "wild_summary.json").is_file():
                    try:
                        summ = json.loads((d / "wild_summary.json").read_text())
                    except Exception:  # noqa: BLE001
                        summ = {}
                shifted = [r for r in trows if r["case"] != "mismatch" and r["err_frames"] is not None]
                if shifted:                                   # (28 Nov) the share right in the current window of error
                    summ = {**summ, "window_frames": window_frames,
                            "within_window": sum(abs(r["err_frames"]) <= window_frames for r in shifted) / len(shifted)}
                tables.append({"kind": "known_shifts", "title": f"Known shifts · {d.relative_to(root).as_posix()}",
                               "rows": trows, "summary": summ})
        for d, hit in found:
            if "report.json" in hit and d not in covered:
                others.append(_run_row(rid(d), d, root))
    res = {"enabled": bool(roots(spec)), "tables": tables, "runs": others, "listed_at": now}
    _cache[ck] = (now, res)
    return res
