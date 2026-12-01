"""28 Nov: the 80 ms window of error (tol_frames) in the confidence file, and scripts/window_threshold_report.py."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from autosync.eval.confidence import Calibrator, calibration_pairs, fit_calibrator

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["split", "group", "level", "mode", "clip", "audio_clip", "speaker", "same_speaker", "is_match", "video_s",
          "face_cov", "m1_match_p", "m1_offset_p", "m1_margin", "b_conf", "m1_tau_s", "m1_err_s", "b_tau_s", "b_err_s",
          "g_psr", "g_err_s", "control"]


def _rows(n=900, split="calib", seed=0, tag="c"):
    """Synthetic predictions. Right-file rows: 55 % exact, 20 % one frame off, 15 % two frames off, 10 % far. The head's
    offset probability tracks the error, so a window of 80 ms makes more answers 'right' than a window of 40 ms."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        clip = f"{tag}{i}"
        mode = "CAM" if i % 3 == 0 else "VID"
        for is_match in (1, 0):
            if is_match:
                frames = rng.choice([0, 1, 2, 9], p=[0.55, 0.20, 0.15, 0.10]) * rng.choice([-1, 1])
                err = frames * 0.04
                p_off = {0: 0.9, 1: 0.8, 2: 0.65, 9: 0.2}[abs(int(frames))] + rng.normal(0, 0.05)
                mp = 0.85 + rng.normal(0, 0.05)
            else:
                err, p_off, mp = "", 0.3 + rng.normal(0, 0.1), 0.15 + rng.normal(0, 0.08)
            rows.append({"split": split, "group": "g", "level": "C0", "mode": mode, "clip": clip, "audio_clip": clip if is_match else "x",
                         "speaker": f"s{i % 5}", "same_speaker": "0", "is_match": str(is_match), "video_s": "4", "face_cov": "1",
                         "m1_match_p": f"{np.clip(mp, 0.01, 0.99):.4f}", "m1_offset_p": f"{np.clip(p_off, 0.01, 0.99):.4f}",
                         "m1_margin": f"{rng.uniform(0, 0.5):.4f}", "b_conf": f"{rng.uniform(0, 3):.4f}",
                         "m1_tau_s": "1.0", "m1_err_s": "" if err == "" else f"{err:.4f}", "b_tau_s": "1.0",
                         "b_err_s": "" if err == "" else f"{err:.4f}", "g_psr": f"{rng.uniform(0, 5):.3f}",
                         "g_err_s": "" if err == "" or mode != "CAM" else f"{err:.4f}", "control": ""})
    return rows


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def test_old_calibrator_files_mean_one_frame():
    assert Calibrator("m1").tol_frames == 1
    d = {"method": "m1", "theta": 0.8}                      # a file from before 28 Nov has no tol_frames
    assert Calibrator(**d).tol_frames == 1


def test_wider_window_gives_a_lower_theta_and_is_saved():
    pairs = calibration_pairs(_rows())
    c1 = fit_calibrator(pairs, "m1", tol_frames=1)
    c2 = fit_calibrator(pairs, "m1", tol_frames=2)
    assert (c1.tol_frames, c2.tol_frames) == (1, 2)
    assert c2.theta <= c1.theta + 1e-9          # more answers count as right, so the 95 % line moves down (or stays)
    assert np.isfinite(c2.theta)
    y1 = sum(1 for r in pairs if r["m1_err_s"] != "" and abs(float(r["m1_err_s"])) <= 0.04 + 1e-6)
    y2 = sum(1 for r in pairs if r["m1_err_s"] != "" and abs(float(r["m1_err_s"])) <= 0.08 + 1e-6)
    assert y2 > y1


def test_report_script_writes_the_80ms_file(tmp_path):
    calib, val = tmp_path / "calib.csv", tmp_path / "val_grid.csv"
    _write(calib, _rows(900, "calib", 0, "c"))
    _write(val, _rows(500, "val", 1, "v"))
    conf = tmp_path / "confidence_old.json"
    c1 = fit_calibrator(calibration_pairs(_rows(900, "calib", 0, "c")), "m1", tol_frames=1)
    conf.write_text(json.dumps({"m1": c1.__dict__, "offset_bias_s": 0.0}))
    out = tmp_path / "confidence_w80.json"
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "window_threshold_report.py"), "--conf", str(conf), "--calib", str(calib),
                        "--calib-rl", str(calib), "--val", f"grid={val}", "--out-conf", str(out)],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr[-1500:]
    new = json.loads(out.read_text())
    assert new["window_ms"] == 80 and new["m1"]["tol_frames"] == 2 and new["offset_bias_s"] == 0.0
    assert new["m1"]["theta"] <= c1.theta + 1e-9 and "previous_file" in new
    assert json.loads(conf.read_text())["m1"]["tol_frames"] == 1          # the old file is never changed
    assert "A now" in p.stdout and "C refit 80 ms" in p.stdout and "E refit" in p.stdout and "Acc@80 ms" in p.stdout
    rep = json.loads(out.with_suffix(".report.json").read_text())
    assert rep["theta_final"] == new["m1"]["theta"]


def test_theta_can_be_forced(tmp_path):
    calib = tmp_path / "calib.csv"
    _write(calib, _rows(600, "calib", 2, "c"))
    conf = tmp_path / "confidence_old.json"
    conf.write_text(json.dumps({"m1": fit_calibrator(calibration_pairs(_rows(600, "calib", 2, "c")), "m1").__dict__}))
    out = tmp_path / "forced.json"
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "window_threshold_report.py"), "--conf", str(conf), "--calib", str(calib),
                        "--theta", "0.75", "--out-conf", str(out)], capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr[-1500:]
    assert json.loads(out.read_text())["m1"]["theta"] == 0.75 and "forced with --theta" in p.stdout


def test_report_py_survives_the_new_confidence_file(tmp_path):
    """report.py used to build a Calibrator from every key of the file, which fails on offset_bias_s / window_ms."""
    rows = _rows(300, "val", 3, "v")
    _write(tmp_path / "val.csv", rows)
    cal = fit_calibrator(calibration_pairs(_rows(600, "calib", 4, "c")), "m1", tol_frames=2)
    (tmp_path / "conf.json").write_text(json.dumps({"m1": cal.__dict__, "offset_bias_s": 0.01, "window_ms": 80}))
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "report.py"), "--pred", str(tmp_path / "val.csv"),
                        "--conf", str(tmp_path / "conf.json"), "--out", str(tmp_path / "rep")],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr[-1500:]


def test_timing_fix_is_added_to_the_errors_like_the_tool_does(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import window_threshold_report as W
    rows = [{"m1_err_s": "-0.0400", "is_match": "1"}, {"m1_err_s": "", "is_match": "0"}]
    out = W.with_bias(rows, 0.0167)
    assert abs(float(out[0]["m1_err_s"]) - (-0.0233)) < 1e-6 and out[1]["m1_err_s"] == ""
    assert rows[0]["m1_err_s"] == "-0.0400"                          # the input rows are not changed


def test_tiktok_a_block_counts_automatic_answers_from_status_and_saved_tracks(tmp_path):
    """28 Nov bug: the block compared the 'match' column with "True" (the tool writes yes/no/unsure), so it always found 0
    automatic answers. A = the saved status; B (another line) = the decision made again from the saved tracks."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import window_threshold_report as W
    folder = tmp_path / "wild"
    spec = [  # case, expected_tau, found_tau, match, status, confidence, method, tracks (match_p, confidence)
        ("shift+0.0", 0.0, 0.04, "unsure", "review", 0.80, "face model (track 0)", [(0.9, 0.80)]),
        ("shift+1.0", 1.0, 1.04, "yes", "auto", 0.90, "face model (track 0)", [(0.95, 0.90)]),
        ("shift+2.0", 2.0, 2.16, "unsure", "review", 0.78, "face model (track 0)", [(0.9, 0.78)]),
        ("mismatch", "", "", "unsure", "review", 0.78, "face model (track 0)", [(0.7, 0.78)]),
        ("mismatch2", "", "", "unsure", "review", 0.80, "face model (track 0)", [(0.3, 0.80)]),
    ]
    out_rows = []
    for case, exp, found, match, status, conf, method, tracks in spec:
        d = folder / "clip1" / case
        d.mkdir(parents=True)
        (d / "report.json").write_text(json.dumps({"tracks": [{"match_p": m, "confidence": c} for m, c in tracks]}))
        kind = "mismatch" if case.startswith("mismatch") else case
        out_rows.append({"video": "clip1", "case": kind if kind == "mismatch" else case, "expected_tau": exp, "found_tau": found,
                         "err": "", "err_rel": "", "match": match, "status": status, "confidence": conf, "method": method})
    out_rows[4]["case"] = "mismatch"
    out_rows[4]["video"] = "clip2"                                          # a second wrong-sound case on its own clip
    (folder / "clip2" / "mismatch").mkdir(parents=True)
    (folder / "clip2" / "mismatch" / "report.json").write_text(json.dumps({"tracks": [{"match_p": 0.3, "confidence": 0.80}]}))
    with open(folder / "wild_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    res = W.wild_block(folder, 0.0, old_theta=0.831, try_theta=0.75, theta_match=0.6)
    assert (res["shifted"], res["mismatch"]) == (3, 2)
    a, b = res["A"], res["B"]
    assert a["n_auto"] == 1 and a["wrong_sound_auto"] == 0              # only the saved 'auto' answer
    assert b["n_auto"] == 3 and abs(b["auto_share"] - 1.0) < 1e-9       # lowering the line makes the two 'review' cases automatic
    assert b["wrong_sound_auto"] == 1                                    # the wrong sound with match_p 0.7 gets through, not the 0.3 one
    assert abs(b["right40"] - 2 / 3) < 1e-9 and abs(b["right80"] - 2 / 3) < 1e-9   # errors: 1, 1 and 4 frames


def _wild_folder(folder, spec):
    """spec: (clip, case, expected, found, status, confidence, [(match_p, confidence)]) -> wild_results.csv + report.json files."""
    rows = []
    for clip, case, exp, found, status, conf, tracks in spec:
        d = Path(folder) / clip / case
        d.mkdir(parents=True, exist_ok=True)
        (d / "report.json").write_text(json.dumps({"tracks": [{"match_p": m, "confidence": c} for m, c in tracks]}))
        err = "" if exp == "" else round((found - exp) / 0.04, 2)
        rows.append({"video": clip, "case": case, "expected_tau": exp, "found_tau": found, "err": err, "err_rel": "",
                     "match": "yes" if status == "auto" else "unsure", "status": status, "confidence": conf, "method": "face model (track 0)"})
    with open(Path(folder) / "wild_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_tiktok_a_lines_script_decides_the_same_run_again_at_another_line(tmp_path):
    shifted = [("clip1", f"shift{s:+.1f}", s, s + 0.04 * k) for s, k in ((-1.0, 0), (0.0, 1), (0.6, 2), (1.8, 0))]
    mism = [("clip1", "mismatch", "", "", "review", 0.78, [(0.7, 0.78)])]
    # the old file (line 0.831): one answer automatic, errors 0, 1, 2, 0 frames
    old = [(c, k, e, f, "auto" if i == 0 else "review", 0.9 if i == 0 else 0.5, [(0.9, 0.9 if i == 0 else 0.5)])
           for i, (c, k, e, f) in enumerate(shifted)] + [("clip1", "mismatch", "", "", "review", 0.5, [(0.7, 0.5)])]
    # the new file (line 0.823): same answers, the confidences are higher; the wrong sound has confidence 0.78 (a line of 0.75 would sync it)
    new = [(c, k, e, f, "auto" if i < 2 else "review", 0.85 if i < 2 else 0.78, [(0.9, 0.85 if i < 2 else 0.78)])
           for i, (c, k, e, f) in enumerate(shifted)] + mism
    _wild_folder(tmp_path / "old", old)
    _wild_folder(tmp_path / "new", new)
    (tmp_path / "old.json").write_text(json.dumps({"m1": {"theta": 0.831, "theta_match": 0.6}, "offset_bias_s": 0.0}))
    (tmp_path / "new.json").write_text(json.dumps({"m1": {"theta": 0.823, "theta_match": 0.616, "tol_frames": 2}, "offset_bias_s": 0.0}))
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "tiktok_a_lines.py"), "--old-run", str(tmp_path / "old"), "--old-conf",
                        str(tmp_path / "old.json"), "--new-run", str(tmp_path / "new"), "--new-conf", str(tmp_path / "new.json"),
                        "--lines", "0.75", "--out", str(tmp_path / "o.json")], capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr[-1500:]
    res = json.loads((tmp_path / "o.json").read_text())
    at = {r["label"]: r["at_line"] for r in res["rows"]}
    assert at["old file, line 0.831 (40 ms)"]["n_auto"] == 1
    assert at["new file, line 0.823 (80 ms)"]["n_auto"] == 2 and at["new file, line 0.823 (80 ms)"]["wrong_sound_auto"] == 0
    assert at["new file, line 0.750 (80 ms)"]["n_auto"] == 4 and at["new file, line 0.750 (80 ms)"]["wrong_sound_auto"] == 1
    # the rule: 0.823 passes (no wrong sound, same accuracy in the window), 0.75 does not (the wrong sound is synced)
    assert res["verdicts"]["new file, line 0.823 (80 ms)"] is True and res["verdicts"]["new file, line 0.750 (80 ms)"] is False
    assert "DOES NOT PASS" in p.stdout and "PASSES" in p.stdout
