"""(28 Nov) The TikTok A safety check for the confidence line (the threshold the tool needs to sync by itself).

One TikTok A run with the NEW confidence file (refitted for the 80 ms window, wild_test.py --conf confidence_..._w80.json) saves, for every
case, the face tracks with their calibrated confidence and match probability. The tool's face decision is "the best matching track is
automatic when its confidence >= the line", so the same saved run can be decided again at any other line without running SyncNet again.
(The 18b test ignores the camera sound, so only the face rule matters; the rule 'two confident faces must agree' is not re-applied.)

Prints, for the old final model (old line, 40 ms file, saved rows + its timing fix) and for the new file at each line asked:
within 40 ms, within 80 ms (all shifted cases), automatic share, share of the automatic answers right within 80 ms, and how many
wrong-sound cases were synced by themselves. Then the rule written BEFORE the result (28 Nov) for freezing a line:
  (a) wrong sound synced by itself: none, as with the old line, AND
  (b) within 80 ms (all shifted cases) not lower than the old run's by more than one case.

    python scripts/tiktok_a_lines.py --old-run wild_out/<tag> --old-conf eval/confidence_<tag>.json \\
        --new-run wild_out/<tag>_w80 --new-conf eval/confidence_<tag>_w80.json --lines 0.75 --out lines.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from window_threshold_report import wild_block  # noqa: E402


def block(run, conf_path, line):
    """wild_block of one saved run at `line` (the run's own line gives the saved status, another line is decided again)."""
    c = json.loads(Path(conf_path).read_text())
    m1, bias = c["m1"], float(c.get("offset_bias_s", 0.0))
    run_line = float(m1["theta"])
    w = wild_block(run, bias, run_line, line, float(m1.get("theta_match", 0.0)))
    return w, w["A"] if abs(line - run_line) < 1e-9 else w["B"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-run", required=True, help="wild_out/<tag> of the final model with its old file")
    ap.add_argument("--old-conf", required=True)
    ap.add_argument("--new-run", required=True, help="wild_out/<tag>_w80: the same test made with the new file")
    ap.add_argument("--new-conf", required=True)
    ap.add_argument("--lines", type=float, nargs="*", default=[0.75], help="more lines to decide again (the new file's own line is always shown)")
    ap.add_argument("--out")
    a = ap.parse_args()

    old_line = float(json.loads(Path(a.old_conf).read_text())["m1"]["theta"])
    new_line = float(json.loads(Path(a.new_conf).read_text())["m1"]["theta"])
    rows = []
    w, x = block(a.old_run, a.old_conf, old_line)
    rows.append(("old file, line %.3f (40 ms)" % old_line, w, x))
    for ln in [new_line] + [l for l in a.lines if abs(l - new_line) > 1e-9]:
        w, x = block(a.new_run, a.new_conf, ln)
        rows.append(("new file, line %.3f (80 ms)" % ln, w, x))

    f = lambda v: "  -  " if v is None else f"{v:5.3f}"
    n = rows[0][1]["shifted"]
    print(f"TikTok A: {rows[0][1]['clips']} clips, {n} shifted cases, {rows[0][1]['mismatch']} wrong-sound cases\n")
    print(f"  {'':30s} {'in 40 ms':>8s} {'in 80 ms':>8s} {'auto':>6s} {'n auto':>6s} {'auto in 80 ms':>13s} {'wrong sound synced':>19s}")
    for lab, w, x in rows:
        print(f"  {lab:30s} {f(w['within40_vs truth']):>8s} {f(w['within80_vs truth']):>8s} {f(x['auto_share']):>6s} {x['n_auto']:6d} "
              f"{f(x['right80']):>13s} {x['wrong_sound_auto']:>13d} of {w['mismatch']}")
    base80 = rows[0][1]["within80_vs truth"]
    verdicts = {}
    print("\nRule written before the result: freeze a line only if (a) no wrong sound is synced by itself, and (b) 'in 80 ms' is not lower than the old run's "
          f"({f(base80)}) by more than one case ({1 / n:.3f}).")
    for lab, w, x in rows[1:]:
        ok_a = x["wrong_sound_auto"] == 0
        ok_b = w["within80_vs truth"] is not None and base80 is not None and w["within80_vs truth"] >= base80 - 1 / n - 1e-9
        verdicts[lab] = bool(ok_a and ok_b)
        print(f"  {lab:30s} (a) {'yes' if ok_a else 'NO '}  (b) {'yes' if ok_b else 'NO '}  ==> {'PASSES' if ok_a and ok_b else 'DOES NOT PASS'}")
    if a.out:
        Path(a.out).write_text(json.dumps({"rows": [{"label": lab, "all": w, "at_line": x} for lab, w, x in rows], "verdicts": verdicts},
                                          indent=2, default=float))
        print("\nwrote", a.out)


if __name__ == "__main__":
    main()
