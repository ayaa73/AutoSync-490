"""Responsible ML: performance per subgroup (24 Nov, after the professor's rubric: "Responsible ML 4/10").

Joins the tool's per-clip results with hand-made labels of each clip and reports, for every label (light, glasses,
people on screen, language, perceived gender, skin tone, ...) and every value of it:
  n clips, the metric with a 95 % bootstrap confidence interval (resampling clips), and the largest gap between
  values that have at least --min-n clips (also with a bootstrap CI). Values with fewer clips are shown but marked
  "too few to judge". Run it on the FROZEN system's test results only (after 21-0).

Two input formats:
  --results wild_results.csv   (wild_test.py: TikTok A/B; the key is the column 'video')
      metrics: within_1f (|err| <= 1 frame on the shifted copies), relative_1f (|err_rel| <= 1), auto (share of
      shifted copies synced automatically), wrong_sound_safe (the other clip's sound is NOT synced automatically)
  --pred predictions.csv       (evaluate.py: GRID / Shofo test; the key is --key, default 'clip')
      metrics: acc1f (right-file rows, |m1_err_s| <= 1 frame)
      Clips cut from one video are not independent: use --key speaker (video:track) so the bootstrap resamples
      whole videos, not clips.

Labels come from two places, and both can be given: --labels (hand-made, CSV) and --factors (automatic, made by
scripts/clip_factors.py from the crops and the audio: brightness, sharpness, loudness, noise floor, clip length, face
coverage, each binned low / mid / high, nobody has to look at a clip).

Labels: a CSV with the key column + one column per label. Make an empty one with
  python scripts/subgroup_report.py --template wild_results.csv --labels labels.csv
Privacy: labels are perceived by two annotators, kept in manifests/ (never in the report per person), and only
group-level numbers are reported.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TOL_S = 0.04 + 1e-6
LABELS = ["light", "face_size", "glasses", "beard", "people_on_screen", "language", "fast_talker",
          "perceived_gender", "skin_tone", "annotator"]
HELP = {"light": "good / dim / backlit", "face_size": "large / small", "glasses": "yes / no", "beard": "yes / no",
        "people_on_screen": "1 / 2+", "language": "en / ar / fr / ...", "fast_talker": "yes / no",
        "perceived_gender": "woman / man / unsure", "skin_tone": "lighter / medium / darker (Monk 1-3 / 4-7 / 8-10)",
        "annotator": "initials"}


def per_clip_wild(rows, tol=1):
    """{clip: {metric: list of 0/1}} from wild_results.csv rows. tol = window of error in frames (28 Nov: 2 = 80 ms);
    the metrics are called within_<tol>f and relative_<tol>f."""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        v = r["video"]
        if r["case"] == "mismatch":
            out[v]["wrong_sound_safe"].append(float(r["status"] != "auto"))
            continue
        out[v]["auto"].append(float(r["status"] == "auto"))
        if r.get("err", "") != "":
            out[v][f"within_{tol}f"].append(float(abs(float(r["err"])) <= tol))
        else:
            out[v][f"within_{tol}f"].append(0.0)
        if r.get("err_rel", "") != "":
            out[v][f"relative_{tol}f"].append(float(abs(float(r["err_rel"])) <= tol))
    return out


def per_clip_pred(rows, key, tol=1):
    """tol = window of error in frames (28 Nov: 2 = 80 ms); the metric is called acc<tol>f."""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("control") or int(r["is_match"]) != 1:
            continue
        out[r[key]][f"acc{tol}f"].append(float(abs(float(r["m1_err_s"])) <= tol * 0.04 + 1e-6))
    return out


def group_mean(clips, per, metric):
    s = [sum(per[c][metric]) for c in clips if per[c][metric]]
    n = [len(per[c][metric]) for c in clips if per[c][metric]]
    return (sum(s) / sum(n)) if n else float("nan"), np.array(s, float), np.array(n, float)


def boot(s, n, rounds, rng):
    if len(n) == 0:
        return np.full(rounds, np.nan)
    pick = rng.integers(0, len(n), size=(rounds, len(n)))
    return s[pick].sum(1) / np.maximum(n[pick].sum(1), 1)


def analyse(per, labels, metrics, min_n=5, rounds=2000, seed=0, key=None):
    rng = np.random.default_rng(seed)
    res = {}
    cols = list(dict.fromkeys(c for lv in labels.values() for c in lv))   # every label column, any clip may lack some
    for lab in [c for c in cols if c not in ("annotator", key) and not c.endswith("_value")]:
        groups = defaultdict(list)
        for clip, lv in labels.items():
            if clip in per and lv.get(lab, "").strip():
                groups[lv[lab].strip().lower()].append(clip)
        if len(groups) < 2:
            continue
        res[lab] = {}
        for m in metrics:
            rows, draws = {}, {}
            for g, clips in sorted(groups.items()):
                mean, s, n = group_mean(clips, per, m)
                d = boot(s, n, rounds, rng)
                draws[g] = d
                rows[g] = {"n_clips": len(clips), "value": mean,
                           "ci95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))] if len(n) else None,
                           "too_few": len(clips) < min_n}
            ok = [g for g in rows if not rows[g]["too_few"] and np.isfinite(rows[g]["value"])]
            gap = None
            if len(ok) >= 2:
                vals = {g: rows[g]["value"] for g in ok}
                hi, lo = max(vals, key=vals.get), min(vals, key=vals.get)
                dg = draws[hi] - draws[lo]
                gap = {"best": hi, "worst": lo, "gap": vals[hi] - vals[lo],
                       "ci95": [float(np.nanpercentile(dg, 2.5)), float(np.nanpercentile(dg, 97.5))]}
                gap["significant"] = bool(gap["ci95"][0] > 0)
            res[lab][m] = {"groups": rows, "gap": gap}
    return res


def to_markdown(res):
    lines = ["| label | metric | group | n clips | value | 95 % CI |", "|---|---|---|---|---|---|"]
    for lab, ms in res.items():
        for m, x in ms.items():
            for g, r in x["groups"].items():
                ci = f"{r['ci95'][0]:.2f}-{r['ci95'][1]:.2f}" if r["ci95"] else "-"
                note = " (too few to judge)" if r["too_few"] else ""
                lines.append(f"| {lab} | {m} | {g}{note} | {r['n_clips']} | {r['value']:.2f} | {ci} |")
            if x["gap"]:
                gp = x["gap"]
                lines.append(f"| {lab} | {m} | **gap {gp['best']} - {gp['worst']}** | | {gp['gap']:+.2f} | "
                             f"{gp['ci95'][0]:+.2f} to {gp['ci95'][1]:+.2f}{' (significant)' if gp['significant'] else ''} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", help="wild_results.csv (wild_test.py)")
    ap.add_argument("--pred", help="predictions.csv (evaluate.py)")
    ap.add_argument("--key", default="clip", help="--pred: column to join labels on")
    ap.add_argument("--labels", help="CSV: key column + one column per label (hand-made)")
    ap.add_argument("--factors", help="CSV from scripts/clip_factors.py (automatic factors), joined on the same key")
    ap.add_argument("--tol-frames", type=int, default=1,
                    help="(28 Nov) the window of error that counts as right, in 40 ms frames: 1 = 40 ms (default), 2 = 80 ms")
    ap.add_argument("--template", help="write an empty labels CSV for the clips in this wild_results.csv, then stop")
    ap.add_argument("--min-n", type=int, default=5)
    ap.add_argument("--out", default="", help="folder for subgroups.json + subgroups.md")
    a = ap.parse_args()
    if a.template and not a.labels:
        sys.exit("--template needs --labels (the file to write)")
    if a.template:
        clips = sorted({r["video"] for r in csv.DictReader(open(a.template))})
        if Path(a.labels).exists():
            sys.exit(f"{a.labels} exists: not overwritten")
        with open(a.labels, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["video"] + LABELS)
            w.writerow(["# allowed values"] + [HELP[l] for l in LABELS])
            for c in clips:
                w.writerow([c] + [""] * len(LABELS))
        print(f"wrote {a.labels} ({len(clips)} clips): fill one row per clip, delete nothing")
        return
    if bool(a.results) == bool(a.pred):
        sys.exit("give exactly one of --results or --pred")
    key = "video" if a.results else a.key
    if not (a.labels or a.factors):
        sys.exit("give --labels and/or --factors")
    labels = {}
    for path in (a.labels, a.factors):
        if not path:
            continue
        rd = csv.DictReader(open(path))
        kc = key if key in (rd.fieldnames or []) else rd.fieldnames[0]     # the key column, whatever its header says
        for r in rd:
            if r[kc].startswith("#"):
                continue
            labels.setdefault(r[kc], {}).update({k: v for k, v in r.items() if k != kc})
    rows = list(csv.DictReader(open(a.results or a.pred)))
    if a.results:
        t = a.tol_frames
        per, metrics = per_clip_wild(rows, t), [f"within_{t}f", f"relative_{t}f", "auto", "wrong_sound_safe"]
    else:
        per, metrics = per_clip_pred(rows, key, a.tol_frames), [f"acc{a.tol_frames}f"]
    missing = sorted(set(per) - set(labels))
    if missing:
        print(f"note: {len(missing)} clips have no labels and are left out: {missing[:5]}...")
    res = analyse(per, labels, metrics, a.min_n, key=key)
    md = to_markdown(res)
    print(md)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "subgroups.json").write_text(json.dumps(res, indent=2))
        (Path(a.out) / "subgroups.md").write_text(md)


if __name__ == "__main__":
    main()
