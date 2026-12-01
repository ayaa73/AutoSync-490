"""(28 Nov) Why is the confidence lower on TikTok videos? The professor's guess: the network pads the vertical video, so
the face model sees grey bars. This script measures that guess (and the other usual suspects) instead of arguing about it.

What the network really sees: not the whole video. SyncNet's face pipeline cuts a SQUARE crop around the detected face and
resizes it to 224 x 224 (src/autosync/data/crops.py, a port of run_pipeline.crop_video). A vertical frame is never squeezed
or letterboxed. The only padding is the grey fill (110) used when that square crop reaches past the border of the frame,
which happens when a face is large or close to an edge. That is what the "padding" factor measures, per clip.

For every set (GRID Val, real-life Val = TikTok clips, movies Val) it reads the final model's Val CSV (evaluate.py), takes the
clean level only (C0: no damage added, so the clip is as it came), computes each clip's calibrated confidence and the clip's
automatic factors (brightness, sharpness, loudness, noise floor, length, padding) from its crops, and prints
  1. one line per set: mean confidence, share answered automatically, Acc@80 ms, mean of each factor (what differs on TikTok);
  2. on the focus set (real-life): the rank correlation of every factor with the clip's confidence, and the confidence by
     amount of padding.
Rule for "do we need the partition step" (several crops of the frame, averaged), written BEFORE the numbers (28 Nov): yes only
if ALL hold on the real-life Val clips: (a) at least 15 % of the clips have bars >= 5 % of the crop, (b) those clips have a
mean confidence at least 0.10 lower than clips with no bars (< 1 %), (c) Spearman(bars, confidence) <= -0.25.
"Bars" are measured two ways (the same rule for both; the step is needed if either one passes): GREY PADDING (the tool's own
fill, used when the square crop reaches past the frame border) and BLACK BARS (black boxes that are part of the video itself, as on
the sides of a vertical video shown in a wide frame, when the face crop reaches into them). The black-bars part was added after
the professor's remark (28 Nov); the grey-padding result of the first run (2 % of clips, no link) was seen before it was written.

    python scripts/why_low_confidence.py --conf eval/confidence_<tag>.json \\
        --set grid=PRE1,PRE2=eval/val_grid_<tag>.csv --set wildval=PRE_WILD=eval/val_wildval_<tag>.csv --out why.json
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from autosync import constants as C  # noqa: E402
from autosync.eval.confidence import Calibrator  # noqa: E402
from clip_factors import FACTORS, clip_factors  # noqa: E402

T80 = 2 * C.FRAME_S + 1e-6
RULE = {"min_share_padded": 0.15, "padded_at": 0.05, "none_below": 0.01, "min_conf_gap": 0.10, "max_rho": -0.25}


def spearman(x, y):
    """Rank correlation (ties get their average rank)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for u in np.unique(v):
            m = v == u
            if m.sum() > 1:
                r[m] = r[m].mean()
        return r
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def per_clip(val_rows, cal: Calibrator, bias_s: float, levels):
    """{clip: {confidence, match_p, auto, right80}}: means over the clip's right-file rows at the given levels."""
    rows = [r for r in val_rows if int(r["is_match"]) == 1 and r["level"] in levels and not r.get("control")
            and r.get("m1_err_s") not in (None, "")]
    if not rows:
        return {}
    conf, mp = cal.confidence(rows), cal.match_probability(rows)
    by = defaultdict(list)
    for r, c, m in zip(rows, conf, mp):
        by[r["clip"]].append((c, m, abs(float(r["m1_err_s"]) + bias_s) <= T80))
    return {k: {"confidence": float(np.mean([x[0] for x in v])), "match_p": float(np.mean([x[1] for x in v])),
                "auto": float(np.mean([(x[0] >= cal.theta) and (x[1] >= cal.theta_match) for x in v])),
                "right80": float(np.mean([x[2] for x in v]))} for k, v in by.items()}


def verdict(padding, confidence):
    """The pre-set rule for the partition step. padding in [0, 1], confidence in [0, 1], one value per clip."""
    p, c = np.asarray(padding, float), np.asarray(confidence, float)
    padded, none = p >= RULE["padded_at"], p < RULE["none_below"]
    share = float(padded.mean()) if len(p) else float("nan")
    gap = float(c[none].mean() - c[padded].mean()) if padded.any() and none.any() else float("nan")
    rho = spearman(p, c)
    a, b, d = share >= RULE["min_share_padded"], gap >= RULE["min_conf_gap"], rho <= RULE["max_rho"]
    return {"share_padded": share, "conf_gap_none_minus_padded": gap, "spearman": rho, "a_enough_clips": bool(a),
            "b_big_gap": bool(b), "c_correlated": bool(d), "partition_step_needed": bool(a and b and d)}


def factor_values(pre_paths, clips):
    rows = {}
    for p in pre_paths:
        for r in csv.DictReader(open(p)):
            if r.get("source_id") in clips and r.get("crop_path"):
                rows.setdefault(r["source_id"], r)
    out = {}
    for i, (sid, r) in enumerate(sorted(rows.items())):
        try:
            out[sid] = clip_factors(r)
        except Exception as e:                      # one unreadable clip must not stop the table
            print(f"skipped {sid}: {e}", flush=True)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(rows)} clips", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", required=True, help="the final model's confidence json")
    ap.add_argument("--set", action="append", required=True, metavar="NAME=PRE[,PRE]=VAL.csv",
                    help="a Val set: its preprocessed.csv file(s) (crops) and the final model's Val CSV")
    ap.add_argument("--focus", default="wildval", help="the set the questions are asked about (the TikTok clips)")
    ap.add_argument("--levels", nargs="+", default=["C0"], help="damage levels used (C0 = the clips as they are)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    conf_json = json.loads(Path(a.conf).read_text())
    cal, bias = Calibrator(**conf_json["m1"]), float(conf_json.get("offset_bias_s", 0.0))
    print(f"confidence file {Path(a.conf).name}: theta {cal.theta:.3f} (right = within {cal.tol_frames * C.FRAME_MS} ms), "
          f"levels {a.levels}\n")
    res = {"rule": RULE, "sets": {}}
    per = {}
    for item in a.set:
        name, pre, val = item.split("=", 2)
        val_rows = [r for r in csv.DictReader(open(val))]
        pc = per_clip(val_rows, cal, bias, a.levels)
        fx = factor_values(pre.split(","), set(pc))
        per[name] = {k: {**pc[k], **fx[k]} for k in pc if k in fx}
        print(f"{name}: {len(per[name])} clips with confidence and crops (of {len(pc)} in the Val CSV)")

    print(f"\n== 1. The sets side by side (clean level; mean per clip) ==")
    print(f"  {'set':10s} {'clips':>5s} {'conf':>6s} {'match_p':>7s} {'auto':>6s} {'Acc@80':>7s}  " +
          " ".join(f"{f[:9]:>9s}" for f in FACTORS))
    for name, d in per.items():
        if not d:
            continue
        m = lambda k: float(np.nanmean([v.get(k, np.nan) for v in d.values()]))
        res["sets"][name] = {"clips": len(d), **{k: m(k) for k in ("confidence", "match_p", "auto", "right80", *FACTORS)}}
        print(f"  {name:10s} {len(d):5d} {m('confidence'):6.3f} {m('match_p'):7.3f} {m('auto'):6.3f} {m('right80'):7.3f}  " +
              " ".join(f"{m(f):9.3f}" for f in FACTORS))

    d = per.get(a.focus, {})
    if len(d) >= 10:
        print(f"\n== 2. On '{a.focus}': which factor goes with a low confidence? (Spearman rank correlation with the clip's confidence) ==")
        conf = np.array([v["confidence"] for v in d.values()])
        rho = {}
        for f in FACTORS:
            x = np.array([v.get(f, np.nan) for v in d.values()], float)
            ok = np.isfinite(x)
            rho[f] = spearman(x[ok], conf[ok]) if ok.sum() >= 10 else float("nan")
            print(f"  {f:12s} rho {rho[f]:+.2f}   (mean {np.nanmean(x):.3f}, range {np.nanmin(x):.3f} to {np.nanmax(x):.3f})")
        res["spearman"] = rho
        res["by_padding"], res["by_blackbars"] = {}, {}
        verdicts = {}
        for fac, key, title in (("padding", "by_padding", "grey padding (the tool's own fill past the frame border)"),
                                ("blackbars", "by_blackbars", "black bars (black boxes that are part of the video, e.g. on the sides of a vertical video)")):
            pad = np.array([v.get(fac, np.nan) for v in d.values()], float)
            print(f"\n  confidence by amount of {title} in the face crop:")
            print(f"  {'amount':14s} {'clips':>5s} {'conf':>6s} {'match_p':>7s} {'auto':>6s} {'Acc@80':>7s}")
            bins = [("< 1 %", pad < 0.01), ("1 % to 5 %", (pad >= 0.01) & (pad < 0.05)), (">= 5 %", pad >= 0.05)]
            for lab, m in bins:
                ks = [k for k, ok in zip(d, m) if ok]
                if not ks:
                    print(f"  {lab:14s} {0:5d}")
                    continue
                g = lambda kk: float(np.mean([d[k][kk] for k in ks]))
                res[key][lab] = {"clips": len(ks), **{k: g(k) for k in ("confidence", "match_p", "auto", "right80")}}
                print(f"  {lab:14s} {len(ks):5d} {g('confidence'):6.3f} {g('match_p'):7.3f} {g('auto'):6.3f} {g('right80'):7.3f}")
            ok = np.isfinite(pad)
            verdicts[fac] = verdict(pad[ok], conf[ok])
        res["verdict"], res["verdict_blackbars"] = verdicts["padding"], verdicts["blackbars"]
        needed = bool(verdicts["padding"]["partition_step_needed"] or verdicts["blackbars"]["partition_step_needed"])
        res["partition_step_needed"] = needed
        print(f"\n== 3. Do we need the partition step (several crops, averaged)? Rule fixed before the numbers (the same for both kinds of bars) ==")
        for fac, lab in (("padding", "grey padding"), ("blackbars", "black bars")):
            v = verdicts[fac]
            print(f"  {lab}:")
            print(f"    (a) at least {RULE['min_share_padded']:.0%} of clips with bars >= {RULE['padded_at']:.0%}: "
                  f"{v['share_padded']:.0%} -> {'yes' if v['a_enough_clips'] else 'no'}")
            print(f"    (b) those clips' confidence at least {RULE['min_conf_gap']:.2f} lower than clips with none: "
                  f"gap {v['conf_gap_none_minus_padded']:+.3f} -> {'yes' if v['b_big_gap'] else 'no'}")
            print(f"    (c) Spearman(bars, confidence) <= {RULE['max_rho']}: {v['spearman']:+.2f} -> {'yes' if v['c_correlated'] else 'no'}")
        print(f"  ==> PARTITION STEP NEEDED: {'YES' if needed else 'NO'}"
              f"{'' if needed else ' (neither grey padding nor black bars is the main reason; see the factor table above for what is)'}")
    else:
        print(f"\nfocus set '{a.focus}' has too few clips ({len(d)}) for the factor table")
    Path(a.out).write_text(json.dumps(res, indent=2, default=float))
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
