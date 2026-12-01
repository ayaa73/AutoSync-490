"""Apply ONE offset-bias correction to every row of finished TikTok tests (24 Nov, for 20e-C).

Some 20e-C cases ran before offset_bias_s was written into the _enh-dfn confidence file and some after. The bias is a
constant added to the tool's output offset AFTER the decision (status and confidence do not depend on it), so every
row can be put on the same footing: found_tau += (bias of the confidence file) - (bias the run applied, read from the
case's report.json). Then err and err_rel are recomputed and the runs are summarised side by side.

  python scripts/rebias_wild.py --run no_cleaner=wild_out/m1_mixclean_seed0=eval/confidence_m1_mixclean_seed0.json \
      cleaner=wild_out/m1_mixclean_seed0_enh-dfn=eval/confidence_m1_mixclean_seed0_enh-dfn.json
"""
import argparse
import csv
import json
from pathlib import Path

FRAME_S = 0.04


def summarize(rows):
    sh = [r for r in rows if r["case"] != "mismatch" and r["found_tau"] != ""]
    mm = [r for r in rows if r["case"] == "mismatch"]
    within = lambda key, tol=1: sum(abs(float(r[key])) <= tol for r in sh if r[key] != "")
    n_rel = sum(r["err_rel"] != "" for r in sh)
    return {"clips": len({r["video"] for r in rows}), "shifted_cases": len(sh),
            "within_1f": within("err") / len(sh) if sh else None,
            "within_1f_rel": within("err_rel") / n_rel if n_rel else None,
            "within_2f": within("err", 2) / len(sh) if sh else None,                  # (28 Nov) the 80 ms window
            "within_2f_rel": within("err_rel", 2) / n_rel if n_rel else None,
            "auto": sum(r["status"] == "auto" for r in sh) / len(sh) if sh else None,
            "mismatch_cases": len(mm),
            "mismatch_not_auto": sum(r["status"] != "auto" for r in mm) / len(mm) if mm else None}


def rebias(folder: Path, bias_s: float):
    rows = list(csv.DictReader(open(folder / "wild_results.csv")))
    n_fixed = 0
    for r in rows:
        if r["found_tau"] == "":
            continue
        rep = folder / r["video"] / r["case"] / "report.json"
        applied = float(json.loads(rep.read_text()).get("offset_bias_s", 0.0)) if rep.exists() else 0.0
        if abs(applied - bias_s) > 1e-9:
            r["found_tau"] = round(float(r["found_tau"]) + bias_s - applied, 4)
            n_fixed += 1
        if r["case"] != "mismatch":
            r["err"] = round((float(r["found_tau"]) - float(r["expected_tau"])) / FRAME_S, 2)
    for v in {r["video"] for r in rows}:
        zero = next((r for r in rows if r["video"] == v and r["case"] == "shift+0.0" and r["found_tau"] != ""), None)
        for r in rows:
            if r["video"] == v and r["case"] != "mismatch":
                r["err_rel"] = "" if (zero is None or r["found_tau"] == "") else round(
                    (float(r["found_tau"]) - float(zero["found_tau"]) - float(r["expected_tau"])) / FRAME_S, 2)
    return rows, n_fixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True, help="name=wild_out_folder=confidence.json")
    ap.add_argument("--only-common", action="store_true", default=True,
                    help="compare only the clips present in every run (default)")
    a = ap.parse_args()
    runs = {}
    for item in a.run:
        name, folder, conf = item.split("=", 2)
        bias = float(json.loads(Path(conf).read_text()).get("offset_bias_s", 0.0))
        rows, n = rebias(Path(folder), bias)
        runs[name] = (rows, bias, n)
        print(f"{name}: bias {bias * 1000:+.1f} ms, {n} rows corrected to it")
    common = set.intersection(*({r["video"] for r in rows} for rows, _, _ in runs.values()))
    print(f"\nclips in every run: {len(common)}")
    print(f"{'run':14s} {'clips':>5s} {'within 1f':>10s} {'relative':>9s} {'within 2f':>10s} {'relative':>9s} {'auto':>6s} {'wrong sound not auto':>21s}")
    for name, (rows, _, _) in runs.items():
        s = summarize([r for r in rows if r["video"] in common])
        f = lambda x: f"{x:.3f}" if x is not None else "  -"
        print(f"{name:14s} {s['clips']:5d} {f(s['within_1f']):>10s} {f(s['within_1f_rel']):>9s} {f(s['within_2f']):>10s} {f(s['within_2f_rel']):>9s} {f(s['auto']):>6s} "
              f"{f(s['mismatch_not_auto']):>21s}")


if __name__ == "__main__":
    main()
