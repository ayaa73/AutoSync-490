"""Window voting on long tracks (25 Nov, step 21v): does repeating the search on 10 s pieces fix the wrong-place answers?

The Val clips are only 3-5 s long, so a vote over pieces cannot be judged on them. This script rebuilds LONG
tracks from the real-life Val clips: the Shofo videos were cut into 5 s pieces of one face track (prepare_wild.py:
speaker = video:track, session = first frame); consecutive pieces of the same track are joined again (10-30 s).
Each track gets synthetic recorder files exactly like evaluate.py (levels C0/C1/C2, modes VID/CAM, a known signed
offset), and the SAME embeddings are scored twice:
  base  the normal full-track search (the final tool's M1, fused rule)
  vote  10 s pieces, step 5 s (inference/vote.py); the output is the normal answer if it agrees with the vote,
        else the vote's answer and a forced review
Paired cases, so every difference is a fixed or a broken case. The rule below was written BEFORE any result.

KEEP (all three):  Acc@1f of the output >= base + 1.0 point (all cases);  fixed >= 2 x broken;  >= 100 paired cases.
Secondary, reported only: 15 s pieces.  --summary-only re-prints the table from the CSV (CPU).

  python scripts/vote_eval.py --pre /content/data/wild_proc/preprocessed.csv --exclude .../ava_exclude_clean.txt \
      --ckpt .../m1_mixclean_seed0/best.pt --syncnet third_party/syncnet_python \
      --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs --out .../eval/vote_val.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from autosync import constants as C  # noqa: E402
from autosync.inference import vote as V  # noqa: E402

FIELDS = ["run", "track", "n_pieces", "video_s", "level", "mode", "tau_s", "base_tau_s", "base_err_s", "base_match_p",
          "vote_tau_s", "vote_support", "vote_n", "vote_share", "out_tau_s", "out_err_s", "force_review",
          "v15_tau_s", "o15_tau_s", "o15_err_s", "o15_force_review"]
ONE_FRAME = C.FRAME_S + 1e-6
MIN_CASES, MIN_GAIN_PTS, MIN_RATIO = 100, 1.0, 2.0       # the rule, fixed before any result


def join_runs(rows, min_frames, max_frames):
    """Rejoin the consecutive pieces of each face track. rows: preprocessed.csv rows (speaker = video:track,
    session = first frame, n_frames). Returns [(run_id, track, [rows in order])] with min_frames <= length <= max_frames
    (a run is cut after max_frames; a gap between two pieces starts a new run)."""
    by_track = {}
    for r in rows:
        by_track.setdefault(r["speaker"], []).append(r)
    runs = []
    for track in sorted(by_track):
        pieces = sorted(by_track[track], key=lambda r: int(r["session"]))
        cur = []
        for r in pieces:
            if cur and int(r["session"]) != int(cur[-1]["session"]) + int(cur[-1]["n_frames"]):
                runs.append((track, cur))
                cur = []
            cur.append(r)
        if cur:
            runs.append((track, cur))
    out = []
    for track, pcs in runs:
        keep, n = [], 0
        for r in pcs:
            if n + int(r["n_frames"]) > max_frames:
                break
            keep.append(r)
            n += int(r["n_frames"])
        if n >= min_frames:
            out.append((f"{keep[0]['source_id']}+{len(keep)}", track, keep))
    return out


def summarize(rows, label="vote", err_col="out_err_s"):
    """Paired summary of base vs output for a list of CSV rows (dicts with strings or numbers)."""
    ok_b = np.array([abs(float(r["base_err_s"])) <= ONE_FRAME for r in rows])
    ok_o = np.array([abs(float(r[err_col])) <= ONE_FRAME for r in rows])
    far_b = int(sum(abs(float(r["base_err_s"])) > 1.0 for r in rows))
    far_o = int(sum(abs(float(r[err_col])) > 1.0 for r in rows))
    n = len(rows)
    fixed, broken = int((~ok_b & ok_o).sum()), int((ok_b & ~ok_o).sum())
    gain = 100.0 * (ok_o.mean() - ok_b.mean()) if n else 0.0
    return {"label": label, "n": n, "base_acc": float(ok_b.mean()) if n else 0.0, "out_acc": float(ok_o.mean()) if n else 0.0,
            "gain_pts": gain, "fixed": fixed, "broken": broken, "far_base": far_b, "far_out": far_o,
            "keep": bool(n >= MIN_CASES and gain >= MIN_GAIN_PTS - 1e-9 and fixed >= MIN_RATIO * broken and fixed > 0)}


def print_summary(rows):
    cells = sorted({(r["mode"], r["level"]) for r in rows})
    print(f"\n{'cell':10s}{'cases':>7s}{'base':>8s}{'output':>8s}{'fixed':>7s}{'broken':>7s}{'>1 s base':>10s}{'>1 s out':>9s}")
    for m, l in cells + [(None, None)]:
        sub = rows if m is None else [r for r in rows if (r["mode"], r["level"]) == (m, l)]
        s = summarize(sub)
        print(f"{'ALL' if m is None else m + '_' + l:10s}{s['n']:7d}{s['base_acc']:8.3f}{s['out_acc']:8.3f}{s['fixed']:7d}"
              f"{s['broken']:7d}{s['far_base']:10d}{s['far_out']:9d}")
    s = summarize(rows)
    s15 = summarize(rows, "15 s pieces (secondary)", "o15_err_s")
    forced = sum(int(r["force_review"]) for r in rows)
    print(f"\n{len(rows)} paired cases from {len({r['run'] for r in rows})} tracks; the vote forced a review in {forced} cases")
    print(f"secondary, 15 s pieces: base {s15['base_acc']:.3f} -> {s15['out_acc']:.3f} ({s15['gain_pts']:+.1f} pts, "
          f"fixed {s15['fixed']}, broken {s15['broken']})  [reported only]")
    print(f"\nWINDOW VOTE KEPT: {'YES' if s['keep'] else 'NO'}  (rule: Acc@1f {s['gain_pts']:+.1f} pts, needs +{MIN_GAIN_PTS:g}; "
          f"fixed {s['fixed']} vs broken {s['broken']}, needs fixed >= {MIN_RATIO:g} x broken; {s['n']} cases, needs >= {MIN_CASES})")
    if s["n"] < MIN_CASES:
        print("TOO FEW CASES: inconclusive, not adopted.")


def read_rows(path):
    return list(csv.DictReader(open(path))) if Path(path).exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", nargs="+", required=True, help="wild_proc/preprocessed.csv")
    ap.add_argument("--ckpt")
    ap.add_argument("--syncnet")
    ap.add_argument("--musan")
    ap.add_argument("--rirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude")
    ap.add_argument("--split", default="val", choices=["val", "calib"], help="val = the rule's test set")
    ap.add_argument("--min-s", type=float, default=V.MIN_TRACK_S, help="shortest track that is voted")
    ap.add_argument("--max-s", type=float, default=30.0)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N tracks")
    ap.add_argument("--levels", default="C0,C1,C2")
    ap.add_argument("--modes", default="VID,CAM")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fuse-w", type=float, default=C.FUSE_W)
    ap.add_argument("--n-candidates", type=int, default=C.N_CANDIDATES)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--no-ffmpeg", action="store_true", help="skip H.264/MP3 round trips (tests only)")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if a.summary_only:
        rows = read_rows(a.out)
        if not rows:
            sys.exit(f"no rows in {a.out}")
        print_summary(rows)
        return
    for need in ("ckpt", "syncnet"):
        if not getattr(a, need):
            sys.exit(f"--{need} is required")

    import torch
    if not torch.cuda.is_available() and not a.allow_cpu:
        sys.exit("NO GPU (device cpu): Runtime -> Change runtime type -> L4 -> Save, then START HERE and this cell again.")
    from autosync.augment.audio import NoiseBank
    from autosync.data import conditions as CO
    from autosync.data.cache import vad_per_window
    from autosync.data.rows import read_pre
    from autosync.data.shifts import make_recorder, sample_tau
    from autosync.inference.predict import m1_variants
    from autosync.models.head import load_head
    from autosync.models.syncnet import FrozenSyncNet
    from evaluate import load_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [r for r in read_pre(a.pre, a.exclude) if r.get("status") == "ok" and r.get("dataset") == "wild" and r["split"] == a.split]
    runs = join_runs(rows, int(a.min_s * C.FPS), int(a.max_s * C.FPS))
    runs.sort(key=lambda x: x[0])
    if a.limit:
        runs = runs[:a.limit]
    lens = [sum(int(r["n_frames"]) for r in pcs) / C.FPS for _, _, pcs in runs]
    print(f"{len(rows)} real-life {a.split} clips -> {len(runs)} tracks of {a.min_s:g}-{a.max_s:g} s "
          f"(mean {np.mean(lens) if lens else 0:.1f} s) from {len({t.split(':')[0] for _, t, _ in runs})} videos")
    if not runs:
        sys.exit("no long tracks: check that wild_proc/preprocessed.csv is loaded (START HERE)")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["run"] for r in read_rows(out)}
    if done:
        print(f"resuming: {len(done)} tracks already in {out}")
    rng0 = np.random.default_rng([a.seed, 21])
    pick = rng0.choice(len(rows), size=min(60, len(rows)), replace=False)
    fillers = [(rows[i]["group"], load_clip(rows[i])[1]) for i in pick]     # (video id, speech) of Val clips
    bank = NoiseBank.from_dirs(a.musan, a.rirs, seed=a.seed)
    bank.speech = [x for _, x in fillers]
    net = FrozenSyncNet(a.syncnet, None, device=device)
    model = load_head(a.ckpt, device)
    model.eval()
    levels, modes = a.levels.split(","), a.modes.split(",")

    new = not out.exists()
    with open(out, "a", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for ri, (run_id, track, pcs) in enumerate(runs):
            if run_id in done:
                continue
            rng = np.random.default_rng([a.seed, 22, ri])
            clips = [load_clip(p) for p in pcs]
            frames = np.concatenate([c[0] for c in clips])
            clean = np.concatenate([c[1] for c in clips])
            n = min(len(frames), len(clean) // C.SAMPLES_PER_FRAME)
            frames, clean = frames[:n], clean[:n * C.SAMPLES_PER_FRAME]
            out_rows = []
            for lvl in levels:
                f, _, _ = CO.build_video_condition(frames, lvl, rng, not a.no_ffmpeg)
                v = net.embed_video(f)
                for mode in modes:
                    tau = sample_tau(rng, len(clean) / C.SR)
                    own = [x for vid, x in fillers if vid != track.split(":")[0]]     # never the track's own video
                    rf = make_recorder([clean], [tau], rng, own, clip_ids=[run_id])
                    rec, _ = CO.recorder_base(rf.audio, rng, bank)
                    if mode == "VID":
                        rec, _ = CO.degrade_audio(rec, lvl, rng, bank, not a.no_ffmpeg)
                    e = net.embed_audio(rec)
                    vad = vad_per_window(rec, len(e))
                    truth = rf.placements[0].tau_s

                    def predict(vp, aa):
                        return m1_variants(model, vp, aa, None, vad, n_candidates=a.n_candidates, device=device,
                                           w=a.fuse_w)["fused"]

                    base = predict(v, e)
                    vt = V.vote_offset(predict, v, e, V.WIN_S, V.STEP_S, a.min_s)
                    out_tau, force = V.combine(base["tau_s"], vt)
                    v15 = V.vote_offset(predict, v, e, 15.0, V.STEP_S, a.min_s)
                    o15, f15 = V.combine(base["tau_s"], v15)
                    out_rows.append({
                        "run": run_id, "track": track, "n_pieces": len(pcs), "video_s": round(len(clean) / C.SR, 2),
                        "level": lvl, "mode": mode, "tau_s": round(truth, 4), "base_tau_s": round(base["tau_s"], 4),
                        "base_err_s": round(base["tau_s"] - truth, 4), "base_match_p": round(base["match_p"], 4),
                        "vote_tau_s": "" if vt is None else round(vt["tau_s"], 4),
                        "vote_support": "" if vt is None else vt["support"], "vote_n": "" if vt is None else vt["n_pieces"],
                        "vote_share": "" if vt is None else round(vt["share"], 3), "out_tau_s": round(out_tau, 4),
                        "out_err_s": round(out_tau - truth, 4), "force_review": int(force),
                        "v15_tau_s": "" if v15 is None else round(v15["tau_s"], 4), "o15_tau_s": round(o15, 4),
                        "o15_err_s": round(o15 - truth, 4), "o15_force_review": int(f15)})
            w.writerows(out_rows)
            fo.flush()
            ok_b = np.mean([abs(float(r["base_err_s"])) <= ONE_FRAME for r in out_rows])
            ok_o = np.mean([abs(float(r["out_err_s"])) <= ONE_FRAME for r in out_rows])
            print(f"track {ri + 1}/{len(runs)} ({len(clean) / C.SR:.0f} s)  Acc@1f base {ok_b:.2f}  with vote {ok_o:.2f}", flush=True)
    print("wrote", out)
    print_summary(read_rows(out))


if __name__ == "__main__":
    main()
