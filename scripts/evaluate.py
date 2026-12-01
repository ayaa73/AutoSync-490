"""Full-file evaluation of every method on one split (plan v6, section 06).

For each clip, at each level (C0, C1, C2) and mode (VID, CAM), a recorder file is built the
way a real one looks: the clip's clean audio placed at a random signed offset tau ~ U(-10, 20) s
(at least 2 s of overlap) among other same-split speech, then the recorder chain of the level.
Clips are evaluated in groups of --group clips: every video in a group is scored against every
recorder file in the group, so the same run gives
  - offset accuracy on the right file (the diagonal),
  - "no match" examples (a different clip's recorder; same speaker or another speaker),
  - top-1 / MRR with M = --group files.
Methods: M1 (ours), SyncNet (b) on the same embeddings, GCC-PHAT (CAM only), B0 chance.
Output: one CSV row per (video, recorder file, level, mode). Rows are appended group by group,
so a Colab disconnect resumes where it stopped.

The test split is refused unless --frozen is given: the plan opens test sets once, after the freeze.

  python scripts/evaluate.py --pre /content/data/grid_proc/preprocessed.csv --split val \
      --ckpt .../m1_grid_seed0/best.pt --syncnet third_party/syncnet_python \
      --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
      --out .../eval/val_m1_grid_seed0.csv --per-speaker 150
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402
from autosync.augment.audio import NoiseBank  # noqa: E402
from autosync.baselines.gcc_phat import gcc_phat_tau  # noqa: E402
from autosync.data import conditions as CO  # noqa: E402
from autosync.data.cache import vad_per_window  # noqa: E402
from autosync.data.shifts import make_recorder, sample_tau  # noqa: E402
from autosync.inference.predict import chance_predict, m1_variants, parabolic, syncnet_b_predict  # noqa: E402
from autosync.inference.search import score_curve, top_candidates  # noqa: E402
from autosync.augment.enhance import METHODS, wrap as enhance_wrap  # noqa: E402
from autosync.models.head import MatchOffsetHead, head_from_checkpoint, load_head  # noqa: E402

FIELDS = ["split", "group", "level", "mode", "clip", "audio_clip", "speaker", "audio_speaker", "same_speaker",
          "is_match", "tau_s", "video_s", "face_cov", "m1_tau_s", "m1_err_s", "m1_match_p", "m1_offset_p",
          "m1_margin", "m1_coarse_err_s", "b_tau_s", "b_err_s", "b_conf", "g_tau_s", "g_err_s", "g_psr",
          "b0_err_s", "control",
          # diagnostic candidate rules (see inference.predict.m1_variants) and coarse-search recall
          "m1t1_tau_s", "m1t1_err_s", "m1t1_match_p", "m1eu_tau_s", "m1eu_err_s", "m1eu_match_p",
          "hyb_tau_s", "hyb_err_s", "hyb_match_p", "cos_recall", "eu_recall", "cands",
          "m1h_tau_s", "m1h_err_s", "m1h_match_p", "rule",
          # (16 Nov) second pretrained expert, Wav2Lip's lip-sync expert (--w2l): alone, and every candidate with its vote
          "w2_tau_s", "w2_err_s", "w2_conf", "w2_recall", "cands2"]
# m1_* columns hold the --rule (default: fused, AutoSync M1 from 30 Oct); the others are kept for comparison.
# m1h = the first rule (cosine top-5, the head's match probability picks), m1_* before 30 Oct.
VARIANTS = ("m1h", "m1t1", "m1eu", "hyb")
RULE_KEY = {"m1h": "m1"}


def read_crops(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return np.stack(frames)


def load_clip(r):
    import soundfile as sf
    frames = read_crops(r["crop_path"])
    audio, _ = sf.read(r["audio_path"], dtype="float32")
    n = min(len(frames), len(audio) // C.SAMPLES_PER_FRAME)
    return frames[:n], audio[:n * C.SAMPLES_PER_FRAME]


def select_rows(paths, split, per_speaker, exclude=None):
    from autosync.data.rows import read_pre
    rows = [r for r in read_pre(paths, exclude) if r.get("status") == "ok" and r["split"] == split]   # each clip once
    rows.sort(key=lambda r: r["source_id"])
    if per_speaker:
        per, sel = Counter(), []
        for r in rows:
            if per[r["speaker"]] < per_speaker:
                per[r["speaker"]] += 1
                sel.append(r)
        rows = sel
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", required=True, nargs="+")
    ap.add_argument("--split", required=True, choices=["val", "calib", "test"])
    ap.add_argument("--ckpt", required=True, help="best.pt of the head; several separated by commas = an ensemble (20u)")
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--musan")
    ap.add_argument("--rirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-speaker", type=int, default=150)
    ap.add_argument("--group", type=int, default=10, help="files per matching group (M)")
    ap.add_argument("--levels", default="C0,C1,C2")
    ap.add_argument("--modes", default="VID,CAM")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-frames", action="store_true", help="control: shuffle video frame order")
    ap.add_argument("--no-ffmpeg", action="store_true", help="skip H.264/MP3 round trips (debug only)")
    ap.add_argument("--weights", help="fine-tuned SyncNet (M2) best.pt; default: the pretrained syncnet_v2.model")
    ap.add_argument("--exclude", help="file of film ids with a delayed audio track (sync_check.py --exclude-out); their clips are dropped")
    ap.add_argument("--frozen", action="store_true", help="required for --split test (after the freeze)")
    ap.add_argument("--rule", default="fused", choices=["fused", "m1h", "m1t1", "m1eu", "hyb"],
                    help="candidate rule reported as M1 (m1_* columns)")
    ap.add_argument("--fuse-w", type=float, default=C.FUSE_W, help="weight of SyncNet's distance in the fused rule")
    ap.add_argument("--n-candidates", type=int, default=C.N_CANDIDATES,
                    help="coarse candidates per curve that the head scores (more = higher recall at C2, more chances to pick a wrong one)")
    ap.add_argument("--allow-cpu", action="store_true", help="run without a GPU (many times slower)")
    ap.add_argument("--w2l", help="second expert: Wav2Lip lipsync_expert.pth; adds the w2_* and cands2 columns "
                                  "(tune its weight offline with scripts/tune_expert2.py)")
    ap.add_argument("--enhance", default="none", choices=METHODS,
                    help="(21 Nov) clean the audio before SyncNet embeds it (augment/enhance.py); default none = as before")
    a = ap.parse_args()
    if not torch.cuda.is_available() and not a.allow_cpu:
        sys.exit("NO GPU (device cpu): Runtime -> Change runtime type -> T4 GPU (or L4) -> Save, then START HERE and this cell again.")
    if a.split == "test" and not a.frozen:
        sys.exit("Test sets are opened once, after the freeze. Pass --frozen only then.")

    import soundfile as sf  # noqa: F401
    from autosync.models.syncnet import FrozenSyncNet
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = select_rows(a.pre, a.split, a.per_speaker, a.exclude)
    rng0 = np.random.default_rng([a.seed, 7])
    order = rng0.permutation(len(rows))
    groups = [[rows[i] for i in order[g:g + a.group]] for g in range(0, len(order), a.group)]
    groups = [g for g in groups if len(g) >= 2]
    print(f"{len(rows)} clips in split {a.split}, {len(groups)} groups of up to {a.group}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out) as f:
            done = {int(r["group"]) for r in csv.DictReader(f)}
        print(f"resuming: {len(done)} groups already in {out}")

    bank = NoiseBank.from_dirs(a.musan, a.rirs, seed=a.seed)
    # filler speech for the recorder files comes only from this split (leakage rule)
    pool = [rows[i] for i in rng0.choice(len(rows), size=min(60, len(rows)), replace=False)]
    fillers = [(r["source_id"], load_clip(r)[1]) for r in pool]
    bank.speech = [x for _, x in fillers]
    net = FrozenSyncNet(a.syncnet, a.weights, device=device)
    # (21 Nov) optional sound cleaning: only what SyncNet embeds is cleaned (VAD, GCC-PHAT and Wav2Lip keep the
    # original audio); the delay is measured on one clean clip of this split and corrected
    net = enhance_wrap(net, a.enhance, fillers[0][1] if fillers else None, device)
    w2l = None
    if a.w2l:
        from autosync.models.wav2lip_expert import FrozenWav2LipExpert
        w2l = FrozenWav2LipExpert(a.w2l, device=device)
        print("second expert: Wav2Lip lip-sync expert", a.w2l)
    model = load_head(a.ckpt, device)              # (24 Nov) also small heads; (25 Nov) --ckpt a.pt,b.pt = ensemble (20u)
    model.eval()
    levels, modes = a.levels.split(","), a.modes.split(",")
    use_ff = not a.no_ffmpeg

    new = not out.exists()
    with open(out, "a", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for gi, grp in enumerate(groups):
            if gi in done:
                continue
            rng = np.random.default_rng([a.seed, C.SPLITS.index(a.split), gi])
            clips = [load_clip(r) for r in grp]
            # (15 Nov) a few movie clips are just over 2 s: SyncNet's 5-frame window leaves < 2 s of video
            # embeddings, too short for any offset with 2 s overlap -> leave them out of the group
            keep = [k for k, (fr, _) in enumerate(clips) if C.n_video_windows(len(fr)) >= C.MIN_OVERLAP_FRAMES]
            if len(keep) < len(grp):
                print(f"group {gi + 1}: left out {len(grp) - len(keep)} clip(s) too short for a 2 s overlap", flush=True)
                grp, clips = [grp[k] for k in keep], [clips[k] for k in keep]
            if len(grp) < 2:
                continue
            out_rows = []
            for lvl in levels:
                vids, vids2 = [], []
                for frames, _ in clips:
                    f = frames[rng.permutation(len(frames))] if a.shuffle_frames else frames
                    f, _, _ = CO.build_video_condition(f, lvl, rng, use_ff)
                    vids.append(net.embed_video(f))
                    vids2.append(w2l.embed_video(f) if w2l else None)
                for mode in modes:
                    recs, auds, vads, taus, cams, auds2 = [], [], [], [], [], []
                    for r, (frames, clean) in zip(grp, clips):
                        tau = sample_tau(rng, len(clean) / C.SR)
                        own = [x for sid, x in fillers if sid != r["source_id"]]
                        rf = make_recorder([clean], [tau], rng, own, clip_ids=[r["source_id"]])
                        rec, _ = CO.recorder_base(rf.audio, rng, bank)
                        cam = None
                        if mode == "VID":
                            rec, _ = CO.degrade_audio(rec, lvl, rng, bank, use_ff)
                        else:
                            cam, _ = CO.degrade_audio(clean, lvl, rng, bank, use_ff)
                        e = net.embed_audio(rec)
                        recs.append(rec); auds.append(e); vads.append(vad_per_window(rec, len(e)))
                        auds2.append(w2l.embed_audio(rec) if w2l else None)
                        taus.append(rf.placements[0].tau_s); cams.append(cam)
                    for i, (ri, (frames, clean)) in enumerate(zip(grp, clips)):
                        v = vids[i]
                        for j, rj in enumerate(grp):
                            match = i == j
                            c2 = None
                            if w2l:                      # the second expert's own curve: mean cosine similarity per offset
                                d2, s2 = score_curve(vids2[i], auds2[j])
                                c2 = (d2, s2, top_candidates(d2, s2, a.n_candidates))
                            mv = m1_variants(model, v, auds[j], None, vads[j], n_candidates=a.n_candidates, device=device,
                                             w=a.fuse_w, extra=c2[2] if c2 else None)
                            p = {**mv[RULE_KEY.get(a.rule, a.rule)], "coarse_tau_s": mv["coarse_tau_s"]}
                            b = syncnet_b_predict(v, auds[j], mv["b_dist"])
                            row = {"split": a.split, "group": gi, "level": lvl, "mode": mode,
                                   "clip": ri["source_id"], "audio_clip": rj["source_id"],
                                   "speaker": ri["speaker"], "audio_speaker": rj["speaker"],
                                   "same_speaker": int(ri["speaker"] == rj["speaker"]), "is_match": int(match),
                                   "tau_s": taus[j] if match else "", "video_s": len(clean) / C.SR,
                                   "face_cov": ri.get("face_coverage") or 1.0,
                                   "m1_tau_s": p["tau_s"], "m1_match_p": p["match_p"], "m1_offset_p": p["offset_p"],
                                   "m1_margin": p["margin"], "b_tau_s": b["tau_s"], "b_conf": b["conf"],
                                   "control": "shuffled_frames" if a.shuffle_frames else "",
                                   "cands": json.dumps(mv["cands"], separators=(",", ":")),
                                   "rule": a.rule if a.rule != "fused" else f"fused_w{a.fuse_w:g}"}
                            for vn in VARIANTS:
                                x = mv[RULE_KEY.get(vn, vn)]
                                row.update({f"{vn}_tau_s": x["tau_s"], f"{vn}_match_p": x["match_p"]})
                            if c2:
                                d2, s2, top2 = c2
                                k = int(np.argmax(s2))
                                row["w2_tau_s"] = float(np.interp(parabolic(-s2, k), np.arange(len(d2)), d2)) * C.FRAME_S
                                row["w2_conf"] = float(s2[k] - np.median(s2))
                                at2 = dict(zip(d2.tolist(), s2.tolist()))
                                row["cands2"] = json.dumps([cd + [round(at2.get(cd[0], float("nan")), 5),
                                                                  round(at2.get(cd[0] + cd[4] - C.K_MAX, float("nan")), 5)]
                                                            for cd in mv["cands"] + mv["cands_extra"]], separators=(",", ":"))
                            if cams[i] is not None:
                                g_tau, g_psr = gcc_phat_tau(cams[i], recs[j])
                                row.update(g_tau_s=g_tau, g_psr=g_psr)
                            if match:
                                row.update(m1_err_s=p["tau_s"] - taus[j], m1_coarse_err_s=p["coarse_tau_s"] - taus[j],
                                           b_err_s=b["tau_s"] - taus[j],
                                           b0_err_s=chance_predict(rng, len(v), len(auds[j]))["tau_s"] - taus[j])
                                if cams[i] is not None:
                                    row["g_err_s"] = row["g_tau_s"] - taus[j]
                                d_true = taus[j] / C.FRAME_S
                                for vn in VARIANTS:
                                    row[f"{vn}_err_s"] = mv[RULE_KEY.get(vn, vn)]["tau_s"] - taus[j]
                                row["cos_recall"] = int(any(abs(d - d_true) <= C.K_MAX for d in mv["cos_cands"]))
                                row["eu_recall"] = int(any(abs(d - d_true) <= C.K_MAX for d in mv["eu_cands"]))
                                if c2:
                                    row["w2_err_s"] = row["w2_tau_s"] - taus[j]
                                    row["w2_recall"] = int(any(abs(d - d_true) <= C.K_MAX for d in c2[2]))
                            out_rows.append(row)
            w.writerows(out_rows)
            fo.flush()
            pos = [r for r in out_rows if r["is_match"]]
            acc = {k: np.mean([abs(r[f"{k}_err_s"]) <= 0.04 + 1e-6 for r in pos]) for k in ("m1", "m1h", "b")
                   + (("w2",) if w2l else ())}
            print(f"group {gi + 1}/{len(groups)}  Acc@1f in this group: M1 ({a.rule}) {acc['m1']:.2f}  "
                  f"first rule {acc['m1h']:.2f}  SyncNet(b) {acc['b']:.2f}"
                  + (f"  Wav2Lip expert {acc['w2']:.2f}" if w2l else ""), flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
