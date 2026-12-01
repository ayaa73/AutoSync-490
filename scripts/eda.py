"""Exploratory data analysis (EDA) for the report: what the data looks like before any model.

Every part is optional; pass what you have. Writes PNG figures, EDA.md (tables + figure list,
ready to paste into the report) and eda.json into --out.

  --pre       preprocessed.csv files (GRID and/or AVA crops): counts per split, skip reasons,
              clip length, face coverage, speaker/film leakage check, and on a sample of clips
              loudness, speech share, a rough SNR, brightness, sharpness and mouth motion
  --ava-labels / --ava-splits   AVA label folders: label balance, faces per frame, face size,
              speaking run lengths (why we keep runs >= 2 s and faces >= 50 px)
  --eval      an evaluation CSV (Val or Calib): offsets tau, clip lengths, match / no-match balance
              per level and mode, i.e. the design of the test conditions
  --levels-demo   one training clip shown clean and at C0 / C1 / C2 (spectrograms + one frame)

The test split stays closed: test clips and test films are only counted, never opened or
described (no content or label statistics), unless --include-test is given after the freeze.

  python scripts/eda.py --pre /content/data/grid_proc/preprocessed.csv /content/data/ava_proc/preprocessed.csv \
      --ava-labels /content/ava/labels --ava-splits data/manifests/ava_splits.csv \
      --eval {PERSIST}/eval/val_m1_grid_seed0_v3.csv --levels-demo --out {PERSIST}/eda
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402

# reference categorical palette (slots 1-3 validate for all pairs), recessive ink for axes
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
AVA_LABELS = ("SPEAKING_AUDIBLE", "SPEAKING_NOT_AUDIBLE", "NOT_SPEAKING")
ALIASES = {"SPEAKING_AND_AUDIBLE": "SPEAKING_AUDIBLE", "SPEAKING_BUT_NOT_AUDIBLE": "SPEAKING_NOT_AUDIBLE"}


# ---------------------------------------------------------------- plotting helpers
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "legend.frameon": False, "figure.dpi": 150})
    return plt


class Report:
    def __init__(self, out):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.md, self.js, self.figs = [], {}, []

    def h(self, s):
        self.md.append(f"\n## {s}\n")

    def p(self, s):
        self.md.append(s + "\n")

    def table(self, head, rows):
        self.md.append("| " + " | ".join(head) + " |")
        self.md.append("|" + "---|" * len(head))
        for r in rows:
            self.md.append("| " + " | ".join(str(x) for x in r) + " |")
        self.md.append("")

    def fig(self, fig, name, caption):
        path = self.out / f"{name}.png"
        fig.tight_layout()
        fig.savefig(path, facecolor="white")
        _plt().close(fig)
        self.figs.append(name)
        self.md.append(f"![{caption}]({name}.png)\n\n*Figure {len(self.figs)}: {caption}*\n")

    def save(self):
        (self.out / "EDA.md").write_text("# AutoSync: exploratory data analysis\n" + "\n".join(self.md))
        (self.out / "eda.json").write_text(json.dumps(self.js, indent=2, default=float))
        print(f"wrote {self.out}/EDA.md, eda.json and {len(self.figs)} figures")


def hist(ax, groups, bins, xlabel, vline=None, vlabel=None):
    """Overlaid step histograms (share of clips per bin), one per group, legend + optional threshold."""
    for i, (name, x) in enumerate(groups.items()):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        if len(x):
            ax.hist(x, bins=bins, histtype="step", linewidth=2, color=COLORS[i % 3], linestyle="-" if i < 3 else "--",
                    weights=np.full(len(x), 100.0 / len(x)), label=f"{name} (n={len(x)})")
    if vline is not None:
        ax.axvline(vline, color=INK2, linestyle="--", linewidth=1)
        if vlabel:
            ax.text(vline, ax.get_ylim()[1] * 0.5, vlabel + " ", color=INK2, rotation=90, ha="right",
                    va="center", fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("% of clips")
    if len(groups) > 1:
        ax.legend(loc="upper right", fontsize=8)


def q(x, ps=(5, 50, 95)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return " / ".join(f"{v:.2f}" for v in np.percentile(x, ps)) if len(x) else "-"


# ---------------------------------------------------------------- 1. preprocessed crops
def clip_content(row):
    """Per-clip content measures on the crop + its audio (all cheap, no model)."""
    import cv2
    import soundfile as sf
    a, sr = sf.read(row["audio_path"], dtype="float32")
    a = a.mean(1) if a.ndim > 1 else a
    hop = int(0.02 * sr)
    e = np.array([np.mean(a[i:i + hop] ** 2) for i in range(0, len(a) - hop + 1, hop)]) + 1e-12
    edb = 10 * np.log10(e)
    out = {"loudness_dbfs": float(20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-12)),
           # frames within 30 dB of the loudest frame and above -55 dBFS count as speech
           "speech_share": float(np.mean((edb > edb.max() - 30) & (edb > -55))),
           # loud frames vs quiet frames: a rough SNR (GRID has silence at both ends, so it works there)
           "snr_rough_db": float(np.percentile(edb, 95) - np.percentile(edb, 10))}
    cap = cv2.VideoCapture(row["crop_path"])
    grays = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    if grays:
        g = np.stack(grays)
        h = g.shape[1]
        out["brightness"] = float(g.mean())
        out["sharpness"] = float(cv2.Laplacian(g[len(g) // 2], cv2.CV_32F).var())
        # mouth motion: mean absolute change between frames in the lower half of the crop
        out["mouth_motion"] = float(np.abs(np.diff(g[:, h // 2:], axis=0)).mean()) if len(g) > 1 else np.nan
    return out


def is_shofo(r):
    """(18 Nov) Shofo clips are marked by their licence text; their ids have no 'sh' (prepare_wild never added it)."""
    return str(r.get("licence") or "").startswith("Shofo") or r["source_id"].startswith("wild_sh")


def shofo_groups(paths):
    from autosync.data.rows import read_pre
    return {r["group"] for r in read_pre(paths) if is_shofo(r)}


def eda_pre(R, paths, sample, include_test, seed):
    from autosync.data.rows import read_pre
    rows = read_pre(paths)                      # a speaker cropped by both people counts once
    if not rows:
        return
    for r in rows:
        r["dataset"] = r.get("dataset") or ("grid" if r["source_id"].startswith("grid") else "ava")
        if is_shofo(r):                                    # (17 Nov) Shofo dataset clips, shown apart from hand-picked videos
            r["dataset"] = "shofo"
    R.h("1. The cropped clips (after preprocessing)")
    R.p("One row per source clip. `ok` clips went through face detection, tracking and cropping; the others "
        "were dropped with the reason shown. Duration = frames / 25.")
    ds = sorted({r["dataset"] for r in rows})
    tab, js = [], {}
    for d in ds:
        for s in ("train", "val", "calib", "test"):
            rr = [r for r in rows if r["dataset"] == d and r.get("split") == s]
            if not rr:
                continue
            ok = [r for r in rr if r.get("status") == "ok"]
            skip = Counter(r.get("status") for r in rr if r.get("status") != "ok")
            dur = [int(r["n_frames"]) / C.FPS for r in ok if r.get("n_frames")]
            grp = {"ava": "films", "grid": "speakers", "crema": "actors"}.get(d, "videos")
            ng = len({r["group"] for r in rr})
            tab.append([d.upper(), s, f"{ng} {grp}", len(ok), sum(skip.values()),
                        ", ".join(f"{k} {v}" for k, v in skip.most_common()) or "-",
                        f"{sum(dur) / 3600:.2f}", f"{np.mean(dur):.1f}" if dur else "-"])
            js[f"{d}_{s}"] = {"groups": ng, "ok": len(ok), "skipped": dict(skip), "hours": sum(dur) / 3600}
    R.table(["Data", "Split", "Groups", "Clips ok", "Dropped", "Drop reasons", "Hours", "Mean length s"], tab)
    R.js["clips"] = js

    # leakage: no speaker / film in two splits
    where = defaultdict(set)
    for r in rows:
        where[(r["dataset"], r["group"])].add(r.get("split"))
    leak = [f"{d}:{g} in {sorted(s)}" for (d, g), s in where.items() if len(s) > 1]
    R.p("**Leakage check:** " + ("no speaker or film appears in more than one split." if not leak
                                 else "FAILED: " + "; ".join(leak)))
    R.js["leakage"] = leak

    seen = [r for r in rows if r.get("status") == "ok" and (include_test or r.get("split") != "test")]
    R.p("The figures and statistics below use train, val and calib clips only"
        + (" (test included after the freeze)." if include_test else "; test clips are only counted above."))
    plt = _plt()
    by = {d.upper(): [r for r in seen if r["dataset"] == d] for d in ds}
    by = {k: v for k, v in by.items() if v}
    if not by:
        R.p("(no usable train/val/calib clips yet, so no figures)")
        return

    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    hist(ax[0], {k: [int(r["n_frames"]) / C.FPS for r in v] for k, v in by.items()},
         np.arange(0, 10.5, 0.25), "clip length (s)", C.MIN_DURATION_S, "2 s minimum")
    hist(ax[1], {k: [float(r["face_coverage"] or 0) for r in v] for k, v in by.items()},
         np.linspace(0.5, 1.0, 26), "face coverage (share of frames with a face)", 0.9, "train filter 0.9")
    allrows = [r for r in rows if include_test or r.get("split") != "test"]
    reasons = Counter(r.get("status") for r in allrows)
    names = [k for k, _ in reasons.most_common()]
    ax[2].barh(names, [reasons[k] for k in names], color=COLORS[0], height=0.6)
    for i, k in enumerate(names):
        ax[2].text(reasons[k], i, f" {reasons[k]}", va="center", color=INK, fontsize=8)
    ax[2].invert_yaxis()
    ax[2].set_xlabel("clips")
    ax[2].set_title("outcome of preprocessing", color=INK, fontsize=9)
    R.fig(fig, "fig_clips", "Clip length, face coverage and preprocessing outcome (train/val/calib).")

    # clips per speaker / film
    fig, axs = plt.subplots(1, len(by), figsize=(5.5 * len(by), 3), squeeze=False)
    for ax, (k, v) in zip(axs[0], by.items()):
        cnt = Counter(r["group"] for r in v)
        g = sorted(cnt, key=lambda x: (-cnt[x], x))
        ax.bar(range(len(g)), [cnt[x] for x in g], color=COLORS[0], width=0.8)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(g if len(g) <= 30 else [""] * len(g), rotation=90, fontsize=7)
        ax.set_ylabel("clips ok")
        ax.set_title(f"{k}: clips per {({'AVA': 'film', 'GRID': 'speaker'}).get(k, 'video')} "
                     f"(min {min(cnt.values())}, max {max(cnt.values())})", color=INK, fontsize=9)
    R.fig(fig, "fig_groups", "Clips per speaker (GRID) and per film (AVA): how balanced the sources are.")

    # content measures on a sample
    rng = random.Random(seed)
    stats = {}
    for k, v in by.items():
        pick = rng.sample(v, min(sample, len(v)))
        xs = []
        for r in pick:
            try:
                xs.append(clip_content(r))
            except Exception as ex:                       # a missing file is reported, not fatal
                print("skip", r["source_id"], ex)
        stats[k] = xs
        print(f"content stats: {k} {len(xs)} clips")
    keys = [("loudness_dbfs", "loudness (dBFS)", np.arange(-50, 0, 1.5)),
            ("speech_share", "speech share of the clip", np.linspace(0, 1, 26)),
            ("snr_rough_db", "rough SNR (dB, loud vs quiet frames)", np.arange(0, 80, 2.5)),
            ("brightness", "brightness (0-255)", np.arange(0, 256, 8)),
            ("sharpness", "sharpness (Laplacian variance)", 30),
            ("mouth_motion", "mouth motion (mean frame change)", 30)]
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.5))
    tab = []
    for ax, (key, lab, bins) in zip(axs.ravel(), keys):
        g = {k: [x.get(key, np.nan) for x in xs] for k, xs in stats.items()}
        if isinstance(bins, int):
            allv = np.concatenate([np.asarray(v, float) for v in g.values()])
            allv = allv[np.isfinite(allv)]
            hi = np.percentile(allv, 98) if len(allv) else 1
            bins = np.linspace(0, hi, bins)
        hist(ax, g, bins, lab)
        for k, v in g.items():
            tab.append([k, lab, q(v)])
    R.fig(fig, "fig_content", f"Audio and video content of {sample} random clips per dataset.")
    R.p("Percentiles 5 / 50 / 95 of the content measures (sampled clips):")
    R.table(["Data", "Measure", "p5 / median / p95"], tab)
    R.js["content"] = {k: {key: q([x.get(key, np.nan) for x in xs]) for key, _, _ in keys} for k, xs in stats.items()}
    R.p("How to read it: GRID is studio-clean (high SNR, frontal, even light), AVA films vary much more "
        "(darker scenes, softer faces, music and effects under the speech). That difference is the reason "
        "for training on both and for the C0-C2 degradations.")


# ---------------------------------------------------------------- 1b. per-clip sync check (17 Nov)
def eda_clip_sync(R, path, min_conf=3.0, shofo=frozenset()):
    """How many movie / real-life clips passed SyncNet's per-clip check (clip_sync.py) and why the rest failed."""
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return
    def ds(r):
        sid = r["source_id"]
        return "SHOFO" if sid.startswith("wild_sh") or r.get("group") in shofo else "WILD" if sid.startswith("wild") else "AVA"
    R.h("1b. Per-clip sync check (which clips are kept for training)")
    R.p("Every movie and real-life clip was checked with SyncNet's own rule on its own sound (clip_sync.py). "
        f"A clip is kept if the answer is clear (confidence >= {min_conf:g}) AND at offset 0 or +-1 frame. "
        "'Unclear' = no clear lip-sync signal (side face, off-screen voice, too short); 'off-sync' = a clear "
        "answer at another offset (the visible face is not the voice, or the upload is out of sync).")
    tab, js, confs = [], {}, defaultdict(list)
    for d in ("AVA", "WILD", "SHOFO"):
        rr = [r for r in rows if ds(r) == d]
        if not rr:
            continue
        clear = [r for r in rr if r["conf"] != "" and float(r["conf"]) >= min_conf]
        clean = [r for r in clear if abs(int(r["delta"])) <= 1]
        n = len(rr)
        tab.append([d, n, f"{len(clean)} ({100 * len(clean) / n:.0f} %)", f"{n - len(clear)} ({100 * (n - len(clear)) / n:.0f} %)",
                    f"{len(clear) - len(clean)} ({100 * (len(clear) - len(clean)) / n:.0f} %)"])
        js[d] = {"checked": n, "kept": len(clean), "unclear": n - len(clear), "off_sync": len(clear) - len(clean)}
        confs[d] = [float(r["conf"]) for r in rr if r["conf"] != ""]
    R.table(["Data", "Clips checked", "Kept (clean)", "Unclear", "Off-sync"], tab)
    R.js["clip_sync"] = js
    plt = _plt()
    fig, ax = plt.subplots(1, 1, figsize=(6, 3))
    hist(ax, confs, np.arange(0, 15.5, 0.5), "SyncNet confidence on the clip's own sound", min_conf, "kept from here")
    R.fig(fig, "fig_clip_sync", "SyncNet confidence per clip, by source: clean sources sit to the right of the line.")


# ---------------------------------------------------------------- 1c. a look at a few clips (not for the report)
def sample_frames(R, paths, n, seed):
    """Middle frame of n random clips per dataset in one grid, to eyeball crop quality. Real-life datasets show
    other people's faces: this figure is for checking only and must NOT go into the report or slides."""
    import cv2
    from autosync.data.rows import read_pre
    rows = [r for r in read_pre(paths) if r.get("status") == "ok" and r.get("split") != "test"]
    rng = random.Random(seed)
    tiles = []
    for d in ("shofo", "wild"):
        rr = [r for r in rows if r["source_id"].startswith("wild") and is_shofo(r) == (d == "shofo")]
        for r in rng.sample(rr, min(n, len(rr))):
            cap = cv2.VideoCapture(r["crop_path"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(r.get("n_frames") or 0) // 2))
            ok, f = cap.read()
            cap.release()
            if ok:
                tiles.append(cv2.resize(f, (112, 112)))
    if not tiles:
        return
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.full((112, 112, 3), 255, np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    out = Path(R.out) / "CHECK_ONLY_sample_frames_not_for_report.jpg"
    cv2.imwrite(str(out), grid)
    R.p(f"Sample frames for checking the crops: `{out.name}` (other people's faces: NOT for the report or slides).")


# ---------------------------------------------------------------- 2. AVA labels
def eda_ava(R, label_dirs, splits_csv, include_test):
    import pandas as pd
    files = [p for d in label_dirs for p in Path(d).rglob("*-activespeaker.csv")]
    if not files:
        print("no AVA label files found"); return
    split = {}
    if splits_csv:
        with open(splits_csv) as f:
            split = {r["unit"]: r["split"] for r in csv.DictReader(f)}
    df = pd.concat([pd.read_csv(p, header=None, names=["film", "t", "x1", "y1", "x2", "y2", "label", "ent"])
                    for p in files], ignore_index=True)
    df["label"] = df["label"].replace(ALIASES)
    df["split"] = df["film"].map(split).fillna("not in splits")
    R.h("2. Movie data: AVA-ActiveSpeaker labels")
    R.p("AVA gives, for 15 minutes of each film, a face box every ~0.04-0.05 s with a label: speaking and "
        "audible, speaking but not audible, or not speaking. We only crop SPEAKING_AUDIBLE stretches.")
    cnt = df.groupby("split")["film"].nunique()
    R.table(["Split", "Films", "Face boxes"], [[s, int(cnt[s]), int((df["split"] == s).sum())] for s in cnt.index])
    seen = df if include_test else df[df["split"] != "test"]
    R.p(f"Statistics below use {seen['film'].nunique()} films "
        + ("(all)." if include_test else "(test films only counted)."))
    lab = seen["label"].value_counts()
    R.table(["Label", "Boxes", "%"], [[k, int(lab.get(k, 0)), f"{100 * lab.get(k, 0) / len(seen):.1f}"] for k in AVA_LABELS])
    seen = seen.assign(h=(seen["y2"] - seen["y1"]).clip(0, 1))
    fpt = seen.groupby(["film", "t"]).size()

    # speaking runs per face track (gap <= 0.2 s), raw and with 0.5 s pauses joined (as in prepare_ava)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prepare_ava import runs
    raw, joined, faceh, film_of = [], [], [], []
    for _, g in seen.sort_values("t").groupby("ent"):
        ts, ls = g["t"].to_numpy(), g["label"].tolist()
        raw += [b - a for a, b in runs(ts, ls, 0.0)]
        jr = runs(ts, ls, 0.0, max_pause_s=0.5)
        joined += [b - a for a, b in jr]
        for a, b in jr:
            if b - a >= C.MIN_DURATION_S:
                faceh.append(float(g.loc[(g["t"] >= a) & (g["t"] <= b), "h"].median()))
                film_of.append(g["film"].iloc[0])
    raw, joined, faceh = map(np.array, (raw, joined, faceh))
    px50 = 50 / 720
    keep = (joined >= C.MIN_DURATION_S).sum()
    usable = int((faceh >= px50).sum())
    per_film = Counter(f for f, h in zip(film_of, faceh) if h >= px50)
    per_film = np.array([per_film.get(f, 0) for f in seen["film"].unique()])
    R.p(f"Speaking runs: {len(raw)} raw runs, median {np.median(raw):.2f} s; only {(raw >= 2).mean() * 100:.0f} % "
        f"are at least 2 s. Joining pauses of at most 0.5 s on the same tracked face gives {len(joined)} runs, "
        f"{keep} of them at least 2 s; {usable} of those have a face of at least 50 px at 720p "
        f"(usable clips per film: median {np.median(per_film):.0f}, range {per_film.min()}-{per_film.max()}; "
        f"talkative films give many more than quiet ones).")
    R.js["ava"] = {"films": int(seen["film"].nunique()), "labels": {k: int(v) for k, v in lab.items()},
                   "runs_raw_median_s": float(np.median(raw)), "runs_ge2_joined": int(keep), "usable": usable,
                   "usable_per_film_median": float(np.median(per_film)), "faces_per_time_mean": float(fpt.mean())}

    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    hist(ax[0], {"raw runs": raw, "pauses <= 0.5 s joined": joined}, np.arange(0, 10.25, 0.25),
         "speaking run length (s)", 2.0, "2 s minimum")
    ax[0].set_ylabel("% of runs")
    hist(ax[1], {"all boxes": seen["h"], "kept speaking runs": faceh}, np.linspace(0, 0.8, 33),
         "face height (share of frame height)", px50, "50 px at 720p")
    ax[1].set_ylabel("% of boxes / runs")
    k = fpt.clip(upper=6).value_counts().sort_index()
    ax[2].bar([str(i) if i < 6 else "6+" for i in k.index], 100 * k.values / k.sum(), color=COLORS[0], width=0.6)
    ax[2].set_xlabel("faces on screen at the same time")
    ax[2].set_ylabel("% of time stamps")
    R.fig(fig, "fig_ava", "AVA: speaking run lengths, face sizes and number of faces on screen.")


# ---------------------------------------------------------------- 3. evaluation design
def eda_eval(R, path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if not r.get("control")]
    if not rows:
        return
    if rows[0].get("split") == "test":
        sys.exit("--eval: the test split stays closed")
    R.h(f"3. Evaluation conditions ({rows[0].get('split')} split)")
    R.p("Each clip is searched for inside a long recorder file; tau is where the clip starts in that file. "
        "Each group holds M clips and their M recorders, so every clip has 1 matching and M-1 non-matching files.")
    tab = []
    for mode in ("CAM", "VID"):
        for lvl in C.LEVELS:
            rr = [r for r in rows if r["mode"] == mode and r["level"] == lvl]
            if not rr:
                continue
            m = [r for r in rr if r["is_match"] == "1"]
            nm = [r for r in rr if r["is_match"] != "1"]
            same = np.mean([r.get("same_speaker") == "1" for r in nm]) if nm else np.nan
            tab.append([mode, lvl, len({r["clip"] for r in rr}), len(rr), f"{100 * len(m) / len(rr):.0f} %",
                        f"{100 * same:.0f} %", q([float(r["video_s"]) for r in m]),
                        q([float(r["tau_s"]) for r in m])])
    R.table(["Mode", "Level", "Clips", "Pairs", "Matching", "Same speaker among non-matching",
             "Clip length s (p5/50/95)", "tau s (p5/50/95)"], tab)
    m = [r for r in rows if r["is_match"] == "1"]
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    hist(ax[0], {"matching pairs": [float(r["tau_s"]) for r in m]}, np.arange(-12, 22, 1), "tau (s)")
    ax[0].set_ylabel("% of pairs")
    hist(ax[1], {"matching pairs": [float(r["video_s"]) for r in m]}, np.arange(0, 10.5, 0.5), "clip length (s)")
    ax[1].set_ylabel("% of pairs")
    R.fig(fig, "fig_eval", "Where the clip sits in the recorder (tau) and clip lengths in the evaluation.")
    R.js["eval"] = {"file": str(path), "rows": len(rows)}


# ---------------------------------------------------------------- 4. what C0 / C1 / C2 look and sound like
def eda_levels(R, pre_paths, musan, rirs, seed):
    import soundfile as sf
    from scipy.signal import spectrogram
    from autosync.augment.audio import NoiseBank
    from autosync.data.conditions import AUDIO_LEVELS, VIDEO_LEVELS, build_video_condition, degrade_audio
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cache_embeddings import read_crops
    row = None
    for p in pre_paths:
        with open(p) as f:
            row = next((r for r in csv.DictReader(f) if r.get("status") == "ok" and r.get("split") == "train"), None)
        if row:
            break
    if row is None:
        print("levels demo: no train clip found"); return
    a, _ = sf.read(row["audio_path"], dtype="float32")
    frames = read_crops(row["crop_path"])
    bank = NoiseBank.from_dirs(musan, rirs) if (musan or rirs) else NoiseBank()
    rng = np.random.default_rng(seed)
    R.h("4. The difficulty levels C0 / C1 / C2")
    R.table(["Level", "Room RT60 s", "Mic distance m", "Noise", "SNR dB", "Codec", "Face size px", "Video CRF",
             "Hidden frames"],
            [[k, "%.1f-%.1f" % L["rt60"], "%.0f-%.0f" % L["dist"], ", ".join(L["noise"]), "%g to %g" % L["snr"],
              f"mp3 {L['mp3_kbps']} kbps" if L["mp3_kbps"] else "-",
              "%g-%g" % V["face_px"] if V["face_px"] else "full", V["crf"] or "-", f"{int(V['occlude'] * 100)} %"]
             for (k, L), V in zip(AUDIO_LEVELS.items(), VIDEO_LEVELS.values())])
    plt = _plt()
    fig, axs = plt.subplots(2, 4, figsize=(11, 5), gridspec_kw={"height_ratios": [1, 1.1]})
    mid = len(frames) // 2
    vids = [frames]
    auds = [a]
    shown = [mid]
    for lvl in C.LEVELS:
        y, _ = degrade_audio(a, lvl, rng, bank)
        auds.append(y)
        v, _, occ = build_video_condition(frames, lvl, rng)
        vids.append(v)
        shown.append(int(np.flatnonzero(occ)[0]) if occ.any() else mid)   # show a hidden-mouth frame at C2
    for i, (name, y, v, k) in enumerate(zip(["clean"] + list(C.LEVELS), auds, vids, shown)):
        f, t, S = spectrogram(y, fs=C.SR, nperseg=400, noverlap=240)
        axs[0, i].pcolormesh(t, f / 1000, 10 * np.log10(S + 1e-10), cmap="Greys", shading="auto",
                             vmin=-100, vmax=-30)
        axs[0, i].set_title(name, color=INK, fontsize=9)
        axs[0, i].set_xlabel("time (s)")
        axs[0, i].set_ylabel("kHz" if i == 0 else "")
        axs[0, i].grid(False)
        k = min(k, len(v) - 1)
        axs[1, i].imshow(v[k][:, :, ::-1])
        axs[1, i].axis("off")
    R.fig(fig, "fig_levels", "One training clip clean and at C0, C1, C2: audio spectrogram (top) and the face "
                             "crop the model sees (bottom; C2 can hide the mouth).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", nargs="+", default=[])
    ap.add_argument("--ava-labels", nargs="+", default=[])
    ap.add_argument("--ava-splits")
    ap.add_argument("--eval")
    ap.add_argument("--levels-demo", action="store_true")
    ap.add_argument("--musan")
    ap.add_argument("--rirs")
    ap.add_argument("--sample", type=int, default=200, help="clips per dataset for the content statistics")
    ap.add_argument("--include-test", action="store_true", help="only after the freeze")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clip-sync", help="clip_sync.py CSV: how many movie / real-life clips pass the per-clip check")
    ap.add_argument("--frames", type=int, default=0, help="also save N sample frames per real-life source (checking only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.pre = [p for p in a.pre if Path(p).exists() or print("not found, skipped:", p)]
    R = Report(a.out)
    if a.pre:
        eda_pre(R, a.pre, a.sample, a.include_test, a.seed)
    if a.clip_sync and Path(a.clip_sync).exists():
        eda_clip_sync(R, a.clip_sync, shofo=shofo_groups(a.pre) if a.pre else frozenset())
    if a.frames and a.pre:
        sample_frames(R, a.pre, a.frames, a.seed)
    if a.ava_labels:
        eda_ava(R, a.ava_labels, a.ava_splits, a.include_test)
    if a.eval:
        eda_eval(R, a.eval)
    if a.levels_demo and a.pre:
        eda_levels(R, a.pre, a.musan, a.rirs, a.seed)
    R.save()


if __name__ == "__main__":
    main()
