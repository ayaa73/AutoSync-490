"""More real-life TRAINING clips from the Shofo Talking Head dataset (Hugging Face, gated; 17 Nov).

Shofo/shofo-talking-head-en: ~10,000 vertical TikTok talking-head videos (~67 s, 576 x 1024), already filtered by
its authors for one centred face, the voice belonging to that face, SyncNet-checked sync, and no lip-syncs or dubs.
We take a random sample (default 200 videos, only the first 30 s of each), so the data is varied but small:
  1. metadata.parquet is downloaded once; rows with audio, without music, 20-180 s long are kept; a seeded random
     sample is written to --list (on Drive), so a rerun (or a Colab stop) always uses the SAME videos.
  2. for each sampled video not yet done: download the mp4 to Colab's disk -> scripts/prepare_wild.py (SyncNet's
     face tracker, 5 s pieces, split 80/20 by video) -> scripts/grid_parts.py saves that video's crops on Drive
     -> the mp4 is deleted. Only the small crops are kept (about 3 MB per video).
The clips then go through step 19w's check (clip_sync.py) and 19m's training, exactly like the hand-picked videos.

Leakage rule: our TikTok TEST clips (wild_in and the phone's group B) must not be in here. The dataset has no
creator names, so --skip-from lists folders whose file names may hold TikTok ids (15-20 digits); those ids are
skipped. Two videos of the same creator can still land in train and val (Val then slightly optimistic: report it).

  python scripts/fetch_shofo.py --list .../manifests/shofo_sample.csv --n 200 --syncnet third_party/syncnet_python \
      --out /content/data/wild_proc --parts .../processed/wild_proc_parts --skip-from .../wild_in
(the Hugging Face read token comes from the HF_TOKEN environment variable)
"""
import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_wild import video_id  # noqa: E402

REPO = "Shofo/shofo-talking-head-en"
PREFIX = "sh"
LICENCE = "Shofo talking-head dataset (Hugging Face, gated; terms accepted), (c) owners; training only, not redistributed"


def pick(meta, n, seed, min_s, max_s, skip_ids):
    """Seeded random sample of usable rows: audio, no music, English, min_s..max_s long, not a test clip."""
    m = meta
    if "has_audio" in m:
        m = m[m["has_audio"].astype(bool)]
    if "has_music" in m:
        m = m[~m["has_music"].fillna(False).astype(bool)]
    if "language" in m:
        m = m[m["language"].fillna("en").astype(str).str.startswith("en")]
    if "duration_ms" in m:
        m = m[(m["duration_ms"] >= min_s * 1000) & (m["duration_ms"] <= max_s * 1000)]
    m = m[~m["video_id"].astype(str).isin(skip_ids)]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(m))[:n]
    return m.iloc[sorted(idx)]


def file_of(row):
    """Path of the mp4 inside the repository: file_name if the metadata has it, else videos/<first 2 digits>/<id>.mp4."""
    fn = str(row.get("file_name") or "")
    if fn and fn.lower().endswith(".mp4"):
        return fn if "/" in fn else f"videos/{str(row['video_id'])[:2]}/{fn}"
    vid = str(row["video_id"])
    return f"videos/{vid[:2]}/{vid}.mp4"


def ids_in(folders):
    out = set()
    for d in folders or []:
        for f in Path(d).glob("*"):
            out.update(re.findall(r"\d{15,20}", f.name))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="CSV of the sampled videos (kept on Drive)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-s", type=float, default=20)
    ap.add_argument("--max-s", type=float, default=180)
    ap.add_argument("--use-s", type=float, default=30, help="only the first N seconds of each video are cut into clips")
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--out", required=True, help="wild_proc folder on Colab's disk")
    ap.add_argument("--parts", required=True, help="Drive folder for the saved per-video crops (wild_proc_parts)")
    ap.add_argument("--tmp", default="/content/shofo_tmp")
    ap.add_argument("--skip-from", nargs="*", help="folders with our TikTok test clips (their ids are never used)")
    ap.add_argument("--avoid", nargs="*", default=[],
                    help="(18 Nov) other sample lists whose videos are never picked here (train list <-> test list)")
    ap.add_argument("--split", choices=["auto", "calib", "test"], default="auto",
                    help="auto = train/val by video; calib = videos only for fitting the confidence thresholds; "
                         "test = a held-out TEST set, closed until the freeze")
    a = ap.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("No Hugging Face token: run the cell again and paste your Read token when asked.")
    from huggingface_hub import hf_hub_download

    lst = Path(a.list)
    have = list(csv.DictReader(open(lst))) if lst.exists() else []
    if len(have) < a.n:                                     # first run, or --n raised later (17 Nov: 200 -> 400)
        import pandas as pd
        try:
            meta = pd.read_parquet(hf_hub_download(REPO, "metadata.parquet", repo_type="dataset", token=token))
        except Exception as ex:                             # usually: conditions not accepted, or a wrong token
            sys.exit(f"Could not open the dataset ({type(ex).__name__}). Check: 1) you accepted the conditions on "
                     f"huggingface.co/datasets/{REPO} with the SAME account, 2) the token is a Read token of that account.")
        avoid = {r["video_id"] for f in a.avoid if Path(f).exists() for r in csv.DictReader(open(f))}
        sel = pick(meta, a.n, a.seed, a.min_s, a.max_s, ids_in(a.skip_from) | avoid)
        old_ids = {r["video_id"] for r in have}
        new_rows = [{"video_id": str(r["video_id"]), "path": file_of(r), "duration_s": round(r.get("duration_ms", 0) / 1000, 1)}
                    for _, r in sel.iterrows() if str(r["video_id"]) not in old_ids]
        new_rows = new_rows[:a.n - len(have)]               # the videos already in the list always stay (same seed)
        lst.parent.mkdir(parents=True, exist_ok=True)
        with open(lst, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["video_id", "path", "duration_s"])
            w.writeheader()
            w.writerows(have + new_rows)
        print(f"dataset: {len(meta)} videos; list now {len(have) + len(new_rows)} (+{len(new_rows)} new, seed {a.seed}) -> {lst}",
              flush=True)
    rows = list(csv.DictReader(open(lst)))
    pre = Path(a.out) / "preprocessed.csv"
    done = {r["group"] for r in csv.DictReader(open(pre))} if pre.exists() else set()
    todo = [r for r in rows if video_id(Path(r["path"]).name) not in done and PREFIX + video_id(Path(r["path"]).name) not in done]   # ids are saved WITHOUT "sh" (18 Nov fix)
    print(f"{len(rows)} sampled videos, {len(rows) - len(todo)} already done, {len(todo)} to do", flush=True)
    here = Path(__file__).resolve().parent
    n_ok = 0
    for k, r in enumerate(todo, 1):
        try:
            local = hf_hub_download(REPO, r["path"], repo_type="dataset", token=token, local_dir=a.tmp)
        except Exception as ex:
            print(f"[{k}/{len(todo)}] {r['video_id']}: download failed ({type(ex).__name__}), skipped", flush=True)
            continue
        p = subprocess.run([sys.executable, str(here / "prepare_wild.py"), "--videos", local, "--syncnet", a.syncnet,
                            "--out", a.out, "--max-s", str(a.use_s), "--prefix", PREFIX, "--licence", LICENCE,
                            "--split", a.split],
                           capture_output=True, text=True)
        Path(local).unlink(missing_ok=True)
        vid = next((ln.split()[1] for ln in p.stdout.splitlines() if ln.startswith("VIDEO_DONE ")), None)
        info = next((ln for ln in p.stdout.splitlines() if " -> " in ln), p.stderr[-300:].strip())
        print(f"[{k}/{len(todo)}] {info}", flush=True)
        if vid is None:
            continue
        s = subprocess.run([sys.executable, str(here / "grid_parts.py"), "save", "--data", str(Path(a.out).parent),
                            "--name", Path(a.out).name, "--key", "group", f"--speaker={vid}", "--dest", a.parts],
                           capture_output=True, text=True)
        if s.returncode:
            print(s.stdout + s.stderr)
            sys.exit("SAVING TO DRIVE FAILED: free Drive space (and empty the Trash), then START HERE and this cell again.")
        n_ok += 1
    mine = {video_id(Path(r["path"]).name) for r in rows} | {PREFIX + video_id(Path(r["path"]).name) for r in rows}
    clips = [r for r in csv.DictReader(open(pre)) if r.get("status") == "ok" and r.get("licence", "").startswith("Shofo")
             and r["group"] in mine] if pre.exists() else []
    if a.split in ("calib", "test"):
        print(f"\nShofo {a.split.upper()} set: {n_ok} new videos this run; {len(clips)} {a.split} clips from "
              f"{len({c['group'] for c in clips})} videos" + (" (closed until the freeze)" if a.split == "test" else ""))
    else:
        print(f"\nShofo: {n_ok} new videos this run; {len(clips)} clips in total "
              f"({sum(c['split'] == 'train' for c in clips)} train, {sum(c['split'] == 'val' for c in clips)} val)")


if __name__ == "__main__":
    main()
