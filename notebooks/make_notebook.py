"""Generates autosync_colab.ipynb (run: python notebooks/make_notebook.py)."""
import json
from pathlib import Path

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
GUARD = ("if 'PERSIST' not in globals():\n"
         "    raise SystemExit('Colab restarted: run START HERE first (top of the notebook), then this cell again.')\n"
         "import os, matplotlib.pyplot as plt\n"
         "PRE_GRID = [p for p in ['/content/data/grid_proc/preprocessed.csv', '/content/data/grid_proc_aya/preprocessed.csv'] if os.path.exists(p)]\n")
def code(s):
    s = s.strip("\n")
    if "PERSIST" in s and "PERSIST = " not in s:      # every step after START HERE: friendly stop instead of NameError
        s = GUARD + s
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""
# AutoSync on Colab

**Every time you open this notebook (or after Colab disconnects):** run the **START HERE** cell first.
It brings back everything saved on Google Drive, so nothing has to be downloaded twice.

Then run the numbered steps in order. Each step checks whether it was already done and
skips itself, so running a step twice is safe.

Colab's own disk (`/content`) is wiped when you close the laptop or the session times out.
Everything that matters is saved to `MyDrive/autosync` (`PERSIST`).
""")
md("## ▶ START HERE (every session)")
START = r"""
import os, glob
%cd /content
from google.colab import drive
drive.mount('/content/drive', force_remount=True)
PERSIST = '/content/drive/MyDrive/autosync'
for d in ['checkpoints', 'logs', 'processed', 'manifests', 'raw/grid', 'weights', 'eval', 'cache']:
    os.makedirs(f'{PERSIST}/{d}', exist_ok=True)

# 1. code (finds the zip even if Drive renamed it, e.g. 'autosync_code (1).zip')
zips = sorted(glob.glob(f'{PERSIST}/autosync_code*.zip'), key=os.path.getmtime)
if not zips:
    raise SystemExit('autosync_code.zip is not in MyDrive/autosync. Upload it there, then run this cell again.')
CODE_ZIP = zips[-1]
print('using', CODE_ZIP)
!rm -rf /content/autosync && mkdir -p /content/autosync
!unzip -q -o "{CODE_ZIP}" -d /content/autosync
%cd /content/autosync
!pip install -q -e ".[train,dev]" > /tmp/pip.log 2>&1 && echo "packages OK"

# 2. SyncNet code + weights (weights are kept on Drive after the first download)
!git clone -q https://github.com/joonson/syncnet_python third_party/syncnet_python
W = f'{PERSIST}/weights'
SN = 'third_party/syncnet_python'
WFILES = {'syncnet_v2.model': f'{SN}/data', 'example.avi': f'{SN}/data', 'sfd_face.pth': f'{SN}/detectors/s3fd/weights'}
MIN_MB = {'syncnet_v2.model': 40, 'example.avi': 1, 'sfd_face.pth': 80}     # real sizes ~52, ~1.6, ~86 MB
def good(path, name):
    return os.path.exists(path) and os.path.getsize(path) > MIN_MB[name] * 1e6
for d in set(WFILES.values()):
    os.makedirs(d, exist_ok=True)
if all(good(f'{W}/{n}', n) for n in WFILES):
    for n, d in WFILES.items():
        !cp {W}/{n} {d}/
else:                                   # first time, or an earlier download left empty files: download again
    !cd {SN} && timeout 600 sh download_model.sh > /tmp/dl.log 2>&1     # never hang longer than 10 min
    bad = [n for n, d in WFILES.items() if not good(f'{d}/{n}', n)]
    if bad:
        print('SyncNet DOWNLOAD FAILED for', bad, '(the Oxford site may be down; try again later). Last lines of the log:')
        !tail -5 /tmp/dl.log
    else:
        for n, d in WFILES.items():
            !cp {d}/{n} {W}/
        print('SyncNet weights downloaded and saved to Drive')

# 3. bring back saved work from Drive
!mkdir -p /content/data/raw/grid data/manifests
if os.path.exists(f'{PERSIST}/manifests/hashes.json'):
    !cp -r {PERSIST}/manifests/* data/manifests/
for z in sorted(glob.glob(f'{PERSIST}/raw/grid/s*.zip')):
    !unzip -q -n "{z}" -d /content/data/raw/grid
!rm -rf /content/data/raw/grid/__MACOSX
if os.path.exists(f'{PERSIST}/raw/noise_small'):
    !cp -r {PERSIST}/raw/noise_small /content/data/
if os.path.exists(f'{PERSIST}/processed/grid_proc.tar'):
    !tar -xf {PERSIST}/processed/grid_proc.tar -C /content/data
if os.path.exists(f'{PERSIST}/processed/ava_proc.tar'):
    !tar -xf {PERSIST}/processed/ava_proc.tar -C /content/data
if os.path.exists(f'{PERSIST}/processed/packed_grid.tar'):
    !tar -xf {PERSIST}/processed/packed_grid.tar -C /content
# Aya's test + calib crops, through the shortcut to her shared folder (renamed autosync_aya)
if os.path.exists('/content/drive/MyDrive/autosync_aya/processed/grid_proc_aya.tar'):
    !tar -xf /content/drive/MyDrive/autosync_aya/processed/grid_proc_aya.tar -C /content/data
# ... or, in Aya's own Colab, her crops on her own Drive
elif os.path.exists(f'{PERSIST}/processed/grid_proc_aya.tar'):
    !tar -xf {PERSIST}/processed/grid_proc_aya.tar -C /content/data

# per-speaker files (new saving since 5 Nov): own crops, and Aya's through the shortcut
for name, dest in [('grid_proc', f'{PERSIST}/processed/grid_proc_parts'),
                   ('grid_proc_aya', f'{PERSIST}/processed/grid_proc_aya_parts'),
                   ('grid_proc_aya', '/content/drive/MyDrive/autosync_aya/processed/grid_proc_aya_parts'),
                   ('ava_proc', f'{PERSIST}/processed/ava_proc_parts'),
                   ('ava_proc', '/content/drive/MyDrive/autosync_aya/processed/ava_proc_parts'),
                   ('crema_proc', f'{PERSIST}/processed/crema_proc_parts'),
                   ('crema_proc', '/content/drive/MyDrive/autosync_aya/processed/crema_proc_parts'),
                   ('wild_proc', f'{PERSIST}/processed/wild_proc_parts'),
                   ('wild_proc', '/content/drive/MyDrive/autosync_aya/processed/wild_proc_parts')]:
    if os.path.exists(dest):
        !python scripts/grid_parts.py restore --data /content/data --name {name} --dest {dest}

# 4. what is ready
print('\n===== STATUS =====')
print('SyncNet weights   :', 'OK' if all(good(f'{d}/{n}', n) for n, d in WFILES.items()) else 'MISSING or EMPTY (see the message above)')
PRE_GRID = [p for p in ['/content/data/grid_proc/preprocessed.csv', '/content/data/grid_proc_aya/preprocessed.csv'] if os.path.exists(p)]   # all GRID crops (steps 19-21)
print('GRID raw videos   :', sorted(os.listdir('/content/data/raw/grid')) or 'none on Drive (fine once the faces are cropped)')
print('Splits made       :', 'yes' if os.path.exists('data/manifests/hashes.json') else 'not yet (step 4)')
print('Faces cropped     :', 'yes' if os.path.exists('/content/data/grid_proc/preprocessed.csv') else 'not yet (step 6)')
print("Aya's crops       :", 'yes' if os.path.exists('/content/data/grid_proc_aya/preprocessed.csv') else 'not yet (shared folder shortcut autosync_aya)')
print('Movie (AVA) crops :', 'yes' if os.path.exists('/content/data/ava_proc/preprocessed.csv') else 'not yet (step 15)')
import subprocess as _sp
try:
    _gpu = _sp.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.strip()
except FileNotFoundError:                          # (25 Nov) a session without a GPU has no nvidia-smi at all
    _gpu = ''
print('GPU               :', _gpu or 'NONE (Runtime > Change runtime type > T4 GPU > Save, then run this cell again)')
print('Real-life crops   :', 'yes' if os.path.exists('/content/data/wild_proc/preprocessed.csv') else 'NOT LOADED (processed/wild_proc_parts)')
print('Noise sounds      :', 'yes' if os.path.exists('/content/data/noise_small') else 'not yet (step 7)')
print('Embeddings cached :', 'yes' if os.path.exists('/content/packed/train/index.json') else 'not yet (step 8)')
"""
code(START)

md("""
## ▶ START HERE for Aya (only when Aya works in rabab's folder, e.g. 19k / 19n on Aya's Colab)
Aya: run THIS cell instead of START HERE. Needs the shortcut **autosync_rabab** in your My Drive (rabab's shared
autosync folder, Editor). Everything is saved into rabab's folder; your own crops are read from your own autosync folder.
""")
AYA_START = (START.replace("PERSIST = '/content/drive/MyDrive/autosync'\n",
                           "PERSIST = '/content/drive/MyDrive/autosync_rabab'     # rabab's folder (shortcut)\n"
                           "AYA = '/content/drive/MyDrive/autosync'                # Aya's own folder\n"
                           "if not os.path.exists(PERSIST):\n"
                           "    raise SystemExit('No autosync_rabab in My Drive: add a shortcut to rabab\\'s shared autosync folder and rename it autosync_rabab.')\n")
             .replace("'/content/drive/MyDrive/autosync_aya/processed/", "f'{AYA}/processed/")
             .replace("/content/drive/MyDrive/autosync_aya/processed/grid_proc_aya.tar", "{AYA}/processed/grid_proc_aya.tar"))
assert "AYA = " in AYA_START and "autosync_aya/processed" not in AYA_START
code(AYA_START)

md("## 1 · Code tests (should say `85 passed`)")
code("!python -m pytest -q 2>&1 | tail -2")

md("## 2 · SyncNet check (should say AV offset 3, confidence about 10)")
code("!python scripts/check_syncnet.py --syncnet third_party/syncnet_python | tee {PERSIST}/logs/check_syncnet.txt")

md("""
## 3 · Download GRID, 8 speakers (~3.5 GB, 10–40 min)
The zip files are saved straight into Drive (`MyDrive/autosync/raw/grid`). If Colab stops in the
middle, just run this cell again: finished speakers are skipped and a half-done one continues.
""")
code(r"""
for s in range(1, 9):
    z = f'{PERSIST}/raw/grid/s{s}.zip'
    if not os.path.exists(z):
        print(f'downloading s{s} ...', flush=True)
        !wget -q --show-progress -c "https://zenodo.org/records/3625687/files/s{s}.zip?download=1" -O "{z}.part" && mv "{z}.part" "{z}"
    !unzip -q -n "{z}" -d /content/data/raw/grid
!rm -rf /content/data/raw/grid/__MACOSX
!ls /content/data/raw/grid; du -sh {PERSIST}/raw/grid
""")

md("""
## 4 · Make the splits (once, then frozen)
Speakers are assigned to train / val / calib / test with seed 0. If the splits already exist on
Drive, rerunning gives exactly the same speaker split (the cell checks this) and only refreshes the
list of clip files.
""")
code(r"""
# The speaker split comes only from seed 0, so rerunning gives the same split. Rerunning
# refreshes the clip list (sources.csv) so it points at the files unzipped in this session.
old = open('data/manifests/grid_splits.csv').read() if os.path.exists('data/manifests/grid_splits.csv') else None
!python scripts/make_splits.py --grid-root /content/data/raw/grid --out data/manifests --seed 0
assert old is None or old == open('data/manifests/grid_splits.csv').read(), 'speaker split changed!'
!cp -r data/manifests/* {PERSIST}/manifests/
!cat data/manifests/grid_splits.csv | head -40
""")

md("## 5 · Crop faces on 10 test clips and look at them")
code(r"""
!python scripts/preprocess_grid.py --sources data/manifests/sources.csv --syncnet third_party/syncnet_python \
    --out /content/data/grid_proc --limit 10 --speakers s1
!cat /content/data/grid_proc/preprocess_report.json
import cv2, matplotlib.pyplot as plt
fs = sorted(glob.glob('/content/data/grid_proc/crops/*.avi'))[:16]
plt.figure(figsize=(12, 6))
for i, f in enumerate(fs):
    cap = cv2.VideoCapture(f); cap.set(cv2.CAP_PROP_POS_FRAMES, 30); ok, im = cap.read()
    if ok:
        plt.subplot(2, 8, i + 1); plt.imshow(im[:, :, ::-1]); plt.axis('off')
plt.show()
!cd /content/data && tar -cf {PERSIST}/processed/grid_proc.tar grid_proc
""")

md("""
## 6 · Crop faces for all downloaded speakers (long, hours)
Saves to Drive after each speaker. If Colab stops, run START HERE and then this cell again:
it continues where it stopped.
""")
code(r"""
for spk in sorted(os.listdir('/content/data/raw/grid')):
    print('=====', spk, flush=True)
    !python scripts/preprocess_grid.py --sources data/manifests/sources.csv --syncnet third_party/syncnet_python \
        --out /content/data/grid_proc --limit 300 --speakers {spk}
    !cd /content/data && tar -cf {PERSIST}/processed/grid_proc.tar grid_proc
!cat /content/data/grid_proc/preprocess_report.json
""")

md("""
## 7 · Noise and room-echo sounds for augmentation (once, ~30 min)
Downloads MUSAN and RIRS_NOISES, keeps a small 16 kHz subset on Drive (well under 1 GB), and
deletes the big archives.
""")
code(r"""
if not os.path.exists(f'{PERSIST}/raw/noise_small'):
    !mkdir -p /content/dl && cd /content/dl && wget -q --show-progress https://www.openslr.org/resources/17/musan.tar.gz && tar -xzf musan.tar.gz && rm musan.tar.gz
    !cd /content/dl && wget -q --show-progress https://www.openslr.org/resources/28/rirs_noises.zip && unzip -q rirs_noises.zip && rm rirs_noises.zip
    !python scripts/make_noise_subset.py --musan /content/dl/musan --rirs /content/dl/RIRS_NOISES/simulated_rirs --out {PERSIST}/raw/noise_small
    !rm -rf /content/dl && cp -r {PERSIST}/raw/noise_small /content/data/
!du -sh /content/data/noise_small
""")

md("""
## 8 · Run frozen SyncNet over every clip and save (1–3 h)
Train gets 2 versions per difficulty level, Val gets 1. Each clip is saved to Drive as soon as it is done,
so if Colab stops, run START HERE and this cell again: it continues where it stopped, and a clip that was
running when Colab died is skipped (and listed), so one bad clip can't stop it twice.
If you are short of time, `--pack-only` packs the clips already saved without embedding new ones.
""")
code(r"""
for split in ['train', 'val']:
    !python scripts/cache_embeddings.py --pre /content/data/grid_proc/preprocessed.csv --split {split} \
        --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
        --out {PERSIST}/cache/{split} --packed /content/packed/{split} --per-speaker 300 --seed 0
    !cd /content && tar -cf {PERSIST}/processed/packed_grid.tar packed
!du -sh /content/packed/*
""")

md("""
## 9 · Train the head (M1), seed 0
Saves a checkpoint to Drive every epoch. If Colab stops, run START HERE and this cell again with
nothing changed: it resumes. The best model is `best.pt`.
""")
code(r"""
RUN = f'{PERSIST}/checkpoints/m1_grid_seed0'
!python scripts/train_head.py --train /content/packed/train --val /content/packed/val --out {RUN} --seed 0
""")
code(r"""
import pandas as pd
RUN = f'{PERSIST}/checkpoints/m1_grid_seed0'
c = pd.read_csv(f'{RUN}/curves.csv')
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
c.plot(x='epoch', y=['train_loss', 'val_loss'], ax=ax[0]); ax[0].set_title('loss')
c.plot(x='epoch', y=['train_acc1f', 'val_sel_acc1f_vid', 'val_C0_acc1f', 'val_C1_acc1f', 'val_C2_acc1f'], ax=ax[1])
ax[1].set_title('Acc@1f'); plt.show()
print('train-val gap (points):', round(100 * (c.train_acc1f.iloc[-1] - c.val_sel_acc1f_vid.iloc[-1]), 1))
""")

md("## 10 · Ablation: same training with the plan's uniform offsets (no hard near-offsets)")
code(r"""
!python scripts/train_head.py --train /content/packed/train --val /content/packed/val \
    --out {PERSIST}/checkpoints/m1_grid_seed0_uniform --seed 0 --p-near 0
""")

md("""
## 11 · Evaluate on Val: AutoSync against SyncNet (b), GCC-PHAT and chance (about 1 h on CPU)
Each clip is hidden at a random offset inside a longer recording, at C0, C1 and C2, with and without
camera audio, and each video is also tried against 9 wrong recordings. Rows are saved to Drive as
they are made, so if Colab stops, run START HERE and this cell again: it continues.
""")
code(r"""
EV = f'{PERSIST}/eval'
RUN = f'{PERSIST}/checkpoints/m1_grid_seed0'
!python scripts/evaluate.py --pre /content/data/grid_proc/preprocessed.csv --split val --ckpt {RUN}/best.pt \
    --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
    --out {EV}/val_m1_grid_seed0_v3.csv --per-speaker 150
!python scripts/report.py --pred {EV}/val_m1_grid_seed0_v3.csv --out {EV}/val_m1_grid_seed0_v3_report
""")

md("""
## 11b · Compare candidate rules on Val (seconds, no SyncNet pass)
Reads the step 11 file and tries the "fused" rule (head match score plus SyncNet's distance) at
several weights. The weight is chosen on Val only.
""")
code(r"""
EV = f'{PERSIST}/eval'
!python scripts/tune_rules.py --pred {EV}/val_m1_grid_seed0_v3.csv --out {EV}/val_rules.json
""")

md("""
## 12 · Calibration: fit the confidence and the thresholds on the Calib speakers (about 2 h on CPU)
Only Calib is used for this. Then the Val report is made again with confidence, auto-sync precision,
and how often wrong recordings are rejected.
""")
code(r"""
EV = f'{PERSIST}/eval'
RUN = f'{PERSIST}/checkpoints/m1_grid_seed0'
!python scripts/evaluate.py --pre /content/data/grid_proc/preprocessed.csv --split calib --ckpt {RUN}/best.pt \
    --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
    --out {EV}/calib_m1_grid_seed0.csv --per-speaker 150
!python scripts/fit_confidence.py --calib {EV}/calib_m1_grid_seed0.csv --out {EV}/confidence_m1_grid_seed0.json
!python scripts/report.py --pred {EV}/val_m1_grid_seed0_v3.csv --conf {EV}/confidence_m1_grid_seed0.json \
    --out {EV}/val_m1_grid_seed0_v3_report
""")

md("""
## 13 · Control experiment: shuffled video frames (~15 min)
If the model really uses lip movement, its accuracy should fall to about chance when the frame order
is shuffled.
""")
code(r"""
EV = f'{PERSIST}/eval'
RUN = f'{PERSIST}/checkpoints/m1_grid_seed0'
!python scripts/evaluate.py --pre /content/data/grid_proc/preprocessed.csv --split val --ckpt {RUN}/best.pt \
    --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
    --out {EV}/val_m1_grid_seed0_shuffled.csv --per-speaker 50 --levels C0 --modes VID --shuffle-frames
!python scripts/report.py --pred {EV}/val_m1_grid_seed0_shuffled.csv --out {EV}/val_m1_grid_seed0_shuffled_report
""")

md("""
## 14 · More GRID speakers: download → crop → delete, one speaker at a time (GPU strongly advised)
Goes through all 33 GRID speakers (s21 has no video) and skips any speaker that already has
`PER_SPK` clips in `preprocessed.csv`. For each new speaker: the zip is downloaded to the Colab disk
(not Drive), unzipped, face-cropped, saved to Drive (`grid_proc.tar`), and the zip and raw videos are
deleted, so Drive only keeps the crops (since 5 Nov one checked file per speaker in `processed/<OUT>_parts`). If Colab stops, run START HERE and this cell again: it
continues with the same speaker, clip by clip. About 30 min per speaker on a GPU, several hours on CPU.
The speaker split never changes: every speaker was assigned on day one (seed 0).
""")
code(r"""
import os, csv, collections
PER_SPK = 300
SAVE_EVERY = 100   # save to Drive after every 100 clips, so a disconnect loses at most ~15 min
# The work is split (31 Oct): each person runs their own list into their own folder.
#   rabab: train + val speakers   -> OUT = 'grid_proc'      (below)
#   Aya:   calib + test speakers  -> OUT = 'grid_proc_aya'  (docs/AYA_TASKS.md)
# Test speakers are only cropped here; nobody looks at their results until the freeze.
# rabab's speakers (finished ones are skipped). Aya: replace with yours, see AYA_TASKS.
SPEAKERS = ['s11', 's12', 's14', 's16', 's19', 's22', 's23', 's9', 's13']
OUT = 'grid_proc'
TAR = f'{PERSIST}/processed/{OUT}.tar'          # old big file (before 5 Nov): only read, never written again
PARTS = f'{PERSIST}/processed/{OUT}_parts'      # new: one small file per speaker, checked after every save
if not os.path.exists(f'/content/data/{OUT}/preprocessed.csv') and os.path.exists(TAR):
    !tar -xf {TAR} -C /content/data          # bring back finished clips (in case START HERE was skipped)
!python scripts/grid_parts.py restore --data /content/data --name {OUT} --dest {PARTS}
import subprocess
def clips_done():
    p = f'/content/data/{OUT}/preprocessed.csv'
    return collections.Counter(r['speaker'] for r in csv.DictReader(open(p))) if os.path.exists(p) else collections.Counter()
for spk in SPEAKERS:
    if clips_done()[spk] >= PER_SPK:
        continue
    print('=====', spk, flush=True)
    root = f'/content/raw_one/{spk}'
    if not os.path.isdir(f'{root}/{spk}'):
        !mkdir -p {root} && wget -q -c "https://zenodo.org/records/3625687/files/{spk}.zip?download=1" -O /content/{spk}.zip
        !unzip -q -n /content/{spk}.zip -d {root} && rm -rf {root}/__MACOSX /content/{spk}.zip
    if not os.path.isdir(f'{root}/{spk}'):
        print(spk, 'download not complete (stopped or cut off). Run this cell again: it continues the download.')
        break
    !python scripts/make_splits.py --grid-root {root} --out /content/manifests_one --seed 0 > /dev/null
    for lim in range(SAVE_EVERY, PER_SPK + 1, SAVE_EVERY):
        if clips_done()[spk] >= lim:
            continue
        !python scripts/preprocess_grid.py --sources /content/manifests_one/sources.csv --syncnet third_party/syncnet_python \
            --out /content/data/{OUT} --limit {lim} --speakers {spk}
        # save only this speaker's file, then check it really arrived on Drive
        r = subprocess.run(['python', 'scripts/grid_parts.py', 'save', '--data', '/content/data', '--name', OUT,
                            '--speaker', spk, '--dest', PARTS], capture_output=True, text=True)
        print(r.stdout + r.stderr, flush=True)
        if r.returncode:
            raise SystemExit('Stopped: saving to Drive failed (see the message above).')
    !rm -rf {root}
    print(spk, 'done:', clips_done()[spk], 'rows', flush=True)
print({s: n for s, n in sorted(clips_done().items(), key=lambda x: int(x[0][1:]))})
!du -sh {PARTS}
""")

md("""
## Later · M2: fine-tune SyncNet itself (approved; needs a GPU, ~1–2 h)
Fine-tunes SyncNet's encoders on the train speakers with strong augmentation. The pretrained model is
scored first on the same check clips, so you can see what fine-tuning changes. Then: demo check with
the new weights, embed every clip again with them (like step 8), retrain the head, evaluate.
""")
code(r"""
M2 = f'{PERSIST}/checkpoints/m2_grid_seed0'
!python scripts/finetune_syncnet.py --pre /content/data/grid_proc/preprocessed.csv --syncnet third_party/syncnet_python \
    --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs --out {M2}
!python scripts/check_syncnet.py --syncnet third_party/syncnet_python --weights {M2}/best.pt
""")
code(r"""
M2 = f'{PERSIST}/checkpoints/m2_grid_seed0'
for split in ['train', 'val']:
    !python scripts/cache_embeddings.py --pre /content/data/grid_proc/preprocessed.csv --split {split} \
        --syncnet third_party/syncnet_python --weights {M2}/best.pt \
        --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
        --out {PERSIST}/cache_m2/{split} --packed /content/packed_m2/{split} --per-speaker 300 --seed 0
    !cd /content && tar -cf {PERSIST}/processed/packed_m2.tar packed_m2
!python scripts/train_head.py --train /content/packed_m2/train --val /content/packed_m2/val \
    --out {PERSIST}/checkpoints/m2head_grid_seed0 --seed 0
""")

md("""
## 15 · Movie data (AVA-ActiveSpeaker): pilot on 3 films (~15 min, CPU is fine)
AVA gives, for 15 minutes of each film, a box around every face and whether that person is speaking
audibly. We cut the speaking moments (at least 2 s), crop the face with exactly the SyncNet geometry,
and keep the matching audio. The film itself is deleted right after cropping (copyright); only the
small crops are kept. Films were split once (seed 0): 40 train, 5 val, 5 calib, 15 test (from AVA's
own val films). Two checks at the end: the contact sheet (every tile should show a centred face) and
the sync check (most clips with a clear answer should be at offset 0 or ±1). Send both to Claude.
""")
code(r"""
import csv
!mkdir -p /content/ava && cd /content/ava && wget -q -c https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_train_v1.0.tar.bz2 && wget -q -c https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_val_v1.0.tar.bz2 && tar -xjf ava_activespeaker_train_v1.0.tar.bz2 && tar -xjf ava_activespeaker_val_v1.0.tar.bz2
# the val archive unpacks into a folder called ava_activespeaker_test_v1.0
!python scripts/make_splits.py --ava-train-labels /content/ava/ava_activespeaker_train_v1.0 --ava-val-labels /content/ava/ava_activespeaker_test_v1.0 --out /content/manifests_ava --seed 0 > /dev/null
!mkdir -p {PERSIST}/manifests && cp /content/manifests_ava/ava_splits.csv {PERSIST}/manifests/ava_splits.csv
films = {s: [r['unit'] for r in csv.DictReader(open('/content/manifests_ava/ava_splits.csv')) if r['split'] == s]
         for s in ('train', 'val', 'calib', 'test')}
print({s: len(f) for s, f in films.items()})
PILOT = ','.join(films['train'][:3])
!python scripts/prepare_ava.py --films={PILOT} --labels /content/ava --splits /content/manifests_ava/ava_splits.csv --out /content/data/ava_proc
for film in PILOT.split(','):              # one checked file per film on Drive (never one big file)
    !python scripts/grid_parts.py save --data /content/data --name ava_proc --key group --speaker={film} --dest {PERSIST}/processed/ava_proc_parts
!python scripts/contact_sheet.py --pre /content/data/ava_proc/preprocessed.csv --out /content/ava_sheet.jpg
from IPython.display import Image, display
display(Image('/content/ava_sheet.jpg'))
!python scripts/sync_check.py --pre /content/data/ava_proc/preprocessed.csv --syncnet third_party/syncnet_python
""")

md("""
## 16 · Movie data: all train, val and calib films (~3 min per film, about 2–3 hours)
Same as step 15 for the other films, saved to Drive after every film, so it resumes after a disconnect
(run START HERE, then this cell). Test films (T2) are cropped at the very end, after the freeze.
""")
code(r"""
import csv, subprocess
if not os.path.exists('/content/ava/ava_activespeaker_train_v1.0'):
    !mkdir -p /content/ava && cd /content/ava && wget -q -c https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_train_v1.0.tar.bz2 && wget -q -c https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_val_v1.0.tar.bz2 && tar -xjf ava_activespeaker_train_v1.0.tar.bz2 && tar -xjf ava_activespeaker_val_v1.0.tar.bz2
SPL = f'{PERSIST}/manifests/ava_splits.csv'
films = [r['unit'] for r in csv.DictReader(open(SPL)) if r['split'] in ('train', 'val', 'calib')]
for film in films:
    if os.path.exists(f'{PERSIST}/processed/ava_proc_parts/{film}.tar'):
        continue                           # finished and saved before: never written again
    !python scripts/prepare_ava.py --films={film} --labels /content/ava --splits {SPL} --out /content/data/ava_proc
    r = subprocess.run(['python', 'scripts/grid_parts.py', 'save', '--data', '/content/data', '--name', 'ava_proc',
                        '--key', 'group', f'--speaker={film}', '--dest', f'{PERSIST}/processed/ava_proc_parts'],
                       capture_output=True, text=True)
    print(r.stdout + r.stderr, flush=True)
    if r.returncode:
        raise SystemExit('Stopped: saving to Drive failed (see the message above).')
rows = [r for r in csv.DictReader(open('/content/data/ava_proc/preprocessed.csv')) if r['status'] == 'ok']
print({s: sum(r['split'] == s for r in rows) for s in ('train', 'val', 'calib')}, 'clips from', len({r['group'] for r in rows}), 'films')
!du -sh {PERSIST}/processed/ava_proc_parts
""")

md("""
## 16c · Sync check of EVERY film (~30 min, GPU). Run after step 16 (and again after 16b)
Checks 20 clips of each film with SyncNet. A film whose sound is delayed in the original movie (like
2fwni_Kjf2M in the pilot) is written to `manifests/ava_exclude.txt`, and training and evaluation leave
its clips out. Runs on the crops of whoever cropped them (Aya's are restored by START HERE).
""")
code(r"""
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
if not os.path.exists(PRE_AVA):
    raise SystemExit('No movie crops found: run step 16 first (or check the autosync_aya shortcut), then START HERE.')
!python scripts/sync_check.py --pre {PRE_AVA} --syncnet third_party/syncnet_python --per-film 20 --exclude-out {PERSIST}/manifests/ava_exclude.txt
""")

md("""
## 16b · MORE movie data (optional, after step 16): extra AVA films for training
More varied training data helps generalization most. AVA has 120 films with training labels; steps
15-16 use 50 of them. This cell crops up to `N_EXTRA` more of the unused ones, **as training data only**
(the Val, Calib and test films never change, so nothing leaks). Same safe saving: one checked file per
film. If Colab stops: START HERE, then this cell again. Start with N_EXTRA = 20 and raise it if time allows.
""")
code(r"""
import csv, random, subprocess
from pathlib import Path
N_EXTRA = 20
if not os.path.exists('/content/ava/ava_activespeaker_train_v1.0'):
    !mkdir -p /content/ava && cd /content/ava && wget -q -c https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_train_v1.0.tar.bz2 && wget -q -c https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_val_v1.0.tar.bz2 && tar -xjf ava_activespeaker_train_v1.0.tar.bz2 && tar -xjf ava_activespeaker_val_v1.0.tar.bz2
SPL = f'{PERSIST}/manifests/ava_splits.csv'
split_of = {r['unit']: r['split'] for r in csv.DictReader(open(SPL))}
train_label_films = sorted(p.name.split('-activespeaker')[0] for p in Path('/content/ava/ava_activespeaker_train_v1.0').rglob('*-activespeaker.csv'))
pool = [f for f in train_label_films if split_of.get(f) == 'unused']
extra = random.Random('ava-extra-0').sample(pool, min(N_EXTRA, len(pool)))     # fixed order: the same films every time
print(len(pool), 'unused films with training labels; cropping', len(extra))
for film in extra:
    if os.path.exists(f'{PERSIST}/processed/ava_proc_parts/{film}.tar'):
        continue
    !python scripts/prepare_ava.py --extra-train --films={film} --labels /content/ava --splits {SPL} --out /content/data/ava_proc
    r = subprocess.run(['python', 'scripts/grid_parts.py', 'save', '--data', '/content/data', '--name', 'ava_proc',
                        '--key', 'group', f'--speaker={film}', '--dest', f'{PERSIST}/processed/ava_proc_parts'],
                       capture_output=True, text=True)
    print(r.stdout + r.stderr, flush=True)
    if r.returncode:
        raise SystemExit('Stopped: saving to Drive failed (see the message above).')
rows = [r for r in csv.DictReader(open('/content/data/ava_proc/preprocessed.csv')) if r['status'] == 'ok']
print({s: sum(r['split'] == s for r in rows) for s in ('train', 'val', 'calib')}, 'clips from', len({r['group'] for r in rows}), 'films')
!du -sh {PERSIST}/processed/ava_proc_parts
""")

md("""
## 17 · EDA: look at the data before the model (~10 min, CPU is fine)
Exploratory data analysis for the report. It reads every cropped dataset that exists (GRID, Aya's GRID
speakers, AVA), the AVA labels and the Val evaluation file, and makes tables and figures: clips per
split and per speaker or film, why clips were dropped, clip lengths, face coverage, loudness, speech
share, a rough noise level, brightness, sharpness and mouth motion, AVA run lengths and face sizes,
the offsets used in the evaluation, and what C0 / C1 / C2 look and sound like. Test clips are only
counted, never opened. Results go to Drive: `autosync/eda` (EDA.md + PNG pictures). Run it again
whenever more data is cropped.
""")
code(r"""
import glob, os, re
PRE = [p for p in glob.glob('/content/data/*/preprocessed.csv')]
print('crops found:', PRE)
if not os.path.exists('/content/ava/ava_activespeaker_train_v1.0'):
    !mkdir -p /content/ava && cd /content/ava && wget -q -c https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_train_v1.0.tar.bz2 && wget -q -c https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_val_v1.0.tar.bz2 && tar -xjf ava_activespeaker_train_v1.0.tar.bz2 && tar -xjf ava_activespeaker_val_v1.0.tar.bz2
SPL = f'{PERSIST}/manifests/ava_splits.csv'
if not os.path.exists(SPL):
    !python scripts/make_splits.py --ava-train-labels /content/ava/ava_activespeaker_train_v1.0 --ava-val-labels /content/ava/ava_activespeaker_test_v1.0 --out /content/manifests_ava --seed 0 > /dev/null
    SPL = '/content/manifests_ava/ava_splits.csv'
VAL = f'{PERSIST}/eval/val_m1_grid_seed0_v3.csv'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs' if os.path.exists('/content/data/noise_small/musan') else ''
EVAL = f'--eval {VAL}' if os.path.exists(VAL) else ''
PRE_ARG = ('--pre ' + ' '.join(PRE) + ' --levels-demo') if PRE else ''
!python scripts/eda.py {PRE_ARG} --ava-labels /content/ava/ava_activespeaker_train_v1.0 /content/ava/ava_activespeaker_test_v1.0 --ava-splits {SPL} {EVAL} {NOISE} --out {PERSIST}/eda
from IPython.display import Image, Markdown, display
display(Markdown(re.sub(r'!\[.*?\]\(.*?\)', '', open(f'{PERSIST}/eda/EDA.md').read())))
for f in sorted(glob.glob(f'{PERSIST}/eda/fig_*.png')):
    display(Image(f))
""")

md("""
## 18 · Final tool: sync one video with its separate audio (~2 min per video, GPU)
This is the finished AutoSync (step 6 of the ML process: deployment). It finds **every face** in the
video, scores each face against the audio file on its own (so a listener or a second person does not
confuse it), and also compares the camera's own sound with the audio file when the video has sound.
It prints: match yes / no / unsure, the offset, the confidence and why. If it is sure, it writes the
synced video; if not, it says **MANUAL REVIEW**. No face and no camera sound also gives manual review.

How to use: in Google Drive, put **one video and one audio file** in `MyDrive/autosync/tool_in`
(any names; the newest of each is used). Run START HERE, then this cell.
Results go to `MyDrive/autosync/tool_out/<video name>/` (`synced.mp4` + `report.json`), and (19 Nov) two videos to
WATCH: `1_BEFORE_...mp4` (the audio file simply laid under the video) and `2_AFTER_...mp4` (the audio moved by the tool;
its best guess also when it asks for a manual review).
""")
code(r"""
import glob, os
IN = f'{PERSIST}/tool_in'
os.makedirs(IN, exist_ok=True)
VIDEO, AUDIO = '', ''      # leave empty: the newest video and the newest audio file in tool_in are used
# the newest trained head and its calibrator: all GRID speakers (step 19) once it exists, else the first model
TAG = next(t for t in ['m1_mixclean_seed0', 'm1_all_seed0', 'm1_grid_seed0'] if os.path.exists(f'{PERSIST}/eval/confidence_{t}.json') or t == 'm1_grid_seed0')   # (21 Nov) final model m1_mixclean_seed0 (TikTok A, 18b)
# (to try another model, e.g. after 19k: TAG = 'm1_mixclean_seed0')
CK = f'{PERSIST}/checkpoints/{TAG}/best.pt'
CONF = f'{PERSIST}/eval/confidence_{TAG}.json'
print('model:', TAG)
import json
if os.path.exists(CONF) and 'theta_nomatch' not in json.load(open(CONF)).get('m1', {}) and os.path.exists(f'{PERSIST}/eval/calib_{TAG}.csv'):
    # (14 Nov) add the "clearly no match" threshold, fitted on the same Calib file (a few seconds)
    !python scripts/fit_confidence.py --calib {PERSIST}/eval/calib_{TAG}.csv --out {CONF}
newest = lambda ext: sorted([f for f in glob.glob(f'{IN}/*') if f.lower().endswith(ext)], key=os.path.getmtime)
VIDEO = VIDEO or (newest(('.mp4', '.mov', '.avi', '.mkv', '.webm')) or [''])[-1]
AUDIO = AUDIO or (newest(('.wav', '.mp3', '.m4a', '.aac', '.flac', '.ogg')) or [''])[-1]
if not (VIDEO and AUDIO):
    raise SystemExit('Put one video and one audio file in Google Drive: MyDrive/autosync/tool_in. Then run this cell again.')
print('video:', VIDEO, '\naudio:', AUDIO)
OUTD = f'{PERSIST}/tool_out/' + os.path.splitext(os.path.basename(VIDEO))[0]
!python scripts/autosync_sync.py --video "{VIDEO}" --audio "{AUDIO}" --syncnet third_party/syncnet_python --ckpt {CK} --conf {CONF} --out "{OUTD}"
from IPython.display import Video, display
if os.path.exists(f'{OUTD}/synced.mp4') and os.path.getsize(f'{OUTD}/synced.mp4') < 50e6:
    display(Video(f'{OUTD}/synced.mp4', embed=True, width=480))
""")

md("""
## 18e · Your phone videos with a KNOWN delay, BEFORE and AFTER to watch (~2 min per video per model, GPU)
For every video in `MyDrive/autosync/tool_in` that has its own sound (your selfie, the podcast...), this cell
makes the "separate audio" itself: the video's own voice, **2.000 s late**. The tool must find **+2.000 s** using only
the faces (camera sound ignored). It also checks the video with its own sound **not** delayed (true answer 0):
if that comes out clearly off, the phone video itself is out of sync. Every finished model is tested, and each
again with the real-life "sure enough" lines when 19v made them (_rl).
To WATCH, in Drive: `tool_out/phone_tests/<video>/`: `AUDIO_given_true_+2.00s.wav`, and per model
`<model>/<case>/1_BEFORE_...mp4` (out of sync: you hear the words 2 s late) and `2_AFTER_...mp4` (what the tool did).
Files with `nosound` in the name (made on 14 Nov) are skipped. If Colab stops: START HERE, then this cell again.
""")
code(r"""
import glob, os, json, subprocess
IN, OUT = f'{PERSIST}/tool_in', f'{PERSIST}/tool_out/phone_tests'
SHIFT = 2.0                                   # seconds the separate audio starts late (the 14 Nov test used 2.0)
os.makedirs(IN, exist_ok=True)
TAGS = [t for t in ['m1_mixclean_seed0', 'm1_all_seed0', 'm1_wild_seed0', 'm1_wild400_seed0']
        if os.path.exists(f'{PERSIST}/eval/confidence_{t}.json') and os.path.exists(f'{PERSIST}/checkpoints/{t}/best.pt')]
RUNS = []
for TAG in TAGS:
    RUNS.append((TAG, TAG, f'{PERSIST}/eval/confidence_{TAG}.json'))
    if os.path.exists(f'{PERSIST}/eval/confidence_{TAG}_rl.json'):
        RUNS.append((TAG + '_rl', TAG, f'{PERSIST}/eval/confidence_{TAG}_rl.json'))
has_sound = lambda f: bool(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index',
                                           '-of', 'csv=p=0', f], capture_output=True, text=True).stdout.strip())
VIDS = sorted(f for f in glob.glob(f'{IN}/*') if f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv', '.webm'))
              and 'nosound' not in os.path.basename(f).lower())
VIDS = [v for v in VIDS if has_sound(v)]
print('models:', [r[0] for r in RUNS], '| videos with their own sound:', [os.path.basename(v) for v in VIDS])
if not VIDS:
    raise SystemExit('Put a phone video WITH its sound in Google Drive: MyDrive/autosync/tool_in. Then run this cell again.')
rows = []
for v in VIDS:
    name = os.path.splitext(os.path.basename(v))[0].replace(' ', '_')[:60]
    d = f'{OUT}/{name}'
    os.makedirs(d, exist_ok=True)
    wavs = {0.0: f'{d}/AUDIO_given_true_+0.00s_own_sound.wav', SHIFT: f'{d}/AUDIO_given_true_{SHIFT:+.2f}s.wav'}
    W0, WS, MS = wavs[0.0], wavs[SHIFT], int(SHIFT * 1000)
    if not os.path.exists(WS):
        !ffmpeg -y -v error -i "{v}" -vn -ac 1 -ar 16000 "{W0}"
        !ffmpeg -y -v error -i "{W0}" -af "adelay={MS}:all=1" "{WS}"
    for NAME, TAG, CONF in RUNS:
        for s_, wav in wavs.items():
            rd = f'{d}/{NAME}/true_{s_:+.2f}s'
            if not os.path.exists(f'{rd}/report.json'):
                print(f'== {name} | {NAME} | true {s_:+.2f} s', flush=True)
                !python scripts/autosync_sync.py --video "{v}" --audio "{wav}" --syncnet third_party/syncnet_python --ckpt {PERSIST}/checkpoints/{TAG}/best.pt --conf {CONF} --out "{rd}" --no-gcc
            if os.path.exists(f'{rd}/report.json'):
                r = json.load(open(f'{rd}/report.json'))
                rows.append((name, NAME, s_, r.get('offset_s'), r.get('status'), r.get('confidence')))
print('\n=== your phone videos (the tool found / true answer) ===')
print(f"{'video':28s} {'model':20s} {'true':>7s} {'found':>8s} {'error (frames)':>15s} {'decision':>9s} {'conf':>5s}")
for name, NAME, s_, f_, st, c in rows:
    err = '-' if f_ is None else f'{(f_ - s_) * 25:+.1f}'
    print(f"{name[:28]:28s} {NAME:20s} {s_:+7.2f} {('-' if f_ is None else f'{f_:+.3f}'):>8s} {err:>15s} {st:>9s} {(c or 0):5.2f}")
print('Error within +-1 frame = right. Watch the BEFORE / AFTER videos in Drive: tool_out/phone_tests/<video>/<model>/')
print('Send Claude a screenshot of the table above.')
""")

md("""
## 18f · Two-device test: phone films, laptop records the sound (~3 min per take per model, GPU)
The real use of AutoSync: the picture comes from one device, the sound from ANOTHER (other microphone, other start
time). How to record one take: start the laptop's sound recorder, then start the phone video (front camera, face
well lit), CLAP once where the phone can see and hear it, then talk 30-60 s; stop both. In Google Drive make
`MyDrive/autosync/two_device_in/take1` (then take2, take3) and put that take's phone video AND laptop sound file inside.
**The true answer** comes from the phone's own sound: comparing two recordings of the same sound (clap + voice)
is very exact (GCC-PHAT). Then the tool gets ONLY the picture + the laptop sound (camera sound ignored) and must find
the same delay from the lips. Results and BEFORE / AFTER videos: `tool_out/two_device/<take>/<model>/`.
Own faces: OK for the report and the demo.
""")
code(r"""
import glob, os, json
IN, OUT = f'{PERSIST}/two_device_in', f'{PERSIST}/tool_out/two_device'
os.makedirs(IN, exist_ok=True)
TAGS = [t for t in ['m1_mixclean_seed0', 'm1_all_seed0', 'm1_wild_seed0', 'm1_wild400_seed0']
        if os.path.exists(f'{PERSIST}/eval/confidence_{t}.json') and os.path.exists(f'{PERSIST}/checkpoints/{t}/best.pt')]
RUNS = []
for TAG in TAGS:
    RUNS.append((TAG, TAG, f'{PERSIST}/eval/confidence_{TAG}.json'))
    if os.path.exists(f'{PERSIST}/eval/confidence_{TAG}_rl.json'):
        RUNS.append((TAG + '_rl', TAG, f'{PERSIST}/eval/confidence_{TAG}_rl.json'))
VEXT, AEXT = ('.mp4', '.mov', '.avi', '.mkv', '.webm', '.3gp'), ('.wav', '.m4a', '.mp3', '.aac', '.flac', '.ogg', '.opus', '.wma')
takes = sorted(d for d in glob.glob(f'{IN}/*') if os.path.isdir(d))
print('models:', [r[0] for r in RUNS], '| takes:', [os.path.basename(t) for t in takes])
if not takes:
    raise SystemExit('Make MyDrive/autosync/two_device_in/take1 and put the phone video + the laptop sound file in it.')
rows = []
for t in takes:
    name = os.path.basename(t)
    vids = [f for f in sorted(glob.glob(f'{t}/*')) if f.lower().endswith(VEXT)]
    auds = [f for f in sorted(glob.glob(f'{t}/*')) if f.lower().endswith(AEXT)]
    if not (vids and auds):
        print(f'{name}: needs ONE video and ONE sound file, found {len(vids)} video(s), {len(auds)} sound file(s) -> skipped')
        continue
    V, A = vids[0], auds[0]
    for NAME, TAG, CONF in RUNS:
        CK = f'{PERSIST}/checkpoints/{TAG}/best.pt'
        ref, face = f'{OUT}/{name}/{NAME}/A_reference_with_phone_sound', f'{OUT}/{name}/{NAME}/B_face_only'
        if not os.path.exists(f'{ref}/report.json'):
            print(f'== {name} | {NAME} | reference (phone sound vs laptop sound)', flush=True)
            !python scripts/autosync_sync.py --video "{V}" --audio "{A}" --syncnet third_party/syncnet_python --ckpt {CK} --conf {CONF} --out "{ref}" --no-preview
        if not os.path.exists(f'{face}/report.json'):
            print(f'== {name} | {NAME} | face only (what we test)', flush=True)
            !python scripts/autosync_sync.py --video "{V}" --audio "{A}" --syncnet third_party/syncnet_python --ckpt {CK} --conf {CONF} --out "{face}" --no-gcc
        if os.path.exists(f'{ref}/report.json') and os.path.exists(f'{face}/report.json'):
            r, f_ = json.load(open(f'{ref}/report.json')), json.load(open(f'{face}/report.json'))
            g = r.get('gcc') or {}
            rows.append((name, NAME, g.get('tau_s'), g.get('psr'), bool(g.get('auto')), f_.get('offset_s'), f_.get('status'), f_.get('confidence')))
print('\n=== two-device takes (true delay from the phone sound vs the tool from the lips) ===')
print(f"{'take':8s} {'model':20s} {'true (s)':>9s} {'sure?':>6s} {'face (s)':>9s} {'error (frames)':>15s} {'decision':>9s} {'conf':>5s}")
for name, NAME, gt, psr, gok, fo, st, c in rows:
    err = '-' if (gt is None or fo is None) else f'{(fo - gt) * 25:+.1f}'
    print(f"{name:8s} {NAME:20s} {('-' if gt is None else f'{gt:+.3f}'):>9s} {('yes' if gok else 'NO'):>6s} "
          f"{('-' if fo is None else f'{fo:+.3f}'):>9s} {err:>15s} {st:>9s} {(c or 0):5.2f}")
print('sure? = the phone-sound reference is clear (if NO, the clap/voice was too quiet: that take cannot be scored).')
print('Error within +-1 frame = right. Videos: tool_out/two_device/<take>/<model>/B_face_only/. Send Claude a screenshot.')
""")

md("""
**18h-0 · Pick the two TikToks for 18h (1 min, no GPU).** Only once, after 18b. It lists the TikTok A clips with the
constant error 18b found on each (close to 0 = the clip's own sound is in sync with its lips, so it is a valid
reference). Type the number of a ONE-person clip near the top, then the number of a clip with TWO OR MORE people.
They are copied to `six_in` as `talk.mp4` and `group.mp4` (the first 20 s). Check them by eye in Drive if unsure.
""")
code(r"""
import csv, os, glob, shutil
import numpy as np
W = f'{PERSIST}/wild_out/m1_mixclean_seed0'
IN = f'{PERSIST}/six_in'
os.makedirs(IN, exist_ok=True)
if not os.path.exists(f'{W}/wild_results.csv'):
    raise SystemExit('Run 18b first.')
rows = [r for r in csv.DictReader(open(f'{W}/wild_results.csv')) if r['case'] != 'mismatch' and r['err'] != '']
med = {v: float(np.median([float(r['err']) for r in rows if r['video'] == v])) for v in sorted({r['video'] for r in rows})}
order = sorted(med, key=lambda v: abs(med[v]))
for i, v in enumerate(order, 1):
    print(f'{i}. {v}   constant error {med[v]:+.1f} frames')
t = int(input('Number of a ONE-person clip near the top: '))
g = int(input('Number of a clip with TWO OR MORE people: '))
for n, name in [(t, 'talk'), (g, 'group')]:
    for old in glob.glob(f'{IN}/{name}.*'):
        os.remove(old)
    shutil.copy(f'{W}/{order[n - 1]}/clip.mp4', f'{IN}/{name}.mp4')
    print(name, '<-', order[n - 1])
print('Done. Now run 18h.')
""")

md("""
## 18h · The 6 cases (professor, 20 Nov) (~20-25 min, GPU)
Shows the 6 cases working from **two TikTok videos** (21 Nov: no own recordings). In Google Drive make
`MyDrive/autosync/six_in` and put in it: `talk.mp4` = a TikTok of ONE person talking, and `group.mp4` = a TikTok with
TWO OR MORE people (podcast / interview). Both with their own real voice (no music, dubbing or lip-sync trends).
The script makes the "separate audio file" from each video's own sound: moved by a known amount (talk +0.8 s, group
+0.5 s) and changed to sound like a second microphone. So every right answer is known exactly. Then it makes the
6 cases (removes the sound, swaps in the wrong audio, moves the audio 1.0 s later and 0.6 s earlier), runs the tool on
each and prints a table: expected answer, the tool's answer, PASS / FAIL. The web page (step 25, tab "Saved results")
shows the same table with every case's videos. (If `talk_laptop.*` and `group_laptop.*` are also in six_in, they are
used as real second-device recordings instead.)
""")
code(r"""
import glob, os, json
IN = f'{PERSIST}/six_in'
os.makedirs(IN, exist_ok=True)
TAG = 'm1_mixclean_seed0'                     # (21 Nov) the final model, chosen on TikTok A (18b)
ENH = 'none'                                  # (22 Nov) 'dfn' = with the sound cleaner (20e; needs 20e-A first)
if os.path.exists(f'{PERSIST}/FREEZE.json'):
    _fz = json.load(open(f'{PERSIST}/FREEZE.json'))
    TAG, ENH = _fz.get('model_tag', TAG), _fz.get('enhance', ENH)
CK = f'{PERSIST}/checkpoints/{TAG}/best.pt'
CONF = f'{PERSIST}/eval/confidence_{TAG}.json'   # (21 Nov) the original thresholds: the _rl ones never auto-sync (19v)
if ENH != 'none':
    CONF = f'{PERSIST}/eval/confidence_{TAG}_enh-{ENH}.json'      # the lines fitted WITH the cleaner (20e-A)
if os.path.exists(f'{PERSIST}/FREEZE.json') and json.load(open(f'{PERSIST}/FREEZE.json')).get('conf_file'):
    CONF = f"{PERSIST}/eval/{json.load(open(f'{PERSIST}/FREEZE.json'))['conf_file']}"   # (23 Nov) e.g. the 20h lines
if ENH != 'none':
    !pip install -q nara_wpe loguru appdirs icecream dfnstream-py > /tmp/enh_pip.log 2>&1      # the sound cleaner (as in 20e-1)
def one(prefix):
    f = sorted(x for x in glob.glob(f'{IN}/{prefix}.*'))
    return f[0] if f else None
F = {k: one(k) for k in ['talk', 'group', 'talk_laptop', 'group_laptop', 'no_face']}
print('model:', TAG, '| sound cleaner:', ENH, '| calibrator:', os.path.basename(CONF))
_c = json.load(open(CONF))
_m = _c['m1']
print(f"thresholds: auto if confidence >= {_m['theta']:.3f} and match >= {_m['theta_match']:.3f} | "
      f"no match if match < {(_m.get('theta_nomatch') or _m['theta_match']):.3f} | "
      f"sound-to-sound auto if >= {_c.get('gcc_phat', {}).get('theta', float('nan')):.3f}")
for k, v in F.items():
    print(f'  {k:13s}', os.path.basename(v) if v else ('MISSING' if k in ('talk', 'group') else '(not given)'))
if not (F['talk'] and F['group']):
    raise SystemExit('Put talk.mp4 (one person) and group.mp4 (two or more people) in MyDrive/autosync/six_in.')
OUT = f'{PERSIST}/tool_out/six_cases/{TAG}' + ('' if ENH == 'none' else f'_enh-{ENH}')
TV, GV = F['talk'], F['group']
EXTRA = ''
if F['talk_laptop'] and F['group_laptop']:
    EXTRA = '--talk-audio "%s" --group-audio "%s"' % (F['talk_laptop'], F['group_laptop'])
if F['no_face']:
    EXTRA += ' --no-face "%s"' % F['no_face']
!python scripts/demo_six_cases.py --talk "{TV}" --group "{GV}" {EXTRA} --syncnet third_party/syncnet_python --ckpt {CK} --conf {CONF} --out "{OUT}" --enhance {ENH}
print('\nTable saved as', f'{OUT}/six_cases.md', '. It is also on the web page (step 25, Saved results). Send Claude a screenshot.')
""")

md("""
## 18g · Speed test: how long the tool takes and how much memory it needs (~15 min, GPU runtime)
Runs the tool on the first 20 s of your phone video in tool_in, once on the GPU and once on the CPU only (like a
laptop without a graphics card). Prints seconds, "times real time" and the peak memory (RAM). For the report.
""")
code(r"""
import glob, os, json, subprocess, shutil
TAG = 'm1_mixclean_seed0'                     # (21 Nov) the final model, chosen on TikTok A (18b)
CK, CONF = f'{PERSIST}/checkpoints/{TAG}/best.pt', f'{PERSIST}/eval/confidence_{TAG}.json'
SP = '/content/speed'
os.makedirs(SP, exist_ok=True)
has_sound = lambda f: bool(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index',
                                           '-of', 'csv=p=0', f], capture_output=True, text=True).stdout.strip())
V = [f for f in sorted(glob.glob(f'{PERSIST}/tool_in/*')) if f.lower().endswith(('.mp4', '.mov')) and 'nosound' not in f.lower() and has_sound(f)]
if not V:
    raise SystemExit('Put a phone video WITH its sound in MyDrive/autosync/tool_in (18e uses the same).')
!ffmpeg -y -v error -i "{V[0]}" -t 20 -c:v libx264 -preset veryfast -crf 18 -c:a aac {SP}/clip20.mp4
!ffmpeg -y -v error -i {SP}/clip20.mp4 -vn -ac 1 -ar 16000 -af "adelay=2000:all=1" {SP}/audio_late2s.wav
open(f'{SP}/timeit.py', 'w').write('import json, resource, subprocess, sys, time\n'
    't = time.time(); r = subprocess.run(sys.argv[1:]); dt = time.time() - t\n'
    'print("TIMEIT", json.dumps({"sec": round(dt, 1), "peak_ram_mb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024), "ok": r.returncode == 0}))\n')
# CPU copy of SyncNet's face pipeline: its face detector is hard-wired to the GPU
if not os.path.exists(f'{SP}/sn_cpu'):
    shutil.copytree('third_party/syncnet_python', f'{SP}/sn_cpu', symlinks=True)
    for f in glob.glob(f'{SP}/sn_cpu/**/*.py', recursive=True):
        t = open(f).read()
        if "device='cuda'" in t or 'device="cuda"' in t:
            open(f, 'w').write(t.replace("device='cuda'", "device='cpu'").replace('device="cuda"', 'device="cpu"'))
res = {}
for dev, sn, env in [('GPU (T4)', 'third_party/syncnet_python', {}), ('CPU only', f'{SP}/sn_cpu', {'CUDA_VISIBLE_DEVICES': ''})]:
    print(f'== {dev}', flush=True)
    p = subprocess.run(['python', f'{SP}/timeit.py', 'python', 'scripts/autosync_sync.py', '--video', f'{SP}/clip20.mp4',
                        '--audio', f'{SP}/audio_late2s.wav', '--syncnet', sn, '--ckpt', CK, '--conf', CONF,
                        '--out', f'{SP}/out_{dev[:3]}', '--no-gcc', '--no-preview'],
                       capture_output=True, text=True, env={**os.environ, **env})
    line = [l for l in p.stdout.splitlines() if l.startswith('TIMEIT')]
    res[dev] = json.loads(line[-1][7:]) if line else {'ok': False}
    off = json.load(open(f'{SP}/out_{dev[:3]}/report.json')).get('offset_s') if os.path.exists(f'{SP}/out_{dev[:3]}/report.json') else None
    res[dev]['offset'] = off
    if not res[dev].get('ok'):
        print(p.stdout[-1500:], p.stderr[-1500:])
print('\n=== speed of the tool on a 20 s phone video ===')
print(f"{'device':10s} {'seconds':>8s} {'x real time':>12s} {'peak RAM (MB)':>14s} {'answer (true +2.0 s)':>22s}")
for dev, r in res.items():
    if r.get('ok'):
        print(f"{dev:10s} {r['sec']:8.1f} {r['sec'] / 20:12.2f} {r['peak_ram_mb']:14d} {(r['offset'] or 0):+22.3f}")
    else:
        print(f'{dev:10s} failed (see the text above)')
print('x real time below 1 = faster than the video plays. Send Claude a screenshot.')
""")

md("""
## 18b · In-the-wild test on downloaded clips (podcasts, TikTok…) (~1.5–2 h per model, GPU)
We don't know the true offset of a downloaded clip, so we make it ourselves: the clip's own sound is shifted
by known amounts (-1.0, 0, +0.6, +1.8 s) and given to the tool as the "separate audio"; the camera sound is
ignored, so only the face model is tested. Each clip also gets ANOTHER clip's sound: the right answer is
"no match" (or review). Put the 10 TikTok group A clips in `MyDrive/autosync/wild_in`.
It tests EVERY finished model (GRID-only, clean movies 19k, real-life 19m), and each again with the real-life
"sure enough" lines when 19v made them (name ending in _rl), one after the other; models already
tested are skipped, so after a new model just run it again. If Colab stops, run it again: it continues.
Results: `MyDrive/autosync/wild_out/<model>/wild_results.csv` and `wild_summary.json`.
""")
code(r"""
import glob, os, json
WIN, WOUT = f'{PERSIST}/wild_in', f'{PERSIST}/wild_out'
os.makedirs(WIN, exist_ok=True)
TAGS = [t for t in ['m1_all_seed0', 'm1_mixclean_seed0', 'm1_wild_seed0', 'm1_wild400_seed0']
        if os.path.exists(f'{PERSIST}/eval/confidence_{t}.json') and os.path.exists(f'{PERSIST}/checkpoints/{t}/best.pt')]
VIDS = sorted(f for f in glob.glob(f'{WIN}/*') if f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv', '.webm')))
print('models:', TAGS, '| clips:', len(VIDS))
if len(VIDS) < 2:
    raise SystemExit('Put the TikTok group A clips (at least 2, 10 is best) in Google Drive: MyDrive/autosync/wild_in. Then run this cell again.')
vids = ' '.join(f'"{v}"' for v in VIDS)
RUNS = []                                              # (name, model, confidence file); (18 Nov) + real-life lines (19v)
for TAG in TAGS:
    CONF = f'{PERSIST}/eval/confidence_{TAG}.json'
    if 'theta_nomatch' not in json.load(open(CONF)).get('m1', {}) and os.path.exists(f'{PERSIST}/eval/calib_{TAG}.csv'):
        !python scripts/fit_confidence.py --calib {PERSIST}/eval/calib_{TAG}.csv --out {CONF}
    RUNS.append((TAG, TAG, CONF))
    if os.path.exists(f'{PERSIST}/eval/confidence_{TAG}_rl.json'):
        RUNS.append((TAG + '_rl', TAG, f'{PERSIST}/eval/confidence_{TAG}_rl.json'))
for NAME, TAG, CONF in RUNS:
    print(f'===== {NAME} =====')
    !python scripts/wild_test.py --videos {vids} --syncnet third_party/syncnet_python \
        --ckpt {PERSIST}/checkpoints/{TAG}/best.pt --conf {CONF} --out {WOUT}/{NAME} --max-seconds 20
print('\n=== TikTok group A, every model ===')
print(f"{'model':22s} {'within 1 frame':>15s} {'(relative)':>11s} {'auto-synced':>12s} {'wrong sound not synced':>23s}")
fmt = lambda x: f'{x:.2f}' if x is not None else '-'
for TAG, _, _ in RUNS:
    f = f'{WOUT}/{TAG}/wild_summary.json'
    if os.path.exists(f):
        s_ = json.load(open(f))
        print(f"{TAG:22s} {fmt(s_['within_1f']):>15s} {fmt(s_['within_1f_rel']):>11s} {fmt(s_['auto']):>12s} {fmt(s_['mismatch_not_auto']):>23s}")
print('Send Claude a screenshot of the table and the summary above.')
""")

md("""
**18c · Does watching a LONGER piece of each video help? (~50 min, GPU, no training).** After 18b. The tool
looks at the first 20 s of each clip (18b). This runs the same test on the first 5 clips with 30 s instead, and
shows both side by side for those 5 clips. More seconds = more lip movements to compare, so the guess should be
surer; if 30 s is clearly better, the tool will use 30 s. The rule for "sure enough to sync by itself" is NOT
changed. Clips shorter than 30 s simply use all they have. If Colab stops: START HERE, then this cell again.
""")
code(r"""
import csv, glob, json, os
WIN, WOUT = f'{PERSIST}/wild_in', f'{PERSIST}/wild_out'
TAG = 'm1_mixclean_seed0'
CONF = f'{PERSIST}/eval/confidence_{TAG}.json'
VIDS = sorted(f for f in glob.glob(f'{WIN}/*') if f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv', '.webm')))[:5]
if not os.path.exists(f'{WOUT}/{TAG}/wild_results.csv'):
    raise SystemExit('Run 18b first (it is the 20-second version).')
vids = ' '.join(f'"{v}"' for v in VIDS)
!python scripts/wild_test.py --videos {vids} --syncnet third_party/syncnet_python \
    --ckpt {PERSIST}/checkpoints/{TAG}/best.pt --conf {CONF} --out {WOUT}/{TAG}_s30 --max-seconds 30
names = {f"{os.path.splitext(os.path.basename(v))[0].replace(' ', '_')[:60]}" for v in VIDS}
print('\n=== the same 5 clips: 20 s vs 30 s ===')
print(f"{'seconds':>8s} {'within 1 frame':>15s} {'auto-synced':>12s} {'wrong sound not synced':>23s}")
for sec, d in [(20, f'{WOUT}/{TAG}'), (30, f'{WOUT}/{TAG}_s30')]:
    rows = [r for r in csv.DictReader(open(f'{d}/wild_results.csv')) if r['video'] in names]
    sh = [r for r in rows if r['case'] != 'mismatch' and r['err'] != '']
    mm = [r for r in rows if r['case'] == 'mismatch']
    w1 = sum(abs(float(r['err'])) <= 1 for r in sh) / max(1, len(sh))
    au = sum(r['status'] == 'auto' for r in sh) / max(1, len(sh))
    mn = sum(r['status'] != 'auto' for r in mm) / max(1, len(mm))
    print(f"{sec:>8d} {w1:>15.2f} {au:>12.2f} {mn:>23.2f}")
print('Send Claude a screenshot of this table.')
""")

md("""
**18d · Watch it yourself: before / after videos (~2 min per model, no GPU needed).** After 18b. For 5 TikTok clips it makes
small files in Drive (autosync/wild_out/<model>/videos/<clip>/), numbered in watching order: 0 = the original clip;
1 = the separate AUDIO file we gave the tool, named with the true answer (e.g. true_+1.80s, or other_video);
2 = BEFORE: the clip with that audio (out of sync on purpose, or a wrong sound); 3 = AFTER: the same audio moved
by the tool's answer, named with what the tool found and decided (e.g. tool_found_+1.76s_auto). Watch them in Google Drive and compare the lips: this is where you SEE the strengths and weaknesses.
After a new model: run 18b again, then this cell again (nothing to change).
These clips show other people's faces: for us only, not for the report or slides.
""")
code(r"""
WOUT = f'{PERSIST}/wild_out'
for TAG in [t + rl for t in ['m1_all_seed0', 'm1_mixclean_seed0', 'm1_wild_seed0', 'm1_wild400_seed0'] for rl in ('', '_rl')]:   # every run 18b made
    if os.path.exists(f'{WOUT}/{TAG}/wild_results.csv'):
        print(f'===== model {TAG} =====')
        !python scripts/show_cases.py --run {WOUT}/{TAG} --clips 5 --cases shift+1.8,mismatch
print('Open Google Drive -> autosync -> wild_out -> <model> -> videos, and watch the clips. Send Claude what you notice.')
""")

md("""
## 19 · Train again on ALL GRID speakers (ML steps 4 + 5), GPU
The first model (step 9) saw 5 train speakers. Now all 17 train speakers are cropped (yours in
`grid_proc`, Aya's in `grid_proc_aya`; a speaker cropped by both counts once). Run the 4 cells in order.
Each one continues where it stopped if Colab disconnects: run START HERE, then the same cell again.

**19a · Embeddings for every clip (~4–6 h, GPU).** The ~1,450 clips cached in step 8 are reused. Each new
clip is saved to Drive (about 1.7 MB each, ~6 GB more for train), so check that Drive has room.
""")
code(r"""
import os, shutil
PRE_GRID = [p for p in ['/content/data/grid_proc/preprocessed.csv', '/content/data/grid_proc_aya/preprocessed.csv'] if os.path.exists(p)]
print('crops used:', PRE_GRID)
if not os.path.exists('/content/autosync/src/autosync/data/rows.py'):
    raise SystemExit('Old code: upload the newest autosync_code.zip to MyDrive/autosync, run START HERE, then this cell.')
if len(PRE_GRID) < 2:
    raise SystemExit("Aya's crops are missing: check the shortcut MyDrive/autosync_aya, then run START HERE again.")
free = shutil.disk_usage('/content/drive/MyDrive').free / 1e9
print(f'Google Drive free space: about {free:.1f} GB (about 7 GB is needed the first time)')
if free < 7 and not os.path.exists(f'{PERSIST}/cache/train_all_started'):
    raise SystemExit('AutoSync needs about 7 GB free on Google Drive for this step. Empty the Trash, or delete MyDrive/autosync/processed/packed_grid.tar (not needed any more), then run this cell again.')
open(f'{PERSIST}/cache/train_all_started', 'w').close()     # later runs need less room: the check above is only for the first run
for split in ['train', 'val']:
    !python scripts/cache_embeddings.py --pre {' '.join(PRE_GRID)} --split {split} \
        --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
        --out {PERSIST}/cache/{split} --packed /content/packed_all/{split} --per-speaker 300 --seed 0
!du -sh /content/packed_all/* {PERSIST}/cache/*
""")
md("""
**19b · Train the head on all speakers (~1 h, GPU).** Same model, same settings as step 9: only the data
grows. Saves to `checkpoints/m1_all_seed0`. (After a disconnect, run 19a again first: it skips the
embedding and only re-packs, a few minutes.)
""")
code(r"""
RUN = f'{PERSIST}/checkpoints/m1_all_seed0'
!python scripts/train_head.py --train /content/packed_all/train --val /content/packed_all/val --out {RUN} --seed 0
import pandas as pd
c = pd.read_csv(f'{RUN}/curves.csv')
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
c.plot(x='epoch', y=['train_loss', 'val_loss'], ax=ax[0]); ax[0].set_title('loss')
c.plot(x='epoch', y=['train_acc1f', 'val_sel_acc1f_vid', 'val_C0_acc1f', 'val_C1_acc1f', 'val_C2_acc1f'], ax=ax[1])
ax[1].set_title('Acc@1f'); plt.show()
print('train-val gap (points):', round(100 * (c.train_acc1f.iloc[-1] - c.val_sel_acc1f_vid.iloc[-1]), 1))
""")
md("""
**19c · Calibration on all 5 Calib speakers (~1–2 h, GPU).** Fits the confidence and the
"sync / review / no match" thresholds of the new model on Calib only.
""")
code(r"""
EV = f'{PERSIST}/eval'
RUN = f'{PERSIST}/checkpoints/m1_all_seed0'
!python scripts/evaluate.py --pre {' '.join(PRE_GRID)} --split calib --ckpt {RUN}/best.pt \
    --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
    --out {EV}/calib_m1_all_seed0.csv --per-speaker 100
!python scripts/fit_confidence.py --calib {EV}/calib_m1_all_seed0.csv --out {EV}/confidence_m1_all_seed0.json
""")
md("""
**19d · Val: old model (5 speakers) vs new model (17 speakers) on the same 3 Val speakers (~2 h, GPU).**
This is the "does more varied data help?" result for the report. Both are compared with SyncNet alone,
GCC-PHAT and chance.
""")
code(r"""
EV = f'{PERSIST}/eval'
for tag in ['m1_all_seed0', 'm1_grid_seed0']:
    !python scripts/evaluate.py --pre {' '.join(PRE_GRID)} --split val --ckpt {PERSIST}/checkpoints/{tag}/best.pt \
        --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
        --out {EV}/val3_{tag}.csv --per-speaker 100
!python scripts/report.py --pred {EV}/val3_m1_all_seed0.csv --conf {EV}/confidence_m1_all_seed0.json --out {EV}/val3_m1_all_seed0_report
!python scripts/report.py --pred {EV}/val3_m1_grid_seed0.csv --conf {EV}/confidence_m1_grid_seed0.json --out {EV}/val3_m1_grid_seed0_report
import json
for tag in ['m1_grid_seed0', 'm1_all_seed0']:
    rep = json.load(open(f'{EV}/val3_{tag}_report.json'))
    print(tag, {cell: round(v['m1']['acc1f'], 3) for cell, v in rep['cells'].items()})
""")

md("""
**19e · Proof that the augmentation helps (ablation, ~3 h, GPU).** Same data, same model, but trained
WITHOUT the strong random changes (lighting, blur, low quality video, codecs, microphone effects): only
version 0 of each level. Then scored on the same Val as 19d. If 19d's model beats this one, especially on
C1/C2, the report can show that the augmentation is what makes AutoSync generalize. (Needs 19a's packed
data: after a disconnect run 19a first.)
""")
code(r"""
EV = f'{PERSIST}/eval'
RUN = f'{PERSIST}/checkpoints/m1_all_seed0_noaug'
!python scripts/train_head.py --train /content/packed_all/train --val /content/packed_all/val --out {RUN} --seed 0 --no-strong-aug
!python scripts/evaluate.py --pre {' '.join(PRE_GRID)} --split val --ckpt {RUN}/best.pt \
    --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
    --out {EV}/val3_m1_all_seed0_noaug.csv --per-speaker 100
!python scripts/report.py --pred {EV}/val3_m1_all_seed0_noaug.csv --out {EV}/val3_m1_all_seed0_noaug_report
import json
for tag in ['m1_all_seed0', 'm1_all_seed0_noaug']:
    rep = json.load(open(f'{EV}/val3_{tag}_report.json'))
    print(tag, {cell: round(v['m1']['acc1f'], 3) for cell, v in rep['cells'].items()})
""")

md("""
**19f · GRID + movies (AVA): the main generalization result (~6–8 h, GPU).** Same model and settings, trained
on GRID **and** the movie clips (films with a delayed sound left out, step 16c). Then both models are scored
separately on the GRID Val speakers and on the AVA Val films: does adding movies help on movies without
hurting GRID? Also fits its own calibration. Needs about 5 GB free on Drive.
""")
code(r"""
import json, shutil
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
EX = f'{PERSIST}/manifests/ava_exclude.txt'
EV = f'{PERSIST}/eval'
if not os.path.exists(PRE_AVA) or not os.path.exists(EX):
    raise SystemExit('Run step 16 (movie crops) and 16c (sync check) first.')
free = shutil.disk_usage('/content/drive/MyDrive').free / 1e9
print(f'Google Drive free space: about {free:.1f} GB (about 5 GB is needed the first time)')
if free < 5 and not os.path.exists(f'{PERSIST}/cache/mix_started'):
    raise SystemExit('Not enough room on Google Drive for the movie embeddings (about 5 GB). Free space or add storage, then run this cell again.')
open(f'{PERSIST}/cache/mix_started', 'w').close()
for split in ['train', 'val']:
    !python scripts/cache_embeddings.py --pre {' '.join(PRE_GRID)} {PRE_AVA} --exclude {EX} --split {split} \
        --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
        --out {PERSIST}/cache/{split} --packed /content/packed_mix/{split} --per-speaker 300 --seed 0
RUN = f'{PERSIST}/checkpoints/m1_mix_seed0'
!python scripts/train_head.py --train /content/packed_mix/train --val /content/packed_mix/val --out {RUN} --seed 0
!python scripts/evaluate.py --pre {' '.join(PRE_GRID)} {PRE_AVA} --exclude {EX} --split calib --ckpt {RUN}/best.pt \
    --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
    --out {EV}/calib_m1_mix_seed0.csv --per-speaker 100
!python scripts/fit_confidence.py --calib {EV}/calib_m1_mix_seed0.csv --out {EV}/confidence_m1_mix_seed0.json
for tag in ['m1_mix_seed0', 'm1_all_seed0', 'm1_all_seed0_noaug']:      # noaug: does augmentation help on movies? (19e)
    if not os.path.exists(f'{PERSIST}/checkpoints/{tag}/best.pt'):
        continue
    for name, pre in [('grid', ' '.join(PRE_GRID)), ('ava', PRE_AVA)]:
        !python scripts/evaluate.py --pre {pre} --exclude {EX} --split val --ckpt {PERSIST}/checkpoints/{tag}/best.pt \
            --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
            --out {EV}/val_{name}_{tag}.csv --per-speaker 100
        CONF = f'--conf {EV}/confidence_{tag}.json' if os.path.exists(f'{EV}/confidence_{tag}.json') else ''
        !python scripts/report.py --pred {EV}/val_{name}_{tag}.csv {CONF} --out {EV}/val_{name}_{tag}_report
        rep = json.load(open(f'{EV}/val_{name}_{tag}_report.json'))
        print(tag, 'on', name, {cell: round(v['m1']['acc1f'], 3) for cell, v in rep['cells'].items()})
""")

md("""
**19f-finish · Only the scoring part of 19f (~3 h, GPU).** Use this if 19f stopped AFTER the training
(you saw the epoch lines): it skips the embeddings and the training and continues the Calib and Val scoring
where it stopped. Needs START HERE first.
""")
code(r"""
import json, os
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
EX = f'{PERSIST}/manifests/ava_exclude.txt'
EV = f'{PERSIST}/eval'
RUN = f'{PERSIST}/checkpoints/m1_mix_seed0'
if not os.path.exists(f'{RUN}/best.pt'):
    raise SystemExit('No trained GRID + movies model yet: run 19f first.')
!python scripts/evaluate.py --pre {' '.join(PRE_GRID)} {PRE_AVA} --exclude {EX} --split calib --ckpt {RUN}/best.pt \
    --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
    --out {EV}/calib_m1_mix_seed0.csv --per-speaker 100
!python scripts/fit_confidence.py --calib {EV}/calib_m1_mix_seed0.csv --out {EV}/confidence_m1_mix_seed0.json
for tag in ['m1_mix_seed0', 'm1_all_seed0', 'm1_all_seed0_noaug']:
    if not os.path.exists(f'{PERSIST}/checkpoints/{tag}/best.pt'):
        continue
    for name, pre in [('grid', ' '.join(PRE_GRID)), ('ava', PRE_AVA)]:
        !python scripts/evaluate.py --pre {pre} --exclude {EX} --split val --ckpt {PERSIST}/checkpoints/{tag}/best.pt \
            --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
            --out {EV}/val_{name}_{tag}.csv --per-speaker 100
        CONF = f'--conf {EV}/confidence_{tag}.json' if os.path.exists(f'{EV}/confidence_{tag}.json') else ''
        !python scripts/report.py --pred {EV}/val_{name}_{tag}.csv {CONF} --out {EV}/val_{name}_{tag}_report
        rep = json.load(open(f'{EV}/val_{name}_{tag}_report.json'))
        print(tag, 'on', name, {cell: round(v['m1']['acc1f'], 3) for cell, v in rep['cells'].items()})
""")

md("""
**19j · Clean the movie clips, one by one (~40 min, GPU).** 19f showed that adding movies did not help and that
every method gets only about half of the movie clips right, even on clean sound. Step 16c already showed why:
most movie clips have no clear lip-sync signal (off-screen voice, side face, the labelled face is not the one
talking). This cell checks EVERY movie clip with SyncNet on its own sound and keeps only clips with a clear,
in-sync face (how the big lip-reading datasets were cleaned). It writes `manifests/ava_exclude_clean.txt`, then
re-scores the 19f Val results on the clean movie clips only (seconds, no new run). If Colab stops: START HERE,
then this cell again (it continues).
""")
code(r"""
import csv, json, os
from pathlib import Path
def read_exclude(path):     # (same as autosync.data.rows; importing the package inside the notebook clashes with the folder name)
    return {ln.split('#')[0].strip() for ln in Path(path).read_text().splitlines() if ln.split('#')[0].strip()} if os.path.exists(path) else set()
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
EX = f'{PERSIST}/manifests/ava_exclude.txt'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
EV = f'{PERSIST}/eval'
!python scripts/clip_sync.py --pre {PRE_AVA} --exclude {EX} --syncnet third_party/syncnet_python \
    --out-csv {PERSIST}/manifests/ava_clip_sync.csv --clean-exclude-out {EXC}
bad = read_exclude(EXC)
CELLS = ['CAM_C0', 'CAM_C1', 'CAM_C2', 'VID_C0', 'VID_C1', 'VID_C2']
print('\n=== 19f Val on movies: ALL clips vs CLEAN clips only (Acc@1f) ===')
print(f"{'model':28s}" + ''.join(f'{c:>9s}' for c in CELLS))
for tag in ['m1_mix_seed0', 'm1_all_seed0', 'm1_all_seed0_noaug']:
    src = f'{EV}/val_ava_{tag}.csv'
    if not os.path.exists(src):
        continue
    rows = list(csv.DictReader(open(src)))
    keep = [r for r in rows if r['clip'] not in bad and r['audio_clip'] not in bad]
    dst = f'{EV}/val_avaclean_{tag}.csv'
    with open(dst, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(keep)
    CONF = f'--conf {EV}/confidence_{tag}.json' if os.path.exists(f'{EV}/confidence_{tag}.json') else ''
    !python scripts/report.py --pred {dst} {CONF} --out {EV}/val_avaclean_{tag}_report > /dev/null
    for name, f in [('all', f'{EV}/val_ava_{tag}_report.json'), ('clean', f'{EV}/val_avaclean_{tag}_report.json')]:
        r = json.load(open(f))['cells']
        print(f'{tag + " " + name:28s}' + ''.join(f"{r[c]['m1']['acc1f']:9.3f}" if c in r else '        -' for c in CELLS))
        if tag == 'm1_all_seed0':
            print(f'{"  SyncNet alone " + name:28s}' + ''.join(f"{r[c]['syncnet_b']['acc1f']:9.3f}" if c in r else '        -' for c in CELLS))
    n = sum(int(r['is_match']) for r in keep if r['level'] == 'C0' and r['mode'] == 'VID')
print('clean movie Val clips:', n, '| Send Claude a screenshot of everything above.')
""")

md("""
**19k · Train again on GRID + CLEAN movie clips (~4–5 h, GPU, overnight).** Same model and settings as 19f, but
the noisy movie clips are left out of training, calibration and Val. The embeddings are already saved on Drive,
so nothing new is embedded (it only re-packs). Then it scores the new model AND the GRID-only model on GRID Val
and on the clean movie Val, so the comparison is fair. Run after 19j. If Colab stops: START HERE, then this cell
again (each part continues where it stopped).
""")
code(r"""
import json, os
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
EV = f'{PERSIST}/eval'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
if not os.path.exists(EXC):
    raise SystemExit('Run 19j first.')
for split in ['train', 'val']:
    !python scripts/cache_embeddings.py --pre {' '.join(PRE_GRID)} {PRE_AVA} --exclude {EXC} --split {split} \
        --syncnet third_party/syncnet_python {NOISE} --out {PERSIST}/cache/{split} --packed /content/packed_mixclean/{split} --per-speaker 300 --seed 0
RUN = f'{PERSIST}/checkpoints/m1_mixclean_seed0'
if not os.path.exists(f'{RUN}/best.pt') or not os.path.exists(f'{EV}/calib_m1_mixclean_seed0.csv'):
    !python scripts/train_head.py --train /content/packed_mixclean/train --val /content/packed_mixclean/val --out {RUN} --seed 0
!python scripts/evaluate.py --pre {' '.join(PRE_GRID)} {PRE_AVA} --exclude {EXC} --split calib --ckpt {RUN}/best.pt \
    --syncnet third_party/syncnet_python {NOISE} --out {EV}/calib_m1_mixclean_seed0.csv --per-speaker 100
!python scripts/fit_confidence.py --calib {EV}/calib_m1_mixclean_seed0.csv --out {EV}/confidence_m1_mixclean_seed0.json
CELLS = ['CAM_C0', 'CAM_C1', 'CAM_C2', 'VID_C0', 'VID_C1', 'VID_C2']
for tag in ['m1_mixclean_seed0', 'm1_all_seed0']:
    for name, pre in [('grid', ' '.join(PRE_GRID)), ('avaclean2', PRE_AVA)]:
        out = f'{EV}/val_{name}_{tag}'
        if name == 'grid' and tag == 'm1_all_seed0':
            continue                                   # already scored in 19f (val_grid_m1_all_seed0)
        !python scripts/evaluate.py --pre {pre} --exclude {EXC} --split val --ckpt {PERSIST}/checkpoints/{tag}/best.pt \
            --syncnet third_party/syncnet_python {NOISE} --out {out}.csv --per-speaker 100
        CONF = f'--conf {EV}/confidence_{tag}.json' if os.path.exists(f'{EV}/confidence_{tag}.json') else ''
        !python scripts/report.py --pred {out}.csv {CONF} --out {out}_report > /dev/null
print('\n=== Acc@1f ===')
print(f"{'model / Val set':34s}" + ''.join(f'{c:>9s}' for c in CELLS))
for tag in ['m1_mixclean_seed0', 'm1_all_seed0']:
    for name in ['grid', 'avaclean2']:
        r = json.load(open(f'{EV}/val_{name}_{tag}_report.json'))['cells']
        print(f'{tag + " / " + name:34s}' + ''.join(f"{r[c]['m1']['acc1f']:9.3f}" if c in r else '        -' for c in CELLS))
        if tag == 'm1_all_seed0' and name == 'avaclean2':
            print(f'{"  SyncNet alone / avaclean2":34s}' + ''.join(f"{r[c]['syncnet_b']['acc1f']:9.3f}" if c in r else '        -' for c in CELLS))
print('Send Claude a screenshot of this table.')
""")

md("""
**19r · ONE TIME (18 Nov): throw away the Shofo clips made with the timing bug (~1 min, no GPU).** Run this ONCE, then 19s.
19w showed that 98 % of the Shofo clips had a clear lip-sync answer, but almost all at about -3 frames instead of 0.
Cause (our bug, now fixed): turning a 30 fps video (phones, TikTok) into 25 fps added 2 extra copies of the first
frame, so the face came 80 ms late for its own sound. This cell MOVES the old crops to a backup folder on Drive
(`processed/wild_proc_parts_SHIFTED_18Nov`, nothing is deleted from Drive), removes the old Shofo rows from the sync
check list (a backup copy is kept) and clears them from this Colab. The list of 200 videos stays the same, so 19s
makes the same videos again, correctly.
""")
code(r"""
import csv, os, shutil
PARTS = f'{PERSIST}/processed/wild_proc_parts'
BACKUP = f'{PERSIST}/processed/wild_proc_parts_SHIFTED_18Nov'
SYNC = f'{PERSIST}/manifests/ava_clip_sync.csv'
if os.path.exists(BACKUP):
    print('Already done before (backup folder exists): nothing moved. Go on with 19s.')
else:
    n = len(os.listdir(PARTS)) if os.path.exists(PARTS) else 0
    if os.path.exists(PARTS):
        shutil.move(PARTS, BACKUP)
    os.makedirs(PARTS, exist_ok=True)
    print(f'moved {n} old Shofo files to {BACKUP}')
    if os.path.exists(SYNC):
        rows = list(csv.DictReader(open(SYNC)))
        shutil.copy(SYNC, SYNC.replace('.csv', '_before_18Nov_fix.csv'))
        keep = [r for r in rows if not r['source_id'].startswith('wild')]
        with open(SYNC, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(keep)
        print(f'sync check list: {len(rows)} -> {len(keep)} rows (old Shofo rows removed; movies kept)')
n_npz = 0
for split in ['train', 'val', 'calib']:
    d = f'{PERSIST}/cache/{split}'
    for fn in (os.listdir(d) if os.path.exists(d) else []):
        if fn.startswith('wild'):
            os.remove(f'{d}/{fn}'); n_npz += 1
shutil.rmtree('/content/data/wild_proc', ignore_errors=True)
print(f'removed {n_npz} old saved embeddings and the Shofo clips on this Colab')
print('Done. Now run 19s (it makes the 200 videos again with the fixed code, ~4 h).')
""")

md("""
**19s · Real-life TRAINING clips from the Shofo dataset (Hugging Face, ~4 h for 200 videos, GPU). Run BEFORE 19w.**
Shofo has ~10,000 TikTok talking-head videos that are already checked for "one face, own voice, in sync".
This takes a fixed random sample of 200 of them (only the first 30 s of each), crops the faces and saves only the
small crops to Drive (~1.2 GB; the videos themselves are deleted right away). 19s+ below adds 200 more later.
Once only: make a free huggingface.co account, accept the conditions on
huggingface.co/datasets/Shofo/shofo-talking-head-en, then Settings → Access Tokens → create a **Read** token.
When this cell asks, paste the token and press Enter (it is not saved anywhere).
If Colab stops: START HERE, then this cell again (finished videos are skipped). Then run 19w and 19m.
""")
code(r"""
import os
from getpass import getpass
if not os.environ.get('HF_TOKEN'):
    os.environ['HF_TOKEN'] = getpass('Paste your Hugging Face Read token here and press Enter: ').strip()
!pip install -q huggingface_hub pandas pyarrow > /dev/null
!python scripts/fetch_shofo.py --list {PERSIST}/manifests/shofo_sample.csv --n 200 --syncnet third_party/syncnet_python \
    --out /content/data/wild_proc --parts {PERSIST}/processed/wild_proc_parts --skip-from {PERSIST}/wild_in \
    --avoid {PERSIST}/manifests/shofo_test.csv {PERSIST}/manifests/shofo_calib.csv
print('Send Claude a screenshot of the last lines. Next: 19w, then 19x, then 19m.')
""")

md("""
**19s+ · 200 MORE Shofo training videos (400 in total, ~4 h, GPU).** Only when Claude says so (after the 19m result
on 200 shows a positive sign). The first 200 stay the same; 200 new ones are added. Then 19w again and 19m again
(19m names the new model m1_wild400_seed0 by itself).
If Colab stops: START HERE, then this cell again (finished videos are skipped).
""")
code(r"""
import os
from getpass import getpass
if not os.environ.get('HF_TOKEN'):
    os.environ['HF_TOKEN'] = getpass('Paste your Hugging Face Read token here and press Enter: ').strip()
!pip install -q huggingface_hub pandas pyarrow > /dev/null
!python scripts/fetch_shofo.py --list {PERSIST}/manifests/shofo_sample.csv --n 400 --syncnet third_party/syncnet_python \
    --out /content/data/wild_proc --parts {PERSIST}/processed/wild_proc_parts --skip-from {PERSIST}/wild_in \
    --avoid {PERSIST}/manifests/shofo_test.csv {PERSIST}/manifests/shofo_calib.csv
print('Send Claude a screenshot of the last lines. Next: 19w, then 19m.')
""")

md("""
**19t · A locked TEST set of other Shofo videos (~1 h for 50 videos, GPU). Run once, any time before the freeze.**
Takes 50 Shofo videos that are NOT in the training list (a different random seed; the training list is excluded,
and 19s never picks these later), crops them like 19s and marks every clip as TEST. Test clips are never used for
training, choosing or tuning: they are opened only once, in step 21 after the 25 Nov freeze.
Limit (for the report): same source as the training videos and the dataset has no person ids, so a creator may
appear in both; the independent tests stay CREMA-D and our own TikTok clips.
If Colab stops: START HERE, then this cell again (finished videos are skipped).
""")
code(r"""
import os
from getpass import getpass
if not os.environ.get('HF_TOKEN'):
    os.environ['HF_TOKEN'] = getpass('Paste your Hugging Face Read token here and press Enter: ').strip()
!pip install -q huggingface_hub pandas pyarrow > /dev/null 2>&1
!python scripts/fetch_shofo.py --list {PERSIST}/manifests/shofo_test.csv --n 50 --seed 1 --split test \
    --syncnet third_party/syncnet_python --out /content/data/wild_proc --parts {PERSIST}/processed/wild_proc_parts \
    --skip-from {PERSIST}/wild_in --avoid {PERSIST}/manifests/shofo_sample.csv {PERSIST}/manifests/shofo_calib.csv
print('Send Claude a screenshot of the last lines. These clips stay closed until step 21.')
""")

md("""
**19u · Real-life CALIB videos: teach the tool when it can trust itself on phone-style videos (~1 h for 50 videos, GPU).
Run BEFORE 19w and 19m.** On real phone videos the tool often finds an offset close to the truth but says
"check by hand", because its "sure enough" lines (theta, theta_match, theta_nomatch) were fitted on GRID and movie
Calib clips only. This takes 50 OTHER Shofo videos (not in the training, Val or test lists; seed 2), marks them as
CALIB. Step 19v then fits the lines again on GRID + movies + these real-life clips, for every finished model, and
18b tests each model with both the old and the new lines. Calib clips are never used for training or choosing a
model. 19w checks their sync like all real-life clips.
If Colab stops: START HERE, then this cell again (finished videos are skipped).
""")
code(r"""
import os
from getpass import getpass
if not os.environ.get('HF_TOKEN'):
    os.environ['HF_TOKEN'] = getpass('Paste your Hugging Face Read token here and press Enter: ').strip()
!pip install -q huggingface_hub pandas pyarrow > /dev/null 2>&1
!python scripts/fetch_shofo.py --list {PERSIST}/manifests/shofo_calib.csv --n 50 --seed 2 --split calib \
    --syncnet third_party/syncnet_python --out /content/data/wild_proc --parts {PERSIST}/processed/wild_proc_parts \
    --skip-from {PERSIST}/wild_in --avoid {PERSIST}/manifests/shofo_sample.csv {PERSIST}/manifests/shofo_test.csv
print('Send Claude a screenshot of the last lines. Next: 19w, then 19m.')
""")

md("""
**19w · Real-life TRAINING clips from podcasts / TikTok (~1–2 min per video, GPU).** Put 30–60 downloaded videos
in `MyDrive/autosync/wild_train_in` (NOT the 20 TikTok test clips, and different people from them). Each video
is cut into 5-second face clips with their own sound; 20 % of the videos (by video = by person) become Val.
Then every clip is checked like the movie clips (19j) and the noisy ones (listener, off-screen voice) are left
out. Finally it frees Drive space by deleting saved embeddings of clips that are left out for good.
If Colab stops: START HERE, then this cell again (finished videos are skipped).
""")
code(r"""
import csv, glob, os, subprocess
from pathlib import Path
def read_exclude(path):
    return {ln.split('#')[0].strip() for ln in Path(path).read_text().splitlines() if ln.split('#')[0].strip()} if os.path.exists(path) else set()
WTIN = f'{PERSIST}/wild_train_in'
os.makedirs(WTIN, exist_ok=True)
VIDS = sorted(f for f in glob.glob(f'{WTIN}/*') if f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv', '.webm')))
print('hand-picked training videos:', len(VIDS))
if not VIDS and not os.path.exists('/content/data/wild_proc/preprocessed.csv'):
    raise SystemExit('No real-life training clips yet: run 19s (Shofo) and/or put videos in MyDrive/autosync/wild_train_in. Then run this cell again.')
PARTS = f'{PERSIST}/processed/wild_proc_parts'
for v in VIDS:
    r = subprocess.run(['python', 'scripts/prepare_wild.py', '--videos', v, '--syncnet', 'third_party/syncnet_python',
                        '--out', '/content/data/wild_proc'], capture_output=True, text=True)
    print(r.stdout.strip().splitlines()[0] if r.stdout.strip() else r.stderr[-500:], flush=True)
    for ln in r.stdout.splitlines():
        if ln.startswith('VIDEO_DONE '):
            vid = ln.split()[1]
            s = subprocess.run(['python', 'scripts/grid_parts.py', 'save', '--data', '/content/data', '--name', 'wild_proc',
                                '--key', 'group', f'--speaker={vid}', '--dest', PARTS], capture_output=True, text=True)
            if s.returncode:
                print(s.stdout + s.stderr); raise SystemExit('Saving to Drive failed: free space, then START HERE and this cell again.')
PRE_WILD = '/content/data/wild_proc/preprocessed.csv'
rows = [r for r in csv.DictReader(open(PRE_WILD)) if r['status'] == 'ok']
print(f"wild clips: {len(rows)} ({sum(r['split'] == 'train' for r in rows)} train, {sum(r['split'] == 'val' for r in rows)} val)")
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
!python scripts/clip_sync.py --pre {PRE_AVA} {PRE_WILD} --exclude {PERSIST}/manifests/ava_exclude.txt --syncnet third_party/syncnet_python \
    --out-csv {PERSIST}/manifests/ava_clip_sync.csv --clean-exclude-out {EXC}
bad = read_exclude(EXC)
freed = 0
for split in ['train', 'val']:
    for sid in bad:
        f = f'{PERSIST}/cache/{split}/{sid}.npz'
        if os.path.exists(f):
            freed += os.path.getsize(f); os.remove(f)
print(f'freed {freed / 1e9:.2f} GB on Drive (embeddings of left-out clips). Empty the Drive Trash too.')
print('Send Claude a screenshot of the table above.')
""")

md("""
**19x · EDA of the new real-life clips (~10 min, no GPU needed).** After 19w, before 19m. The standard ML order is
collect → preprocess → **look at the data (EDA)** → train. This looks at the new clips (Shofo + hand-picked videos)
next to GRID and the movies: how many clips and videos per split, clip length, sound loudness and noise, light,
sharpness, mouth movement, and how many clips passed the per-clip sync check (and why the others failed). It writes
tables and figures for the report to Drive (autosync/eda_reallife). The sample-frames picture is for checking the
crops only: it shows other people's faces, so it never goes into the report or slides.
""")
code(r"""
from IPython.display import Image, Markdown, display
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
PRE_WILD = '/content/data/wild_proc/preprocessed.csv'
if not os.path.exists(PRE_WILD):
    raise SystemExit('Run 19s / 19w first.')
OUT = f'{PERSIST}/eda_reallife'
!python scripts/eda.py --pre {' '.join(PRE_GRID)} {PRE_AVA} {PRE_WILD} --clip-sync {PERSIST}/manifests/ava_clip_sync.csv \
    --frames 8 --sample 100 --out {OUT}
display(Markdown(open(f'{OUT}/EDA.md').read()))
for f in ['fig_clips', 'fig_content', 'fig_clip_sync']:
    if os.path.exists(f'{OUT}/{f}.png'):
        display(Image(f'{OUT}/{f}.png'))
print('Send Claude screenshots of the tables and figures above.')
""")

md("""
**19m · Train on GRID + clean movies + clean real-life clips (~5–7 h, GPU, overnight).** After 19w. New clips are
embedded first (saved to Drive), then the same training, calibration and scoring as 19k, plus a score on the
real-life Val videos. Compares with the GRID-only model and the clean-movies model (19k). If Colab stops:
START HERE, then this cell again. The name is chosen by itself: with 200 Shofo videos the model is
`m1_wild_seed0`; once 19s has 400 videos it is `m1_wild400_seed0`, so the 200-video model is kept for the
"200 vs 400 videos" comparison.
""")
code(r"""
import json, os
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
PRE_WILD = '/content/data/wild_proc/preprocessed.csv'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
EV = f'{PERSIST}/eval'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
if not os.path.exists(PRE_WILD):
    raise SystemExit('Run 19w first.')
import torch
if not torch.cuda.is_available():                                   # (20 Nov) a CPU tab wasted a whole night
    raise SystemExit('NO GPU in this tab. Runtime > Change runtime type > T4 GPU (or L4) > Save, then START HERE and 19m again.')
print('GPU:', torch.cuda.get_device_name(0))
LIST = f'{PERSIST}/manifests/shofo_sample.csv'
N_SH = sum(1 for _ in open(LIST)) - 1 if os.path.exists(LIST) else 0
TAG = 'm1_wild400_seed0' if N_SH > 200 else 'm1_wild_seed0'        # (18 Nov) the 200-video model is kept
print(f'Shofo videos in the list: {N_SH} -> this model is {TAG}')
ALL = f"{' '.join(PRE_GRID)} {PRE_AVA} {PRE_WILD}"
for split in ['train', 'val']:
    !python scripts/cache_embeddings.py --pre {ALL} --exclude {EXC} --split {split} \
        --syncnet third_party/syncnet_python {NOISE} --out {PERSIST}/cache/{split} --packed /content/packed_wild/{split} --per-speaker 300 --seed 0 --packed-backup {PERSIST}/packed_backup/wild_{split}
RUN = f'{PERSIST}/checkpoints/{TAG}'
os.makedirs(RUN, exist_ok=True)
# (20 Nov) files left by an earlier run that never finished must not be reused: without best.pt, the Calib scores and
# the confidence lines are not from this model; last.pt is only resumed if it was made on exactly this training data
IDX = '/content/packed_wild/train/index.json'
n_train = len(json.load(open(IDX))) if os.path.exists(IDX) else -1
DATA_ID = f'{N_SH} shofo videos, {n_train} packed train rows'
if not os.path.exists(f'{RUN}/best.pt'):
    for stale in [f'{EV}/calib_{TAG}.csv', f'{EV}/confidence_{TAG}.json']:
        if os.path.exists(stale):
            os.remove(stale); print('removed a file from an unfinished earlier run:', stale)
mark = f'{RUN}/data_id.txt'
if os.path.exists(f'{RUN}/last.pt') and (not os.path.exists(mark) or open(mark).read().strip() != DATA_ID):
    os.remove(f'{RUN}/last.pt'); print('removed last.pt from an earlier run on other data (training starts fresh)')
open(mark, 'w').write(DATA_ID + '\n')
if not os.path.exists(f'{RUN}/best.pt') or not os.path.exists(f'{EV}/calib_{TAG}.csv'):
    !python scripts/train_head.py --train /content/packed_wild/train --val /content/packed_wild/val --out {RUN} --seed 0
if not os.path.exists(f'{RUN}/best.pt'):
    raise SystemExit('Training did not finish (no best.pt). Send Claude a screenshot of the lines above.')
if not os.path.exists(f'{EV}/confidence_{TAG}.json'):                # same Calib as every earlier model (fair); 19v adds real-life Calib
    !python scripts/evaluate.py --pre {' '.join(PRE_GRID)} {PRE_AVA} --exclude {EXC} --split calib --ckpt {RUN}/best.pt \
        --syncnet third_party/syncnet_python {NOISE} --out {EV}/calib_{TAG}.csv --per-speaker 100
    if not os.path.exists(f'{EV}/calib_{TAG}.csv'):
        raise SystemExit('The Calib scoring stopped. Send Claude a screenshot of the lines above.')
    !python scripts/fit_confidence.py --calib {EV}/calib_{TAG}.csv --out {EV}/confidence_{TAG}.json
CELLS = ['CAM_C0', 'CAM_C1', 'CAM_C2', 'VID_C0', 'VID_C1', 'VID_C2']
SETS = [('grid', ' '.join(PRE_GRID)), ('avaclean2', PRE_AVA), ('wildval', PRE_WILD)]
TAGS = [t for t in [TAG, 'm1_wild_seed0', 'm1_mixclean_seed0', 'm1_all_seed0'] if os.path.exists(f'{PERSIST}/checkpoints/{t}/best.pt')]
TAGS = list(dict.fromkeys(TAGS))
for tag in TAGS:
    for name, pre in SETS:
        out = f'{EV}/val_{name}_{tag}'
        if name != 'wildval' and os.path.exists(f'{out}_report.json'):
            continue                                   # already scored earlier; wildval is always rescored (it grows when 19s adds videos)
        !python scripts/evaluate.py --pre {pre} --exclude {EXC} --split val --ckpt {PERSIST}/checkpoints/{tag}/best.pt \
            --syncnet third_party/syncnet_python {NOISE} --out {out}.csv --per-speaker 100
        CONF = f'--conf {EV}/confidence_{tag}.json' if os.path.exists(f'{EV}/confidence_{tag}.json') else ''
        !python scripts/report.py --pred {out}.csv {CONF} --out {out}_report > /dev/null
print('\n=== Acc@1f ===')
print(f"{'model / Val set':34s}" + ''.join(f'{c:>9s}' for c in CELLS))
for tag in TAGS:
    for name, _ in SETS:
        f = f'{EV}/val_{name}_{tag}_report.json'
        if not os.path.exists(f):
            continue
        r = json.load(open(f))['cells']
        print(f'{tag + " / " + name:34s}' + ''.join(f"{r[c]['m1']['acc1f']:9.3f}" if c in r else '        -' for c in CELLS))
        if tag == 'm1_all_seed0' and name != 'grid':
            print(f'{"  SyncNet alone / " + name:34s}' + ''.join(f"{r[c]['syncnet_b']['acc1f']:9.3f}" if c in r else '        -' for c in CELLS))
def mean_acc(tag, name):
    f = f'{EV}/val_{name}_{tag}_report.json'
    if not os.path.exists(f):
        return None
    r = json.load(open(f))['cells']
    v = [r[c]['m1']['acc1f'] for c in CELLS if c in r]
    return sum(v) / len(v) if v else None
# the "positive sign" rule written down on 17 Nov BEFORE any result (report_notes.md); the TikTok part is 18b
d = {name: (mean_acc(TAG, name), mean_acc('m1_all_seed0', name)) for name, _ in SETS}
if all(a is not None and b is not None for a, b in d.values()):
    gain = {name: 100 * (a - b) for name, (a, b) in d.items()}
    print('\nmean Acc@1f, new model minus GRID-only model (points):', {k: round(v, 1) for k, v in gain.items()})
    ok = gain['wildval'] >= 2 and gain['grid'] >= -2 and gain['avaclean2'] >= -2
    print('POSITIVE SIGN on Val:', 'YES' if ok else 'NO', '(rule: real-life Val +2 points or more, GRID and movies not worse than -2; then TikTok 18b must not be worse)')
print('Send Claude a screenshot of this table.')
""")

md("""
**19v · Real-life "sure enough" lines for every finished model (~30 min per model, GPU, no training).** After 19u
and 19w. Scores the Calib clips again, now GRID + movies + the real-life Calib videos (19u), and fits the
confidence lines again (same rule as always: 95 % of automatic decisions must be right on Calib). Writes
`eval/confidence_<model>_rl.json` next to the old one (the old one is kept). 18b then tests each model with
both, so we see whether real-life lines let the tool sync phone videos by itself more often while staying right.
""")
code(r"""
import json, os
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
PRE_WILD = '/content/data/wild_proc/preprocessed.csv'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
EV = f'{PERSIST}/eval'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
import csv
n_cal = sum(r['split'] == 'calib' and r['status'] == 'ok' for r in csv.DictReader(open(PRE_WILD))) if os.path.exists(PRE_WILD) else 0
print('real-life Calib clips:', n_cal)
if n_cal < 50:
    raise SystemExit('Not enough real-life Calib clips: run 19u, then 19w, then this cell.')
ALL = f"{' '.join(PRE_GRID)} {PRE_AVA} {PRE_WILD}"
TAGS = [t for t in ['m1_all_seed0', 'm1_mixclean_seed0', 'm1_wild_seed0', 'm1_wild400_seed0'] if os.path.exists(f'{PERSIST}/checkpoints/{t}/best.pt')]
for tag in TAGS:
    out = f'{EV}/calib_rl_{tag}.csv'
    !python scripts/evaluate.py --pre {ALL} --exclude {EXC} --split calib --ckpt {PERSIST}/checkpoints/{tag}/best.pt \
        --syncnet third_party/syncnet_python {NOISE} --out {out} --per-speaker 100
    print(f'===== {tag}: lines fitted on GRID + movies + real-life Calib =====')
    !python scripts/fit_confidence.py --calib {out} --out {EV}/confidence_{tag}_rl.json
print('Send Claude a screenshot of the theta lines above. Next: 18b (it tests old and new lines).')
""")

md("""
**19z · Which damage hurts most? One damage at a time (~2 h, GPU, no training).** The hard "C2" level mixes
everything at once (noise, echo, MP3, small face, strong compression, hidden mouth), so its low score does not say
WHICH one is the problem. Here the same GRID Val clips get C0 plus only ONE C2 damage each time, video-only mode
(the weakest case, VID C2). The rows show how much each damage alone costs, for our model and for SyncNet alone.
If Colab stops: START HERE, then this cell again (it continues).
""")
code(r"""
import os, pandas as pd
TAG = 'm1_mixclean_seed0'                     # (21 Nov) the final model, chosen on TikTok A (18b)
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
LV = 'C0,F_noise,F_echo,F_codec,F_face,F_crf,F_occ,C2'
OUTF = f'{PERSIST}/eval/factors_{TAG}.csv'
!python scripts/evaluate.py --pre {' '.join(PRE_GRID)} --split val --ckpt {PERSIST}/checkpoints/{TAG}/best.pt \
    --syncnet third_party/syncnet_python {NOISE} --out {OUTF} --per-speaker 100 --levels {LV} --modes VID
NAMES = {'C0': 'no damage (C0)', 'F_noise': 'only loud noise (SNR -5..5 dB)', 'F_echo': 'only room echo + far mic',
         'F_codec': 'only MP3 at 32 kbps', 'F_face': 'only small face (40-60 px)', 'F_crf': 'only strong video compression',
         'F_occ': 'only mouth hidden in 30 % of frames', 'C2': 'everything together (C2)'}
d = pd.read_csv(OUTF)
d = d[d['is_match'] == 1]
print(f"\n=== video-only, GRID Val, Acc@1f (right within 1 frame), {TAG} ===")
print(f"{'condition':38s} {'clips':>6s} {'our model':>10s} {'SyncNet':>8s} {'drop vs C0 (points)':>20s}")
base = None
for lv in LV.split(','):
    x = d[d['level'] == lv]
    if not len(x):
        continue
    m1 = (x['m1_err_s'].abs() <= 0.04 + 1e-6).mean()
    b = (x['b_err_s'].abs() <= 0.04 + 1e-6).mean()
    base = m1 if lv == 'C0' else base
    drop = '' if base is None or lv == 'C0' else f'{100 * (m1 - base):+.1f}'
    print(f"{NAMES[lv]:38s} {len(x):6d} {m1:10.3f} {b:8.3f} {drop:>20s}")
print('The damage with the biggest drop is the one to fix first. Send Claude a screenshot of this table.')
""")

md("""
**19y · Same person in train and test? Face check (~20 min, GPU or CPU, no training).** Shofo gives no creator
names, so one creator could have a video in train AND in test. This compares one face picture per real-life video
(and the TikTok group A clips) with every TRAIN video using a face-recognition model (OpenCV SFace, downloaded once,
~40 MB). Test videos that look like a train person go to `manifests/same_face_test_exclude.txt` and are left out of the
locked Shofo test, so the final test only has people the model never saw. Run before the freeze.
""")
code(r"""
import glob, os
PRE_WILD = '/content/data/wild_proc/preprocessed.csv'
if not os.path.exists(PRE_WILD):
    raise SystemExit('Run START HERE first (it restores the real-life crops).')
TA = sorted(f for f in glob.glob(f'{PERSIST}/wild_in/*') if f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv', '.webm')))
vids = ' '.join(f'"{v}"' for v in TA)
EXTRA = f'--extra-videos {vids}' if TA else ''
!python scripts/same_face_check.py --pre {PRE_WILD} {EXTRA} --models /content/face_models \
    --out {PERSIST}/eval/same_face --exclude-out {PERSIST}/manifests/same_face_test_exclude.txt
print('val/calib rows = how optimistic Val/Calib may be; test rows = left out of the locked test; extra = TikTok A.')
print('Send Claude a screenshot of the table above.')
""")

md("""
**19p · Partial fine-tune of SyncNet on GRID + clean real-life clips (~2 h, GPU; planned, after 19w).**
Earlier full fine-tuning (19g, 19g2) made SyncNet forget. This time only SyncNet's LAST layers learn and everything
else stays as pretrained, on GRID plus the clean real-life clips (19s/19w). It scores the original SyncNet first and
keeps new weights only if they beat it on Val. If they do, the next step (19q, sent when needed) re-embeds the clips
with the new SyncNet and retrains the head. After 19w. If Colab stops: START HERE, then this cell again.
""")
code(r"""
import pandas as pd
PRE_WILD = '/content/data/wild_proc/preprocessed.csv'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
if not os.path.exists(PRE_WILD):
    raise SystemExit('Run 19s / 19w first.')
M2 = f'{PERSIST}/checkpoints/m2_fc_wild'
!python scripts/finetune_syncnet.py --pre {' '.join(PRE_GRID)} {PRE_WILD} --exclude {EXC} --syncnet third_party/syncnet_python \
    --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs --out {M2} --n-val 100 --train-only fc --epochs 6
if not os.path.exists(f'{M2}/curves.csv'):
    raise SystemExit('19p stopped with an error: send Claude a screenshot of the red text above.')
c = pd.read_csv(f'{M2}/curves.csv')
print(c.drop(columns=['train_loss', 'scale', 'sec'], errors='ignore').round(3).to_string(index=False))
print('epoch -1 = original SyncNet. Send Claude a screenshot of this table.')
""")

md("""
**19n · A second lip-sync model next to SyncNet (~2–3 h, GPU, no training).** The professor allowed combining
SyncNet with another pretrained lip model (16 Nov). This uses Wav2Lip's "lip-sync expert" (trained on LRS2, BBC TV,
i.e. different videos than SyncNet). It scores Val (GRID and clean movies) and Calib again with BOTH models and saves
each model's vote per candidate. Then (no GPU) it tries how much the second model's vote should count, chooses that
weight on Val, and checks it on Calib. The weights (~200 MB) are downloaded to Colab's disk each time (not to Drive).
If Colab stops: START HERE (Aya: START HERE for Aya), then this cell again: it continues where it stopped.
""")
code(r"""
import hashlib, json, os
TAG = 'm1_all_seed0'                                   # our final model so far
W2L = '/content/w2l/lipsync_expert.pth'
SHA = '9b9936c721696446eeed353032cab242a8cf0eed8c46cde540366f6ae5493be5'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()
if not os.path.exists(W2L) or sha(W2L) != SHA:
    os.makedirs('/content/w2l', exist_ok=True)
    !wget -q -O {W2L} https://huggingface.co/Nekochu/Wav2Lip/resolve/main/lipsync_expert.pth
    if sha(W2L) != SHA:
        raise SystemExit('Download of the Wav2Lip expert failed or the file is different. Send Claude a screenshot.')
print('Wav2Lip lip-sync expert: OK')
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
EV = f'{PERSIST}/eval'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
CK = f'{PERSIST}/checkpoints/{TAG}/best.pt'
for name, pre, split, n in [('val_grid', ' '.join(PRE_GRID), 'val', 100),
                            ('val_avaclean2', PRE_AVA, 'val', 100),
                            ('calib', f"{' '.join(PRE_GRID)} {PRE_AVA}", 'calib', 60)]:
    print(f'===== {name} =====')
    !python scripts/evaluate.py --pre {pre} --exclude {EXC} --split {split} --ckpt {CK} \
        --syncnet third_party/syncnet_python {NOISE} --w2l {W2L} --out {EV}/{name}_w2_{TAG}.csv --per-speaker {n}
!python scripts/tune_expert2.py --choose {EV}/val_grid_w2_{TAG}.csv {EV}/val_avaclean2_w2_{TAG}.csv \
    --check {EV}/calib_w2_{TAG}.csv --out {EV}/expert2_{TAG}.json
print('Send Claude a screenshot of ALL the tables above (scroll up to the first one).')
""")

md("""
**19g · M2: fine-tune SyncNet itself on all 17 GRID speakers (~2–3 h, GPU). Do this before 19e.**
Step 19d showed that more GRID people don't help the head: the limit is SyncNet's own "eyes and ears"
(its embeddings), which were frozen until now. This step trains SyncNet's encoders a little, with the
same noise, lighting and codec changes. It first scores the original SyncNet on 100 Val clips per level,
then after each epoch, and keeps the new weights only if they beat the original. Needs START HERE only
(not 19a). If Colab stops: START HERE, then this cell again: it continues from the last epoch.
""")
code(r"""
import pandas as pd
M2 = f'{PERSIST}/checkpoints/m2_all_fixed'     # (13 Nov: new folder; the first run m2_all_seed0 never updated its weights)
!python scripts/finetune_syncnet.py --pre {' '.join(PRE_GRID)} --syncnet third_party/syncnet_python \
    --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs --out {M2} --n-val 100
if not os.path.exists(f'{M2}/curves.csv'):
    raise SystemExit('19g stopped with an error: send Claude a screenshot of the red text above.')
!python scripts/check_syncnet.py --syncnet third_party/syncnet_python --weights {M2}/best.pt
c = pd.read_csv(f'{M2}/curves.csv')
print(c.drop(columns=['train_loss', 'scale', 'sec'], errors='ignore').round(3).to_string(index=False))
print('epoch -1 = original SyncNet. Send Claude a screenshot of this table.')
""")

md("""
**19g2 · M2, second try: train SyncNet on timing only (~1–2 h, GPU).** Only run this if 19g did not beat
the original SyncNet. 19g also learned to tell different speakers apart, which doesn't help with sync.
Here the only task is: "which of the 31 shifts of THIS clip is in sync?". Same safety rule: the new
weights are kept only if they beat the original on the Val check clips.
""")
code(r"""
import pandas as pd
M2 = f'{PERSIST}/checkpoints/m2_all_inclip'
!python scripts/finetune_syncnet.py --pre {' '.join(PRE_GRID)} --syncnet third_party/syncnet_python \
    --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs --out {M2} --n-val 100 \
    --negatives in-clip
if not os.path.exists(f'{M2}/curves.csv'):
    raise SystemExit('19g2 stopped with an error: send Claude a screenshot of the red text above.')
c = pd.read_csv(f'{M2}/curves.csv')
print(c.drop(columns=['train_loss', 'scale', 'sec'], errors='ignore').round(3).to_string(index=False))
print('epoch -1 = original SyncNet. Send Claude a screenshot of this table.')
""")

md("""
**19h · Let the model look at more guesses (~2 h, GPU, no training).** At the hardest level, the right
offset is often not among the model's first 5 guesses, so it can't be chosen. This scores the 19b model
on the same Val as 19d, but with 10 guesses instead of 5. Needs START HERE only.
""")
code(r"""
import json
EV = f'{PERSIST}/eval'
!python scripts/evaluate.py --pre {' '.join(PRE_GRID)} --split val --ckpt {PERSIST}/checkpoints/m1_all_seed0/best.pt \
    --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
    --out {EV}/val3_m1_all_seed0_n10.csv --per-speaker 100 --n-candidates 10
!python scripts/report.py --pred {EV}/val3_m1_all_seed0_n10.csv --conf {EV}/confidence_m1_all_seed0.json --out {EV}/val3_m1_all_seed0_n10_report
for tag in ['m1_all_seed0', 'm1_all_seed0_n10']:
    rep = json.load(open(f'{EV}/val3_{tag}_report.json'))
    print(tag, {cell: round(v['m1']['acc1f'], 3) for cell, v in rep['cells'].items()})
    print('   guess recall', {cell: round(v.get('cos_recall', float('nan')), 3) for cell, v in rep['cells'].items()})
""")

md("""
**19i · Is the result stable? Train the same model twice more with different random seeds (~4 h, GPU).**
A professional result reports how much it changes when only the random start changes (mean ± spread).
Trains seeds 1 and 2 exactly like 19b, scores each on the same Val as 19d, then prints the mean and the
spread over seeds 0, 1, 2 for every cell. Needs 19a's packed data (after a disconnect: START HERE, 19a, this).
""")
code(r"""
import json, numpy as np
EV = f'{PERSIST}/eval'
if not os.path.exists('/content/packed_all/train'):
    raise SystemExit('Run 19a first (it only re-packs, about 20 min), then this cell.')
for seed in [1, 2]:
    tag = f'm1_all_seed{seed}'
    RUN = f'{PERSIST}/checkpoints/{tag}'
    !python scripts/train_head.py --train /content/packed_all/train --val /content/packed_all/val --out {RUN} --seed {seed}
    if not os.path.exists(f'{EV}/val3_{tag}_report.json'):
        !python scripts/evaluate.py --pre {' '.join(PRE_GRID)} --split val --ckpt {RUN}/best.pt \
            --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
            --out {EV}/val3_{tag}.csv --per-speaker 100
        !python scripts/report.py --pred {EV}/val3_{tag}.csv --out {EV}/val3_{tag}_report
res = {s: json.load(open(f'{EV}/val3_m1_all_seed{s}_report.json'))['cells'] for s in [0, 1, 2]}
print('Acc@1f of M1 over seeds 0, 1, 2 (mean ± standard deviation):')
for cell in res[0]:
    x = [res[s][cell]['m1']['acc1f'] for s in res]
    print(f'  {cell}: {np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}   ', [round(v, 3) for v in x])
print('Send Claude a screenshot of these lines.')
""")

md("""
## 20e · The sound cleaner (Aya, 21–22 Nov): clean the separate audio before SyncNet
**What it is:** a pretrained, frozen speech-enhancement network (DeepFilterNet 3, `--enhance dfn`) cleans the separate
audio before SyncNet embeds it (**test-time speech enhancement**). Only the audio SyncNet embeds is cleaned; the
voice-activity row, GCC-PHAT and Wav2Lip keep the original sound. The cleaner's own delay is measured and corrected.
Code: `src/autosync/augment/enhance.py` (Aya). On Colab's Python 3.13 DeepFilterNet runs through `dfnstream-py`
(the same DeepFilterNet3 C runtime in a wheel; unofficial package).
**Done (Aya, 21 Nov, on m1_all_seed0):** 20e-1 check (delay 15 ms, corrected), 20e-2 (19z with the cleaner: echo
+12.7, noise +4.3, strong compression −4.0), 20e-3 (GRID Val mean .718 → .751, 6 of 6 cells up). Kept below so they can
be reproduced; do NOT run them again.
**Next, on the FINAL model m1_mixclean_seed0:** 20e-A (Calib refit with the cleaner) and 20e-B (Val with vs without)
on DIFFERENT accounts at the same time → 20e-C (TikTok A with the cleaner, needs 20e-A) → decision → 20e-D (train the
head on cleaned sound, only if the cleaner wins). If Colab stops: START HERE (Aya: START HERE for Aya), then the cell again.
""")

md("""
**20e-1 · Install and check the sound cleaner (~5 min, GPU).** Installs DeepFilterNet3 (`ENH = 'dfn'`, through `dfnstream-py`, because the official package cannot be built on Colab's Python 3.13) and WPE, then
`scripts/enhance_check.py` measures on 8 Val clips: (1) the cleaner's delay after correction (must be ≤ 1 ms),
(2) how much cleaner the noisy audio gets (SI-SDR gain in dB, for the 19z noise and echo damages). It ends with
**PASS** or **FAIL**. If DeepFilterNet will not install or FAILS: set `ENH = 'metricgan'` in EVERY 20e cell and run
this cell again. To also try echo removal later: `ENH = 'wpe+dfn'`. Send Claude a screenshot of the table.
""")

code(r"""
if 'PERSIST' not in globals():
    raise SystemExit('Colab restarted: run START HERE first (Aya: START HERE for Aya), then this cell again.')
import os, json, csv
import numpy as np, pandas as pd
PRE_GRID = [p for p in ['/content/data/grid_proc/preprocessed.csv', '/content/data/grid_proc_aya/preprocessed.csv'] if os.path.exists(p)]
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
TAG = 'm1_all_seed0'                     # (21 Nov, DONE) the model Aya ran this on
ENH = 'dfn'                              # the sound cleaner, same in every 20e cell: 'dfn' (DeepFilterNet3) or 'metricgan' (backup)

!pip install -q nara_wpe loguru appdirs icecream > /tmp/enh_pip.log 2>&1
if 'dfn' in ENH:     # (21 Nov) the official package can't be built on Colab's Python 3.13; this wheel has the same C runtime
    !pip install -q dfnstream-py >> /tmp/enh_pip.log 2>&1
if 'metricgan' in ENH:
    !pip install -q speechbrain >> /tmp/enh_pip.log 2>&1
!python scripts/enhance_check.py --pre {' '.join(PRE_GRID)} {NOISE} --method {ENH}
print('If you see red text above, run: !tail -20 /tmp/enh_pip.log  and send Claude a screenshot of both.')
""")

md("""
**20e-2 · 19z again WITH the sound cleaner (~3 h, GPU, no training).** Same clips, same damages, same random draws as
19z (the level list is identical, so the two runs are paired clip by clip), now with `--enhance`. Plus ONE extra row
without the cleaner: **"video damages only"** (C2 compression + small face + hidden mouth, clean sound) = the best a
perfect sound cleaner could reach at C2. If Colab stops: START HERE (for Aya), 20e-1, then this cell again (it continues).
""")

code(r"""
if 'PERSIST' not in globals():
    raise SystemExit('Colab restarted: run START HERE first (Aya: START HERE for Aya), then this cell again.')
import os, json, csv
import numpy as np, pandas as pd
PRE_GRID = [p for p in ['/content/data/grid_proc/preprocessed.csv', '/content/data/grid_proc_aya/preprocessed.csv'] if os.path.exists(p)]
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
TAG = 'm1_all_seed0'                     # (21 Nov, DONE) the model Aya ran this on
ENH = 'dfn'                              # the sound cleaner, same in every 20e cell: 'dfn' (DeepFilterNet3) or 'metricgan' (backup)

LV = 'C0,F_noise,F_echo,F_codec,F_face,F_crf,F_occ,C2'        # exactly the 19z list (keeps the clips paired)
OLD = f'{PERSIST}/eval/factors_{TAG}.csv'                      # 19z, no cleaner
NEW = f'{PERSIST}/eval/factors_{TAG}_enh-{ENH}.csv'            # same, with the cleaner
CEIL = f'{PERSIST}/eval/factors_{TAG}_fvideo.csv'              # video damages only, clean sound, no cleaner
if not os.path.exists(OLD):
    raise SystemExit('Run 19z first (it makes the "before" numbers).')
!python scripts/evaluate.py --pre {' '.join(PRE_GRID)} --split val --ckpt {PERSIST}/checkpoints/{TAG}/best.pt \
    --syncnet third_party/syncnet_python {NOISE} --out {NEW} --per-speaker 100 --levels {LV} --modes VID --enhance {ENH}
!python scripts/evaluate.py --pre {' '.join(PRE_GRID)} --split val --ckpt {PERSIST}/checkpoints/{TAG}/best.pt \
    --syncnet third_party/syncnet_python {NOISE} --out {CEIL} --per-speaker 100 --levels F_video --modes VID
NAMES = {'C0': 'no damage (C0)', 'F_noise': 'only loud noise', 'F_echo': 'only room echo + far mic',
         'F_codec': 'only MP3 32 kbps', 'F_face': 'only small face', 'F_crf': 'only strong compression',
         'F_occ': 'only mouth hidden 30 %', 'F_video': 'video damages only (ceiling)', 'C2': 'everything (C2)'}
def acc(path, lv, col):
    d = pd.read_csv(path); d = d[(d['is_match'] == 1) & (d['level'] == lv)]
    return (d[col].abs() <= 0.04 + 1e-6).mean() if len(d) else float('nan'), len(d)
print(f"\n=== video-only, GRID Val, Acc@1f, {TAG}: before vs with sound cleaner '{ENH}' ===")
print(f"{'condition':32s} {'clips':>5s} {'ours before':>11s} {'ours cleaned':>12s} {'change':>7s} {'SyncNet before':>14s} {'SyncNet cleaned':>15s}")
for lv in ['C0', 'F_noise', 'F_echo', 'F_codec', 'F_face', 'F_crf', 'F_occ', 'F_video', 'C2']:
    if lv == 'F_video':
        m, n = acc(CEIL, lv, 'm1_err_s'); b, _ = acc(CEIL, lv, 'b_err_s')
        print(f"{NAMES[lv]:32s} {n:5d} {m:11.3f} {'(no cleaner)':>12s} {'':>7s} {b:14.3f}")
        continue
    m0, n = acc(OLD, lv, 'm1_err_s'); m1, _ = acc(NEW, lv, 'm1_err_s')
    b0, _ = acc(OLD, lv, 'b_err_s'); b1, _ = acc(NEW, lv, 'b_err_s')
    print(f"{NAMES[lv]:32s} {n:5d} {m0:11.3f} {m1:12.3f} {100 * (m1 - m0):+7.1f} {b0:14.3f} {b1:15.3f}")
print('Keep the cleaner only if C0 does not drop and noise / echo / C2 rise. Send Claude a screenshot of this table.')
""")

md("""
**20e-3 · Full GRID Val with the sound cleaner, no retraining (~2 h, GPU).** The normal Val cells (CAM and VID ×
C0, C1, C2), same settings as 19f, so it is paired with `val_grid_m1_all_seed0.csv`. In CAM mode the separate audio is
already clean (the damage is on the camera sound), so expect the change mainly in VID. Confidence lines are NOT
refitted here (that needs the cleaner on Calib too: 20e-4).
""")

code(r"""
if 'PERSIST' not in globals():
    raise SystemExit('Colab restarted: run START HERE first (Aya: START HERE for Aya), then this cell again.')
import os, json, csv
import numpy as np, pandas as pd
PRE_GRID = [p for p in ['/content/data/grid_proc/preprocessed.csv', '/content/data/grid_proc_aya/preprocessed.csv'] if os.path.exists(p)]
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
TAG = 'm1_all_seed0'                     # (21 Nov, DONE) the model Aya ran this on
ENH = 'dfn'                              # the sound cleaner, same in every 20e cell: 'dfn' (DeepFilterNet3) or 'metricgan' (backup)

OLD = f'{PERSIST}/eval/val_grid_{TAG}.csv'
NEW = f'{PERSIST}/eval/val_grid_{TAG}_enh-{ENH}.csv'
!python scripts/evaluate.py --pre {' '.join(PRE_GRID)} --exclude {EXC} --split val --ckpt {PERSIST}/checkpoints/{TAG}/best.pt \
    --syncnet third_party/syncnet_python {NOISE} --out {NEW} --per-speaker 100 --enhance {ENH}
CELLS = [(m, l) for m in ('CAM', 'VID') for l in ('C0', 'C1', 'C2')]
def acc(path, mode, lv, col):
    d = pd.read_csv(path); d = d[(d['is_match'] == 1) & (d['mode'] == mode) & (d['level'] == lv)]
    return (d[col].abs() <= 0.04 + 1e-6).mean() if len(d) else float('nan')
print(f"\n=== GRID Val, Acc@1f: before vs with sound cleaner '{ENH}' (same clips) ===")
print(f"{'':26s}" + ''.join(f'{m}_{l:>3s}'.rjust(9) for m, l in CELLS))
for name, path, col in [('ours, before', OLD, 'm1_err_s'), ('ours, cleaned', NEW, 'm1_err_s'),
                        ('SyncNet alone, before', OLD, 'b_err_s'), ('SyncNet alone, cleaned', NEW, 'b_err_s')]:
    if os.path.exists(path):
        print(f'{name:26s}' + ''.join(f'{acc(path, m, l, col):9.3f}' for m, l in CELLS))
    else:
        print(f'{name:26s} (no file {os.path.basename(path)})')
print('Send Claude a screenshot of this table.')
""")

md("""
**20e-A · New "sure enough" lines WITH the cleaner, for the final model (~6–8 h, GPU, no training).** The thresholds
were fitted on uncleaned sound; the cleaner changes the scores they read, so the 95 % auto-sync precision only holds
after this refit. Same Calib clips as the original calibrator of m1_mixclean_seed0 (GRID Calib speakers + clean movie
Calib clips). First it runs Aya's check (20e-1: the cleaner must not move the sound in time, PASS/FAIL). Writes
`eval/confidence_m1_mixclean_seed0_enh-dfn.json` (the old file is kept).
""")
code(r"""
import json, os
TAG, ENH = 'm1_mixclean_seed0', 'dfn'
EV = f'{PERSIST}/eval'
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
!pip install -q nara_wpe loguru appdirs icecream dfnstream-py > /tmp/enh_pip.log 2>&1      # the sound cleaner (as in 20e-1)
!python scripts/enhance_check.py --pre {' '.join(PRE_GRID)} {NOISE} --method {ENH}
OUT = f'{EV}/calib_{TAG}_enh-{ENH}.csv'
!python scripts/evaluate.py --pre {' '.join(PRE_GRID)} {PRE_AVA} --exclude {EXC} --split calib --ckpt {PERSIST}/checkpoints/{TAG}/best.pt \
    --syncnet third_party/syncnet_python {NOISE} --out {OUT} --per-speaker 100 --enhance {ENH}
!python scripts/fit_confidence.py --calib {OUT} --out {EV}/confidence_{TAG}_enh-{ENH}.json
print('\n=== thresholds: without cleaner vs with cleaner ===')
for name, f in [('without', f'{EV}/confidence_{TAG}.json'), ('with cleaner', f'{EV}/confidence_{TAG}_enh-{ENH}.json')]:
    m = json.load(open(f))['m1']
    print(f"{name:14s} auto if confidence >= {m['theta']:.3f} and match >= {m['theta_match']:.3f} | no match if < {(m.get('theta_nomatch') or m['theta_match']):.3f}")
print('Send Claude a screenshot of the PASS/FAIL line of the check and this table.')
""")

md("""
**20e-B · Val with vs without the cleaner, final model (~3–5 h, GPU, no training).** The same Val clips as 19k/19m,
scored again with the cleaner: real-life Shofo Val (wildval, the one that matters most), clean movies, and GRID.
The "without" numbers already exist (19k, 19m). Run it on the OTHER account while 20e-A runs.
""")
code(r"""
import json, os
TAG, ENH = 'm1_mixclean_seed0', 'dfn'
EV = f'{PERSIST}/eval'
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
PRE_WILD = '/content/data/wild_proc/preprocessed.csv'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
!pip install -q nara_wpe loguru appdirs icecream dfnstream-py > /tmp/enh_pip.log 2>&1      # the sound cleaner (as in 20e-1)
CELLS = ['CAM_C0', 'CAM_C1', 'CAM_C2', 'VID_C0', 'VID_C1', 'VID_C2']
SETS = [('wildval', PRE_WILD), ('avaclean2', PRE_AVA), ('grid', ' '.join(PRE_GRID))]
for name, pre in SETS:
    raw = f'{EV}/val_{name}_{TAG}'
    if not os.path.exists(f'{raw}_report.json'):           # the "without" run, if 19k/19m did not make it
        !python scripts/evaluate.py --pre {pre} --exclude {EXC} --split val --ckpt {PERSIST}/checkpoints/{TAG}/best.pt \
            --syncnet third_party/syncnet_python {NOISE} --out {raw}.csv --per-speaker 100
        !python scripts/report.py --pred {raw}.csv --conf {EV}/confidence_{TAG}.json --out {raw}_report > /dev/null
    out = f'{EV}/val_{name}_{TAG}_enh-{ENH}'
    if not os.path.exists(f'{out}_report.json'):
        !python scripts/evaluate.py --pre {pre} --exclude {EXC} --split val --ckpt {PERSIST}/checkpoints/{TAG}/best.pt \
            --syncnet third_party/syncnet_python {NOISE} --out {out}.csv --per-speaker 100 --enhance {ENH}
        CONF = f'{EV}/confidence_{TAG}_enh-{ENH}.json' if os.path.exists(f'{EV}/confidence_{TAG}_enh-{ENH}.json') else f'{EV}/confidence_{TAG}.json'
        !python scripts/report.py --pred {out}.csv --conf {CONF} --out {out}_report > /dev/null
print('\n=== Acc@1f, final model, without vs with the cleaner ===')
print(f"{'Val set / version':30s}" + ''.join(f'{c:>9s}' for c in CELLS) + f"{'mean':>8s}")
for name, _ in SETS:
    for ver, f in [('without', f'{EV}/val_{name}_{TAG}_report.json'), ('WITH cleaner', f'{EV}/val_{name}_{TAG}_enh-{ENH}_report.json')]:
        r = json.load(open(f))['cells']
        v = [r[c]['m1']['acc1f'] for c in CELLS if c in r]
        print(f'{name + " / " + ver:30s}' + ''.join(f"{r[c]['m1']['acc1f']:9.3f}" if c in r else '        -' for c in CELLS) + f'{sum(v) / len(v):8.3f}')
print('Send Claude a screenshot of this table.')
""")

md("""
**20e-C · TikTok A with the cleaner (~3–4 h, GPU, no training).** Needs 20e-A (the new lines). The same test as 18b
(known shifts + another clip's sound), now with the cleaner, next to the 18b result without it. This is the
real-life check that decides whether the cleaner goes into the final tool. If 20e-D made a model trained on cleaned
sound, it is tested here too (run the cell again).
""")
code(r"""
import glob, os, json
ENH = 'dfn'
WIN, WOUT, EV = f'{PERSIST}/wild_in', f'{PERSIST}/wild_out', f'{PERSIST}/eval'
!pip install -q nara_wpe loguru appdirs icecream dfnstream-py > /tmp/enh_pip.log 2>&1      # the sound cleaner (as in 20e-1)
VIDS = sorted(f for f in glob.glob(f'{WIN}/*') if f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv', '.webm')))
vids = ' '.join(f'"{v}"' for v in VIDS)
RUNS = [(t + '_enh-' + ENH, t) for t in ['m1_mixclean_seed0', 'm1_mixclean_dfn_seed0']
        if os.path.exists(f'{EV}/confidence_{t}_enh-{ENH}.json') and os.path.exists(f'{PERSIST}/checkpoints/{t}/best.pt')]
if not RUNS:
    raise SystemExit('Run 20e-A first (it makes the lines this test needs).')
for NAME, TAG in RUNS:
    print(f'===== {NAME} =====')
    !python scripts/wild_test.py --videos {vids} --syncnet third_party/syncnet_python --enhance {ENH} \
        --ckpt {PERSIST}/checkpoints/{TAG}/best.pt --conf {EV}/confidence_{TAG}_enh-{ENH}.json --out {WOUT}/{NAME} --max-seconds 20
print('\n=== TikTok group A: without vs with the cleaner ===')
print(f"{'version':30s} {'within 1 frame':>15s} {'(relative)':>11s} {'auto-synced':>12s} {'wrong sound not synced':>23s}")
fmt = lambda x: f'{x:.2f}' if x is not None else '-'
for NAME in ['m1_mixclean_seed0'] + [n for n, _ in RUNS]:
    f = f'{WOUT}/{NAME}/wild_summary.json'
    if os.path.exists(f):
        s_ = json.load(open(f))
        print(f"{NAME:30s} {fmt(s_['within_1f']):>15s} {fmt(s_['within_1f_rel']):>11s} {fmt(s_['auto']):>12s} {fmt(s_['mismatch_not_auto']):>23s}")
print('Rule (written before the result): keep the cleaner if "within 1 frame" is not lower and "wrong sound not synced" stays 1.00.')
print('Send Claude a screenshot of this table.')
""")

md("""
**20e-D · Train the head on CLEANED sound (~5–7 h embedding + ~2 h training, GPU, overnight). Only if 20e-B/C show the
cleaner helps.** The head was trained on features of noisy sound; with the cleaner it sees features of cleaned sound
(**train-test mismatch**). This re-embeds only the SOUND of every training and Val clip through the cleaner (the face
features are copied from the old cache, so no face crops are read), trains the same head again
(m1_mixclean_dfn_seed0, same settings as m1_mixclean_seed0), fits its lines with the cleaner on Calib and scores it
on the three Val sets. Needs ~9 GB free on Drive. If Colab stops: START HERE, then this cell again.
""")
code(r"""
import json, os
ENH = 'dfn'
TAG = 'm1_mixclean_dfn_seed0'
EV = f'{PERSIST}/eval'
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
PRE_WILD = '/content/data/wild_proc/preprocessed.csv'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
!pip install -q nara_wpe loguru appdirs icecream dfnstream-py > /tmp/enh_pip.log 2>&1      # the sound cleaner (as in 20e-1)
for split in ['train', 'val']:
    !python scripts/cache_embeddings.py --pre {' '.join(PRE_GRID)} {PRE_AVA} --exclude {EXC} --split {split} --enhance {ENH} \
        --reuse-video {PERSIST}/cache/{split} --syncnet third_party/syncnet_python {NOISE} \
        --out {PERSIST}/cache_enh_{ENH}/{split} --packed /content/packed_enh_{ENH}/{split} --per-speaker 300 --seed 0
RUN = f'{PERSIST}/checkpoints/{TAG}'
if not os.path.exists(f'{RUN}/best.pt'):
    !python scripts/train_head.py --train /content/packed_enh_{ENH}/train --val /content/packed_enh_{ENH}/val --out {RUN} --seed 0
if not os.path.exists(f'{RUN}/best.pt'):
    raise SystemExit('The model file was not created. Send Claude a screenshot of the lines above.')
!python scripts/evaluate.py --pre {' '.join(PRE_GRID)} {PRE_AVA} --exclude {EXC} --split calib --ckpt {RUN}/best.pt \
    --syncnet third_party/syncnet_python {NOISE} --out {EV}/calib_{TAG}_enh-{ENH}.csv --per-speaker 100 --enhance {ENH}
!python scripts/fit_confidence.py --calib {EV}/calib_{TAG}_enh-{ENH}.csv --out {EV}/confidence_{TAG}_enh-{ENH}.json
CELLS = ['CAM_C0', 'CAM_C1', 'CAM_C2', 'VID_C0', 'VID_C1', 'VID_C2']
SETS = [('wildval', PRE_WILD), ('avaclean2', PRE_AVA), ('grid', ' '.join(PRE_GRID))]
for name, pre in SETS:
    out = f'{EV}/val_{name}_{TAG}_enh-{ENH}'
    if not os.path.exists(f'{out}_report.json'):
        !python scripts/evaluate.py --pre {pre} --exclude {EXC} --split val --ckpt {RUN}/best.pt \
            --syncnet third_party/syncnet_python {NOISE} --out {out}.csv --per-speaker 100 --enhance {ENH}
        !python scripts/report.py --pred {out}.csv --conf {EV}/confidence_{TAG}_enh-{ENH}.json --out {out}_report > /dev/null
print('\n=== Acc@1f: final model without cleaner / with cleaner / retrained on cleaned sound ===')
print(f"{'Val set / version':40s}" + ''.join(f'{c:>9s}' for c in CELLS) + f"{'mean':>8s}")
for name, _ in SETS:
    for ver, f in [('m1_mixclean', f'{EV}/val_{name}_m1_mixclean_seed0_report.json'),
                   ('m1_mixclean + cleaner', f'{EV}/val_{name}_m1_mixclean_seed0_enh-{ENH}_report.json'),
                   ('RETRAINED + cleaner', f'{EV}/val_{name}_{TAG}_enh-{ENH}_report.json')]:
        if not os.path.exists(f):
            continue
        r = json.load(open(f))['cells']
        v = [r[c]['m1']['acc1f'] for c in CELLS if c in r]
        print(f'{name + " / " + ver:40s}' + ''.join(f"{r[c]['m1']['acc1f']:9.3f}" if c in r else '        -' for c in CELLS) + f'{sum(v) / len(v):8.3f}')
print('Then run 20e-C again (it tests the retrained model on TikTok A). Send Claude a screenshot of this table.')
""")

md("""
**20f · Offset bias correction (~1 min, CPU or GPU, no training; with the cleaner ~1 h GPU).** On real-life Calib the
face model is on average 0.42 frames early (median error; 19v). This measures that constant on the real-life Calib
clips and stores it in the calibrator file (`offset_bias_s`); the tool then adds it to every face-model offset
(the sound-to-sound path is not changed). It prints the check on real-life Val and on TikTok A (18b). Chosen on Calib,
checked on Val: the test sets are never used. If 20e-A made the lines WITH the cleaner, it also measures the bias with
the cleaner on (needs the GPU, ~1 h). Run it once; run it again after 20e-A.
""")
code(r"""
import csv, json, os
import numpy as np
TAG, ENH = 'm1_mixclean_seed0', 'dfn'
EV = f'{PERSIST}/eval'
PRE_WILD = '/content/data/wild_proc/preprocessed.csv'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
# 1. without the cleaner: the 19v Calib run already has the real-life Calib clips
!python scripts/fit_offset_bias.py --calib {EV}/calib_rl_{TAG}.csv --pre-real {PRE_WILD} --conf {EV}/confidence_{TAG}.json \
    --val {EV}/val_wildval_{TAG}.csv
bias = json.load(open(f'{EV}/confidence_{TAG}.json')).get('offset_bias_s', 0.0)
# check on TikTok A (18b): the correction only moves the offset, the auto / review decisions stay the same
f = f'{PERSIST}/wild_out/{TAG}/wild_results.csv'
if os.path.exists(f):
    e = np.array([float(r['err']) for r in csv.DictReader(open(f)) if r['case'] != 'mismatch' and r['err'] != ''])
    print(f'CHECK on TikTok A (18b, {len(e)} cases): within 1 frame {np.mean(np.abs(e) <= 1.0001):.3f} -> '
          f'{np.mean(np.abs(e + bias / 0.04) <= 1.0001):.3f}')
# 2. with the cleaner (only after 20e-A): real-life Calib clips scored again with the cleaner on
CE = f'{EV}/confidence_{TAG}_enh-{ENH}.json'
if os.path.exists(CE):
    !pip install -q nara_wpe loguru appdirs icecream dfnstream-py > /tmp/enh_pip.log 2>&1
    OUT = f'{EV}/calib_reallife_{TAG}_enh-{ENH}.csv'
    !python scripts/evaluate.py --pre {PRE_WILD} --split calib --ckpt {PERSIST}/checkpoints/{TAG}/best.pt \
        --syncnet third_party/syncnet_python {NOISE} --out {OUT} --per-speaker 100 --enhance {ENH}
    VAL = f'{EV}/val_wildval_{TAG}_enh-{ENH}.csv'
    !python scripts/fit_offset_bias.py --calib {OUT} --pre-real {PRE_WILD} --conf {CE} {('--val ' + VAL) if os.path.exists(VAL) else ''}
else:
    print('(no lines with the cleaner yet: run this cell again after 20e-A)')
print('Send Claude a screenshot of the lines above.')
""")

md("""
**20g · Practise the hard videos more (hard-example oversampling) (~3–4 h, GPU).** Same model and data as the final
model m1_mixclean_seed0, but during training the hard level C2 is shown half of the time (C0 25 %, C1 25 %, C2 50 %)
instead of a third. Nothing new is embedded (it re-packs the saved features). It then scores Val (real-life, movies,
GRID) and prints a verdict with the rule written BEFORE the result: keep it only if GRID Val mean Acc@1f is +1 point or
more AND real-life Val is not lower by more than 0.5 point. Only if it passes does it also fit its lines on Calib
(+4–8 h; run the cell again overnight, it continues). Run it on an account that is not running another step.
""")
code(r"""
import json, os
TAG0, TAG = 'm1_mixclean_seed0', 'm1_mixclean_hard_seed0'
EV = f'{PERSIST}/eval'
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
PRE_WILD = '/content/data/wild_proc/preprocessed.csv'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
RUN = f'{PERSIST}/checkpoints/{TAG}'
if not os.path.exists(f'{RUN}/best.pt'):
    for split in ['train', 'val']:                 # the same packed features as 19k (nothing new to embed)
        !python scripts/cache_embeddings.py --pre {' '.join(PRE_GRID)} {PRE_AVA} --exclude {EXC} --split {split} \
            --syncnet third_party/syncnet_python {NOISE} --out {PERSIST}/cache/{split} --packed /content/packed_mixclean/{split} --per-speaker 300 --seed 0
    !python scripts/train_head.py --train /content/packed_mixclean/train --val /content/packed_mixclean/val --out {RUN} --seed 0 --level-probs 0.25,0.25,0.5
if not os.path.exists(f'{RUN}/best.pt'):
    raise SystemExit('The model file was not created. Send Claude a screenshot of the lines above.')
CELLS = ['CAM_C0', 'CAM_C1', 'CAM_C2', 'VID_C0', 'VID_C1', 'VID_C2']
SETS = [('wildval', PRE_WILD), ('avaclean2', PRE_AVA), ('grid', ' '.join(PRE_GRID))]
for name, pre in SETS:
    out = f'{EV}/val_{name}_{TAG}'
    if not os.path.exists(f'{out}_report.json'):
        !python scripts/evaluate.py --pre {pre} --exclude {EXC} --split val --ckpt {RUN}/best.pt \
            --syncnet third_party/syncnet_python {NOISE} --out {out}.csv --per-speaker 100
        !python scripts/report.py --pred {out}.csv --out {out}_report > /dev/null
def mean_acc(tag, name):
    r = json.load(open(f'{EV}/val_{name}_{tag}_report.json'))['cells']
    return 100 * sum(r[c]['m1']['acc1f'] for c in CELLS if c in r) / sum(c in r for c in CELLS)
print('\n=== Acc@1f, final model vs hard-cases training ===')
print(f"{'Val set / model':36s}" + ''.join(f'{c:>9s}' for c in CELLS) + f"{'mean':>8s}")
for name, _ in SETS:
    for tag in [TAG0, TAG]:
        r = json.load(open(f'{EV}/val_{name}_{tag}_report.json'))['cells']
        print(f'{name + " / " + tag:36s}' + ''.join(f"{r[c]['m1']['acc1f']:9.3f}" if c in r else '        -' for c in CELLS) + f'{mean_acc(tag, name) / 100:8.3f}')
g = mean_acc(TAG, 'grid') - mean_acc(TAG0, 'grid')
w = mean_acc(TAG, 'wildval') - mean_acc(TAG0, 'wildval')
ok = g >= 1 and w >= -0.5
print(f'\nGRID Val {g:+.1f} points, real-life Val {w:+.1f} points -> KEEP: {"YES" if ok else "NO"} '
      '(rule: GRID +1 or more AND real-life not lower than -0.5)')
if ok:
    !python scripts/evaluate.py --pre {' '.join(PRE_GRID)} {PRE_AVA} --exclude {EXC} --split calib --ckpt {RUN}/best.pt \
        --syncnet third_party/syncnet_python {NOISE} --out {EV}/calib_{TAG}.csv --per-speaker 100
    !python scripts/fit_confidence.py --calib {EV}/calib_{TAG}.csv --out {EV}/confidence_{TAG}.json
    print('Lines fitted. Tell Claude: it then gets the real-life offset correction (20f) and the TikTok test (18b).')
print('Send Claude a screenshot of the table and the verdict.')
""")

md("""
## 20 · CREMA-D test set: download and crop (test only, ~2 h, GPU)
CREMA-D is never used for training or choosing anything: it is the cross-dataset test. Cropping it now
is allowed (nobody looks at results); it is **scored only after the freeze (25 Nov)**, in step 21.
10 clips per actor, 91 actors (seed 0). Downloads one actor at a time, saves one checked file per
actor to Drive (`processed/crema_proc_parts`). If Colab stops: START HERE, then this cell again.
""")
code(r"""
import os, random, subprocess, collections, csv
OUT = 'crema_proc'
PARTS = f'{PERSIST}/processed/{OUT}_parts'
RAW = '/content/raw_crema'
SENT = ['DFA', 'IOM', 'ITH', 'ITS', 'IWL', 'IWW', 'MTI', 'TAI', 'TIE', 'TSI', 'WSI']
EMO = ['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD']
URL = 'https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/VideoFlash'
!python scripts/grid_parts.py restore --data /content/data --name {OUT} --dest {PARTS}
def done():
    p = f'/content/data/{OUT}/preprocessed.csv'
    return collections.Counter(r['speaker'] for r in csv.DictReader(open(p))) if os.path.exists(p) else collections.Counter()
for actor in [str(a) for a in range(1001, 1092)]:
    if os.path.exists(f'{PARTS}/{actor}.tar'):
        continue                                   # finished before
    rng = random.Random(f'crema-{actor}-0')
    names = [f'{actor}_{s}_{e}_XX' for s, e in rng.sample([(s, e) for s in SENT for e in EMO], 10)]
    os.makedirs(f'{RAW}/{actor}', exist_ok=True)
    for n in names:
        f = f'{RAW}/{actor}/{n}.flv'
        if not os.path.exists(f) or os.path.getsize(f) < 20000:
            subprocess.run(['wget', '-q', '-O', f, f'{URL}/{n}.flv'])
        if os.path.exists(f) and os.path.getsize(f) < 20000:   # missing file, or a Git-LFS placeholder
            os.remove(f)
    got = len(os.listdir(f'{RAW}/{actor}'))
    print(actor, 'downloaded', got, 'of 10', flush=True)
    if got == 0:
        raise SystemExit('CREMA-D download failed (GitHub may be over its download limit). Send rabab/Claude a screenshot.')
    !python scripts/make_splits.py --crema-root {RAW}/{actor} --out /content/manifests_crema --seed 0 > /dev/null
    !python scripts/preprocess_grid.py --dataset crema-d --sources /content/manifests_crema/sources.csv --syncnet third_party/syncnet_python --out /content/data/{OUT}
    r = subprocess.run(['python', 'scripts/grid_parts.py', 'save', '--data', '/content/data', '--name', OUT,
                        '--speaker', actor, '--dest', PARTS], capture_output=True, text=True)
    print(r.stdout + r.stderr, flush=True)
    if r.returncode:
        raise SystemExit('Stopped: saving to Drive failed (see the message above).')
    !rm -rf {RAW}/{actor}
print('actors done:', len(done()), ' clips ok:', sum(done().values()))
!du -sh {PARTS}
""")

md("""
**20h · A better "can I trust this answer?" model (confidence estimator) (~5 min, CPU is enough, no GPU).** The tool's
offsets on real videos are mostly right, but its confidence is low, so almost everything goes to review (18b: 9 %
automatic). This fits the confidence model again on Calib (GRID + movies + real-life clips, the 19v predictions) with
two NEW inputs: does the face model's offset **agree** with SyncNet-alone's offset (within 1 frame), and by how many
frames do they differ. Same rule as always: 95 % of automatic decisions must be right on Calib. It then scores the saved
Val predictions with the current lines, the 19v real-life lines and the new ones, and prints a verdict with the rule
fixed on 22 Nov BEFORE the result: keep the new lines only if they sync MORE real-life Val pairs automatically AND stay
at least 95 % right when automatic on BOTH GRID Val and real-life Val. Nothing is retrained, nothing is replaced: the new
file is `eval/confidence_<model>_agree.json`. With the cleaner (ENH = 'dfn') it needs 20e-A, 20e-B and 20f done first.
""")
code(r"""
import json, os
TAG = 'm1_mixclean_seed0'
ENH = 'none'                                   # 'dfn' only if the cleaner is kept (after 20e-A, 20e-B and 20f)
EV = f'{PERSIST}/eval'
SUF = '' if ENH == 'none' else f'_enh-{ENH}'
if ENH == 'none':
    CAL = f'{EV}/calib_rl_{TAG}.csv'                                          # 19v: GRID + movies + real-life Calib
else:
    CAL = f'{EV}/calib_{TAG}{SUF}.csv,{EV}/calib_reallife_{TAG}{SUF}.csv'     # 20e-A + 20f, both with the cleaner
for f in CAL.split(','):
    if not os.path.exists(f):
        raise SystemExit(f'Missing {os.path.basename(f)}: run ' + ('19v' if ENH == 'none' else '20e-A and 20f') + ' first.')
NOW = f'{EV}/confidence_{TAG}{SUF}.json'
NEW = f'{EV}/confidence_{TAG}{SUF}_agree.json'
!python scripts/fit_confidence.py --calib {CAL} --out {NEW} --features m1_agree
c_now, c_new = json.load(open(NOW)), json.load(open(NEW))
for k in ('offset_bias_s', 'offset_bias_fit'):                 # keep the 20f timing fix with the new lines
    if k in c_now:
        c_new[k] = c_now[k]
json.dump(c_new, open(NEW, 'w'), indent=2)
CONFS = f'now={NOW} agree={NEW}'
if ENH == 'none' and os.path.exists(f'{EV}/confidence_{TAG}_rl.json'):
    CONFS += f' rl={EV}/confidence_{TAG}_rl.json'
VALS = ' '.join(f'{n}={EV}/val_{n}_{TAG}{SUF}.csv' for n in ['grid', 'wildval', 'avaclean2'] if os.path.exists(f'{EV}/val_{n}_{TAG}{SUF}.csv'))
print('\n=== Val: what the tool would decide, current lines vs new lines ===')
!python scripts/compare_confidence.py --conf {CONFS} --val {VALS} --verdict now,agree --out {EV}/compare_confidence_{TAG}{SUF}.json
print('\nauto share = right-file pairs synced automatically; auto right = automatic answers that are right (want >= 0.95);')
print('wrong auto = another clip\'s sound synced automatically (want 0). Send Claude a screenshot of the table and the VERDICT.')
""")

def _head_step(step, tag, extra, rule_doc, rule_code, build=None, also=(), calib=True):
    """build: code that creates {RUN}/best.pt instead of training (20u: the ensemble is only assembled)."""
    train = build or (r"""
if not os.path.exists(f'{RUN}/best.pt'):
    for split in ['train', 'val']:                 # the same packed features as 19k / 20g (nothing new to embed)
        !python scripts/cache_embeddings.py --pre {' '.join(PRE_GRID)} {PRE_AVA} --exclude {EXC} --split {split} \
            --syncnet third_party/syncnet_python {NOISE} --out {PERSIST}/cache/{split} --packed /content/packed_mixclean/{split} --per-speaker 300 --seed 0
    !python scripts/train_head.py --train /content/packed_mixclean/train --val /content/packed_mixclean/val --out {RUN} --seed 0 """ + extra + r"""
""")
    return r"""
import json, os, csv
TAG0, TAG = 'm1_mixclean_seed0', '""" + tag + r"""'
EV = f'{PERSIST}/eval'
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
PRE_WILD = '/content/data/wild_proc/preprocessed.csv'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
RUN = f'{PERSIST}/checkpoints/{TAG}'
TEACHER = f'{PERSIST}/checkpoints/{TAG0}/best.pt'
import torch                                      # (24 Nov) check the GPU FIRST: packing the features takes ~20 min
if not torch.cuda.is_available():
    raise SystemExit('NO GPU in this tab (checked before the slow packing, so nothing is lost). Run the GPU check cell '
                     'and send Claude a screenshot of what it prints.')
print('GPU:', torch.cuda.get_device_name(0))
if not os.path.exists(PRE_WILD):                 # (23 Nov) fail now, not after hours of training
    raise SystemExit('The real-life crops are not loaded (no wild_proc/preprocessed.csv). Run START HERE again; '
                     'if it still says no, send Claude a screenshot of the START STATUS lines.')
""" + train + r"""
if not os.path.exists(f'{RUN}/best.pt'):
    raise SystemExit('The model file was not created. Send Claude a screenshot of the lines above.')
CELLS = ['CAM_C0', 'CAM_C1', 'CAM_C2', 'VID_C0', 'VID_C1', 'VID_C2']
SETS = [('wildval', PRE_WILD), ('avaclean2', PRE_AVA), ('grid', ' '.join(PRE_GRID))]
for name, pre in SETS:                             # (26 Nov) always run: evaluate.py resumes the missing groups; a shell line that
    out = f'{EV}/val_{name}_{TAG}'                 # fails does NOT stop a notebook cell, so a stopped run left a partial report
    !python scripts/evaluate.py --pre {pre} --exclude {EXC} --split val --ckpt {RUN}/best.pt \
        --syncnet third_party/syncnet_python {NOISE} --out {out}.csv --per-speaker 100
    !python scripts/report.py --pred {out}.csv --out {out}_report > /dev/null
def mean_acc(tag, name):
    r = json.load(open(f'{EV}/val_{name}_{tag}_report.json'))['cells']
    return 100 * sum(r[c]['m1']['acc1f'] for c in CELLS if c in r) / sum(c in r for c in CELLS)
print('\n=== Acc@1f, final model vs """ + step + r""" ===')
print(f"{'Val set / model':40s}" + ''.join(f'{c:>9s}' for c in CELLS) + f"{'mean':>8s}")
for name, _ in SETS:
    for tag in [TAG0, """ + repr(list(also))[1:-1] + (", " if also else "") + r"""TAG]:
        r = json.load(open(f'{EV}/val_{name}_{tag}_report.json'))['cells']
        print(f'{name + " / " + tag:40s}' + ''.join(f"{r[c]['m1']['acc1f']:9.3f}" if c in r else '        -' for c in CELLS) + f'{mean_acc(tag, name) / 100:8.3f}')
g = mean_acc(TAG, 'grid') - mean_acc(TAG0, 'grid')
w = mean_acc(TAG, 'wildval') - mean_acc(TAG0, 'wildval')
def _n(tag, name):
    return len({r['clip'] for r in csv.DictReader(open(f'{EV}/val_{name}_{tag}.csv'))})
_diff = [(n, _n(TAG0, n), _n(TAG, n)) for n, _ in SETS if _n(TAG0, n) != _n(TAG, n)]
""" + rule_code + r"""
if _diff:                                          # (25 Nov) never judge two heads on different clips
    ok = False
    for _n_, _a, _b in _diff:
        _fix = 'This head file is incomplete (a run stopped): run this cell again, it continues.' if _b < _a else 'Run step 20w, then this cell again.'
        print(f'WARNING {_n_}: the final head file has {_a} clips, this head {_b}: NOT the same clips, so no verdict. {_fix}')
print(f'\nGRID Val {g:+.1f} points, real-life Val {w:+.1f} points -> KEEP: {"YES" if ok else "NO"} (rule: """ + rule_doc + r""")')
""" + (r"""if ok:
    !python scripts/evaluate.py --pre {' '.join(PRE_GRID)} {PRE_AVA} --exclude {EXC} --split calib --ckpt {RUN}/best.pt \
        --syncnet third_party/syncnet_python {NOISE} --out {EV}/calib_{TAG}.csv --per-speaker 100
    !python scripts/fit_confidence.py --calib {EV}/calib_{TAG}.csv --out {EV}/confidence_{TAG}.json
    print('Lines fitted. Tell Claude: it then gets the real-life offset correction (20f) and the TikTok test (18b).')
""" if calib else "") + r"""print('Send Claude a screenshot of the table and the verdict.')
"""


md("""
**20j · A smaller copy of the model (knowledge distillation) (~3 h, GPU).** The professor asked for a lighter model.
A new head with half the width (**hidden = 64**, about 33 thousand parameters instead of 107 thousand) is trained on the
same features, and it learns from two things: the true answers AND the final model's own answers (the **teacher**;
the loss mixes both half and half, temperature 2). Smaller means faster on a phone or a website. Rule written BEFORE the
result: keep it only if its Val mean Acc@1f is at most 0.5 point below the final model on BOTH GRID and real-life Val
(it may also be better). Only if it passes does it fit its own lines on Calib (+4–8 h; run the cell again, it continues).
""")
code(_head_step('the small distilled head', 'm1_mixclean_small_seed0',
                '--hidden 64 --teacher {TEACHER} --distill-alpha 0.5 --distill-t 2',
                'GRID and real-life each not lower than -0.5',
                "ok = g >= -0.5 and w >= -0.5\nimport torch\nprint('parameters:', sum(v.numel() for v in torch.load(f'{RUN}/best.pt', map_location='cpu')['model'].values()))"))

md("""
**20j-2 · Is the small head also as good as the final model when it makes real decisions? (~2.5 h, GPU, no training).**
20j said KEEP on Validation (GRID −0.1 point, real-life −0.1 point). This checks the rest of the chain with the SAME recipe the final
model uses: (1) score the Calib clips again with the small head (GRID + movies + real-life Calib, as 19v) and measure its
timing offset (20f) on the real-life ones; (2) run the TikTok A test (18b: known shifts + another clip's sound) with the small
head's own lines and timing fix. **Rule written BEFORE the result:** the small head replaces the final model in the
freeze only if on TikTok A its "within 1 frame" is not lower than the final model's (with the same timing fix) by more than
one case (0.023), AND another clip's sound is never synced automatically (1.00). Otherwise the final model stays, and the
small head is reported as the lighter option that matched on Validation. If Colab stops: START HERE, then this cell again
(finished parts are skipped).
""")
_DECISION_TEMPLATE = r"""
import os, glob, json, csv
import numpy as np
TAG0, TAG = 'm1_mixclean_seed0', '@TAG@'
PRE_AVA = '/content/data/ava_proc/preprocessed.csv'
PRE_WILD = '/content/data/wild_proc/preprocessed.csv'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
EV, WIN, WOUT = f'{PERSIST}/eval', f'{PERSIST}/wild_in', f'{PERSIST}/wild_out'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
import torch
if not torch.cuda.is_available():
    raise SystemExit('NO GPU in this tab. Runtime -> Change runtime type -> T4 GPU -> Save, then START HERE and this cell again.')
for f in (f'{PERSIST}/checkpoints/{TAG}/best.pt', f'{EV}/confidence_{TAG}.json', f'{EV}/val_wildval_{TAG}.csv'):
    if not os.path.exists(f):
        raise SystemExit(f'Missing {f}: run @STEP@ first (it must say KEEP: YES).')
if not os.path.exists(PRE_WILD):
    raise SystemExit('The real-life crops are not loaded (no wild_proc/preprocessed.csv). Run START HERE again.')
VIDS = sorted(f for f in glob.glob(f'{WIN}/*') if f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv', '.webm')))
if len(VIDS) < 2:
    raise SystemExit('The TikTok group A clips are not in MyDrive/autosync/wild_in.')
# 1. Calib scored with GRID + movies + real-life clips, then the timing offset on the real-life ones (20f)
CAL = f'{EV}/calib_rl_{TAG}.csv'
ALL = f"{' '.join(PRE_GRID)} {PRE_AVA} {PRE_WILD}"
!python scripts/evaluate.py --pre {ALL} --exclude {EXC} --split calib --ckpt {PERSIST}/checkpoints/{TAG}/best.pt \
    --syncnet third_party/syncnet_python {NOISE} --out {CAL} --per-speaker 100
!python scripts/fit_offset_bias.py --calib {CAL} --pre-real {PRE_WILD} --conf {EV}/confidence_{TAG}.json --val {EV}/val_wildval_{TAG}.csv
# 2. TikTok A with this head, its own lines and its own timing fix
vids = ' '.join(f'"{v}"' for v in VIDS)
!python scripts/wild_test.py --videos {vids} --syncnet third_party/syncnet_python \
    --ckpt {PERSIST}/checkpoints/{TAG}/best.pt --conf {EV}/confidence_{TAG}.json --out {WOUT}/{TAG} --max-seconds 20
# 3. the same numbers for the final model: its saved TikTok A rows + its timing fix (the rows were made without it)
bias0 = json.load(open(f'{EV}/confidence_{TAG0}.json')).get('offset_bias_s', 0.0)
rows0 = [r for r in csv.DictReader(open(f'{WOUT}/{TAG0}/wild_results.csv'))]
sh0 = [r for r in rows0 if r['case'] != 'mismatch' and r['err'] != '']
def applied(r):                                   # the timing fix a saved case already had (0 for the older rows)
    f = f"{WOUT}/{TAG0}/{r['video']}/{r['case']}/report.json"
    return float(json.load(open(f)).get('offset_bias_s', 0.0)) if os.path.exists(f) else 0.0
w0 = float(np.mean([abs(float(r['err']) + (bias0 - applied(r)) / 0.04) <= 1.0001 for r in sh0]))
mm0 = [r for r in rows0 if r['case'] == 'mismatch']
s1 = json.load(open(f'{WOUT}/{TAG}/wild_summary.json'))
print('\n=== TikTok group A: final model vs @LABEL@ (both with their timing fix) ===')
print(f"{'model':28s} {'within 1 frame':>15s} {'(relative)':>11s} {'auto-synced':>12s} {'wrong sound not synced':>23s}")
s0 = json.load(open(f'{WOUT}/{TAG0}/wild_summary.json'))
print(f"{TAG0:28s} {w0:15.3f} {s0['within_1f_rel']:11.3f} {s0['auto']:12.3f} {np.mean([r['status'] != 'auto' for r in mm0]):23.2f}")
print(f"{TAG:28s} {s1['within_1f']:15.3f} {s1['within_1f_rel']:11.3f} {s1['auto']:12.3f} {s1['mismatch_not_auto']:23.2f}")
ok = s1['within_1f'] >= w0 - 0.023 - 1e-9 and s1['mismatch_not_auto'] >= 0.999
print(f"\n@VERDICT@: {'YES' if ok else 'NO'} "
      '(rule: within 1 frame not lower by more than one case AND wrong sound never synced)')
print('Send Claude a screenshot of the lines above.')
"""


def _decision_cell(tag, step, label, verdict):
    return (_DECISION_TEMPLATE.replace('@TAG@', tag).replace('@STEP@', step)
            .replace('@LABEL@', label).replace('@VERDICT@', verdict))


code(_decision_cell('m1_mixclean_small_seed0', '20j', 'the small head', 'SMALL HEAD REPLACES THE FINAL MODEL IN THE FREEZE'))

md("""
**20j-3 · Is the small head really as good as the final head on Validation? A paired test (~1 min, CPU is enough).** The
final head has 107,553 parameters, the professor's checklist says under 100k, and the small head has 33,313. Both were scored on the
SAME Val cases (same offsets and damages, fixed seeds), so each case can be compared directly. This prints, for every Val set,
the difference (small − final) in Acc@1f with a **95 % bootstrap confidence interval** that resamples clips, and an exact
McNemar test as a rough guide. **Rule written BEFORE the output:** the small head counts as "not worse" if the lower end of
the interval is not below −1 point on BOTH real-life Val and GRID Val. It only informs the freeze choice (Sun 29 Nov).
""")
code(r"""
import os, json
TAG0, TAG = 'm1_mixclean_seed0', 'm1_mixclean_small_seed0'
EV = f'{PERSIST}/eval'
PAIRS = ' '.join(f'--pair {n}={EV}/val_{n}_{TAG0}.csv,{EV}/val_{n}_{TAG}.csv' for n in ['grid', 'wildval', 'avaclean2']
                 if os.path.exists(f'{EV}/val_{n}_{TAG0}.csv') and os.path.exists(f'{EV}/val_{n}_{TAG}.csv'))
if not PAIRS:
    raise SystemExit('The Val files of both heads are missing in eval/: run 20j first.')
!python scripts/compare_models.py --names final small {PAIRS} --margin 0.01 --out {EV}/compare_final_vs_small
r = json.load(open(f'{EV}/compare_final_vs_small.json'))
ok = all(r[n]['non_inferior'] for n in ('grid', 'wildval') if n in r)
print(f"\nSMALL HEAD NOT WORSE THAN THE FINAL HEAD ON REAL-LIFE AND GRID VAL (within 1 point): {'YES' if ok else 'NO'}")
print('Send Claude a screenshot of the table and this line.')
""")

md("""
**20k · Easy first, then hard (curriculum learning) + focal loss (~3–4 h, GPU).** Same model and data as the final
model. For the first 3 epochs it only sees the easy level C0, then 3 epochs of C0 + C1, then all levels (a
**curriculum**). The **focal loss** gives less weight to examples the model already gets right, so the training time goes to
the hard ones. Rule written BEFORE the result (same as 20g): keep it only if GRID Val mean Acc@1f is +1 point or more
AND real-life Val is not lower than −0.5 point. Run it on the account that is NOT running 20j.
""")
code(_head_step('curriculum + focal loss', 'm1_mixclean_cf_seed0', '--curriculum 9 --focal-gamma 2',
                'GRID +1 or more AND real-life not lower than -0.5', 'ok = g >= 1 and w >= -0.5'))

md("""
**20m · Separate thresholds for videos with and without their own sound (~5 min, CPU is enough).** The tool works in
two modes: **CAM** (the video has its own camera sound, which helps a lot) and **VID** (silent video, harder). Today one
set of thresholds is used for both. This fits one confidence model per mode on Calib (the same 19v predictions as 20h),
then scores the saved Val predictions with both and prints a verdict with the 20h rule fixed BEFORE the result: keep the
per-mode lines only if they sync MORE real-life Val pairs automatically AND stay at least 95 % right when automatic on
BOTH GRID and real-life Val. Nothing is retrained or replaced: the new file is `eval/confidence_<model>_mode.json`.
""")
code(r"""
import json, os
TAG = 'm1_mixclean_seed0'
EV = f'{PERSIST}/eval'
CAL = f'{EV}/calib_rl_{TAG}.csv'                                  # 19v: GRID + movies + real-life Calib
if not os.path.exists(CAL):
    raise SystemExit('Missing calib_rl file: run 19v first.')
NOW = f'{EV}/confidence_{TAG}.json'
NEW = f'{EV}/confidence_{TAG}_mode.json'
!python scripts/fit_confidence.py --calib {CAL} --out {NEW} --per-mode
c_now, c_new = json.load(open(NOW)), json.load(open(NEW))
for k in ('offset_bias_s', 'offset_bias_fit'):                 # keep the 20f timing fix with the new lines
    if k in c_now:
        c_new[k] = c_now[k]
json.dump(c_new, open(NEW, 'w'), indent=2)
VALS = ' '.join(f'{n}={EV}/val_{n}_{TAG}.csv' for n in ['grid', 'wildval', 'avaclean2'] if os.path.exists(f'{EV}/val_{n}_{TAG}.csv'))
print('\n=== Val: one set of thresholds vs one per mode ===')
!python scripts/compare_confidence.py --conf now={NOW} mode={NEW} --val {VALS} --verdict now,mode --out {EV}/compare_confidence_{TAG}_mode.json
print('Send Claude a screenshot of the table and the VERDICT.')
""")

md("""
**20t · The big experiment: an attention head that looks at the whole window (Fri 27 – Sat 28, GPU, about 4–8 h:
this model has never been trained here, so the time is a guess).** The current head reads the SyncNet similarities with
two small convolutions, so each step only sees about 9 neighbouring steps. The new head (a small **Transformer encoder**,
2 layers, 4 attention heads) lets every step look at every other step of the window (**self-attention**), so lip movements
far apart in time can be combined. Same SyncNet features and same training data as the final model, so only the head
changes and the comparison is fair. Rule written BEFORE the result (same as 20g): keep it only if GRID Val mean Acc@1f is
+1 point or more AND real-life Val is not lower than −0.5 point. If it passes, it fits its own lines on Calib (+4–8 h;
run the cell again, it continues). If Colab stops: START HERE, then this cell again (training continues from the last epoch).
""")
code(_head_step('the attention (Transformer) head', 'm1_mixclean_attn_seed0',
                '--arch transformer --layers 2 --heads 4 --lr 2e-4',
                'GRID +1 or more AND real-life not lower than -0.5', 'ok = g >= 1 and w >= -0.5'))

md("""
**20t-2 · Does the attention head also hold up when it makes real decisions? (~2.5 h, GPU, no training).** 20t passed on
Validation (GRID +1.6 points, real-life +0.1, movies +3.4). This is the same check that 20j-2 did for the small head:
(1) score the Calib clips again with the attention head (GRID + movies + real-life Calib) and measure its timing offset
(20f) on the real-life ones; (2) run the TikTok A test (known shifts + another clip's sound) with the attention head's own
lines and timing fix. **Rule written BEFORE the result (same as 20j-2):** the attention head replaces the final model in the
freeze only if on TikTok A its "within 1 frame" is not lower than the final model's (with the same timing fix) by more
than one case (0.023), AND another clip's sound is never synced automatically (1.00). Run it on an account that is not
running another step. If Colab stops: START HERE, then this cell again (finished parts are skipped).
""")
code(_decision_cell('m1_mixclean_attn_seed0', '20t', 'the attention head', 'ATTENTION HEAD REPLACES THE FINAL MODEL IN THE FREEZE'))

md("""
**20t-3 · Does the attention head gain again with another random start? (second seed) (~2–3 h, GPU, Val only).** 20t was trained
once (**seed 0**). One run can be lucky. This trains the same attention head again with **seed 1** (a different random start and a
different order of the examples; the data and the model are identical) and scores Val the same way. It does not fit lines on
Calib. The rule is the same as in 20t, written BEFORE the result: GRID Val mean Acc@1f +1 point or more over the final model AND
real-life Val not lower than −0.5 point. "KEEP: YES" here only means the gain **replicates**. The table also lists seed 0, and
the last lines print the average of the two seeds. Run it on an account that is not running another step.
""")
code(_head_step('the attention head, second seed (seed 1)', 'm1_mixclean_attn_seed1',
                '--arch transformer --layers 2 --heads 4 --lr 2e-4 --seed 1',
                'GRID +1 or more AND real-life not lower than -0.5',
                """ok = g >= 1 and w >= -0.5
_s0, _s1 = 'm1_mixclean_attn_seed0', TAG
print('\\n=== Attention head, average of the two seeds (points over the final model) ===')
for _n in ('grid', 'wildval', 'avaclean2'):
    if os.path.exists(f'{EV}/val_{_n}_{_s0}_report.json'):
        _f, _a, _b = mean_acc(TAG0, _n), mean_acc(_s0, _n), mean_acc(_s1, _n)
        print(f'{_n:10s} final {_f:5.1f} | seed 0 {_a:5.1f} ({_a - _f:+.1f}) | seed 1 {_b:5.1f} ({_b - _f:+.1f}) | average {(_a + _b) / 2:5.1f} ({(_a + _b) / 2 - _f:+.1f})')""",
                also=('m1_mixclean_attn_seed0',), calib=False))

md("""
**20t-4 · Is the attention head really better on Validation? A paired test (~1 min, CPU is enough).** Same idea as 20j-3: both
heads were scored on the SAME Val cases, so each case can be compared directly. This prints the difference (attention − final) in Acc@1f
for every Val set with a **95 % bootstrap confidence interval** that resamples clips (GRID has several clips per speaker, so its
interval is a little too narrow). **Rule written BEFORE the output:** the attention head counts as "really better" if the lower end
of the interval is above 0 on GRID Val AND not below −1 point on real-life Val. It only informs the freeze choice (Sun 29 Nov).
""")
code(r"""
import os, json
TAG0, TAG = 'm1_mixclean_seed0', 'm1_mixclean_attn_seed0'
EV = f'{PERSIST}/eval'
PAIRS = ' '.join(f'--pair {n}={EV}/val_{n}_{TAG0}.csv,{EV}/val_{n}_{TAG}.csv' for n in ['grid', 'wildval', 'avaclean2']
                 if os.path.exists(f'{EV}/val_{n}_{TAG0}.csv') and os.path.exists(f'{EV}/val_{n}_{TAG}.csv'))
if not PAIRS:
    raise SystemExit('The Val files of both heads are missing in eval/: run 20t first.')
!python scripts/compare_models.py --names final attention {PAIRS} --margin 0.01 --out {EV}/compare_final_vs_attn
r = json.load(open(f'{EV}/compare_final_vs_attn.json'))
better = r['grid']['overall']['ci95'][0] > 0 and r['wildval']['non_inferior']
print(f"\nATTENTION HEAD REALLY BETTER ON GRID VAL AND NOT WORSE ON REAL-LIFE VAL: {'YES' if better else 'NO'}")
print('Send Claude a screenshot of the table and this line.')
""")

md("""
**20v · Do all the Val files cover the same clips? (~1 min, CPU is enough).** The heads were scored in different Colab sessions.
The paired test of 20j-3 found only 200 clips in common on GRID Val, but the GRID Val set has 300 clips. If one file covers fewer
clips, the Val reports are not on the same clips, and a difference of 1 or 2 points between two heads can come from the clips and not
from the head. This prints, for every Val set and every head, the number of clips (for GRID also the speakers), the Acc@1f on its own
clips, and the Acc@1f on the clips that **every** file has. No rule: it only tells us which numbers can be compared.
""")
code(r"""
import os
TAGS = ['m1_mixclean_seed0', 'm1_mixclean_small_seed0', 'm1_mixclean_hard_seed0', 'm1_mixclean_cf_seed0',
        'm1_mixclean_ens_seed0', 'm1_mixclean_attn_seed0', 'm1_mixclean_attn_seed1']
!python scripts/val_coverage.py --eval-dir {PERSIST}/eval --tags {' '.join(TAGS)}
print('Send Claude a screenshot of ALL the lines above.')
""")

md("""
**20w · Score the final head on ALL 300 GRID Val clips and re-judge the earlier rules (~30–40 min, GPU).** 20v found that the
final head's GRID Val file has only 200 clips (speakers s13 and s9), while every other head was scored on 300 (s13, s5, s9).
Speaker s5 is easier for every head, so each head looked about 1 point better than the final one just because it was
scored on s5. This scores the final head again on the full GRID Val with exactly the same command and fixed seeds as the other heads
(so every case is identical), keeps the old 200-clip files in `eval/old_200clips/`, puts the 300-clip files in their place, and prints
the verdicts of 20g, 20k, 20j, 20t and 20u again. **The rules are NOT changed** (written before any result): 20g, 20k, 20t, 20u keep
if GRID Val mean Acc@1f is +1 point or more AND real-life Val is not lower than −0.5; 20j (the small head) is "not worse" if GRID and
real-life are each not lower than −0.5. Only the clips the final head is measured on are fixed. If Colab stops: START HERE, then this cell
again (it continues).
""")
code(r"""
import os, csv, json, shutil
import torch
if not torch.cuda.is_available():
    raise SystemExit('NO GPU in this tab. Runtime -> Change runtime type -> T4 GPU -> Save, then START HERE and this cell again.')
TAG0 = 'm1_mixclean_seed0'
EV = f'{PERSIST}/eval'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
RUN = f'{PERSIST}/checkpoints/{TAG0}'
OLD, NEW = f'{EV}/val_grid_{TAG0}', f'{EV}/val_grid_{TAG0}_300'
CELLS = ['CAM_C0', 'CAM_C1', 'CAM_C2', 'VID_C0', 'VID_C1', 'VID_C2']
def n_clips(path):
    return len({r['clip'] for r in csv.DictReader(open(path))})
REF = f'{EV}/val_grid_m1_mixclean_attn_seed0.csv'          # a head that was scored on all 300 clips
if not os.path.exists(REF):
    raise SystemExit('The attention head file is missing: nothing to compare the clip count with. Tell Claude.')
if not os.path.exists(f'{OLD}_report.json'):
    raise SystemExit('The final head Val file is missing. Tell Claude.')
os.makedirs(f'{EV}/old_200clips', exist_ok=True)
if n_clips(f'{OLD}.csv') < n_clips(REF):                    # keep the old 200-clip files once, before they are replaced
    for ext in ('.csv', '_report.json', '_report.md'):
        if os.path.exists(OLD + ext) and not os.path.exists(f'{EV}/old_200clips/val_grid_{TAG0}{ext}'):
            shutil.copy(OLD + ext, f'{EV}/old_200clips/val_grid_{TAG0}{ext}')
    !python scripts/evaluate.py --pre {' '.join(PRE_GRID)} --exclude {EXC} --split val --ckpt {RUN}/best.pt \
        --syncnet third_party/syncnet_python {NOISE} --out {NEW}.csv --per-speaker 100
    if n_clips(NEW + '.csv') != n_clips(REF):
        raise SystemExit(f'Not finished: {n_clips(NEW + ".csv")} of {n_clips(REF)} clips. Run this cell again (it continues).')
    !python scripts/report.py --pred {NEW}.csv --out {NEW}_report > /dev/null
    for ext in ('.csv', '_report.json', '_report.md'):      # the 300-clip files replace the 200-clip ones for every later cell
        shutil.copy(NEW + ext, OLD + ext)
    print('final head GRID Val replaced: now', n_clips(OLD + '.csv'), 'clips (old files in eval/old_200clips)')
else:
    print('the final head GRID Val file already has', n_clips(f'{OLD}.csv'), 'clips: nothing to redo')
def mean_acc(tag, name):
    r = json.load(open(f'{EV}/val_{name}_{tag}_report.json'))['cells']
    return 100 * sum(r[c]['m1']['acc1f'] for c in CELLS if c in r) / sum(c in r for c in CELLS)
HEADS = [('20g hard cases', 'm1_mixclean_hard_seed0', 'big'), ('20k curriculum + focal', 'm1_mixclean_cf_seed0', 'big'),
         ('20t attention', 'm1_mixclean_attn_seed0', 'big'), ('20u ensemble', 'm1_mixclean_ens_seed0', 'big'),
         ('20j small head', 'm1_mixclean_small_seed0', 'small')]
print(f"\nfinal head, mean Acc@1f on {n_clips(OLD + '.csv')} GRID clips: {mean_acc(TAG0, 'grid'):.1f}   real-life: {mean_acc(TAG0, 'wildval'):.1f}")
print(f"{'step / head':26s} {'GRID':>6s} {'(diff)':>8s} {'real-life':>10s} {'(diff)':>8s}  verdict (rule unchanged)")
for label, tag, kind in HEADS:
    if not os.path.exists(f'{EV}/val_grid_{tag}_report.json'):
        print(f'{label:26s} (no GRID Val file)'); continue
    g = mean_acc(tag, 'grid') - mean_acc(TAG0, 'grid')
    w = mean_acc(tag, 'wildval') - mean_acc(TAG0, 'wildval')
    ok = (g >= -0.5 and w >= -0.5) if kind == 'small' else (g >= 1 and w >= -0.5)
    print(f"{label:26s} {mean_acc(tag, 'grid'):6.1f} {g:+8.1f} {mean_acc(tag, 'wildval'):10.1f} {w:+8.1f}  {'KEEP: YES' if ok else 'KEEP: NO'}")
print('Send Claude a screenshot of the table.')
""")

md("""
**20y · A head just under the professor's 100k limit (width 120, 96,033 parameters) (~3–4 h, GPU).** The final head has 107,553
parameters (hidden = 128), 7.5 % over the limit; the half-width head of 20j (33,313) was too small. The number of parameters of
this head is 5·h² + 200·h + 33, so **hidden = 120 gives 96,033**. It is trained on the SAME packed features with the SAME recipe as the
final head (same seed, same data, no teacher, nothing else changed), then scored on the same Val clips (300 GRID clips, real-life,
movies). **Rule written BEFORE the result (the same rule the small and the attention head were judged by):** it passes the
Validation step only if GRID and real-life Val mean Acc@1f are each not lower than the final's by more than 0.5 point. The cell
then fits its own lines on Calib (+4–8 h on its own; run the cell again, it continues). Limit to state: the final head's seeds
differ by up to about 0.5 point on single cells (19i), so a difference this small cannot be told from seed noise on one run.
""")
code(_head_step('the width-120 head', 'm1_mixclean_w120_seed0', '--hidden 120',
                'GRID and real-life each not lower than -0.5',
                "ok = g >= -0.5 and w >= -0.5\nimport torch\n"
                "n_par = sum(v.numel() for v in torch.load(f'{RUN}/best.pt', map_location='cpu')['model'].values())\n"
                "print('parameters:', n_par, '(limit 100000)')\n"
                "if n_par >= 100000:\n    ok = False"))

md("""
**20y-2 · Is the width-120 head also as good as the final model when it makes real decisions? (~2.5 h, GPU, no training).** Same
check as 20j-2 and 20t-2, with the SAME rule written before the result: the width-120 head replaces the final model in the freeze
only if on TikTok A (11 clips x 4 shifts) its "within 1 frame" is not lower than the final model's (same timing fix) by more
than one case (0.023), AND another clip's sound is never synced automatically (1.00). One clip counts as 4 cases, so this rule is
strict on purpose: it is not loosened after two earlier heads missed it by exactly one clip. Run it only if 20y says KEEP: YES.
""")
code(_decision_cell('m1_mixclean_w120_seed0', '20y', 'the width-120 head', 'WIDTH-120 HEAD REPLACES THE FINAL MODEL IN THE FREEZE'))

md("""
**20y-3 · A second seed of the width-120 head (~3 h, GPU; INFORMATION ONLY).** The same head, data and recipe as 20y, but
`--seed 1`. It shows how much a result moves just because of the random start (19i: single cells differed by up to 0.5 point between
seeds). **Written BEFORE any result: the decision about the freeze uses seed 0 (20y, 20y-2) only. This run never rescues a
failing seed 0, and it is not used to pick the better of two seeds.** It is reported next to seed 0 (mean and difference) and
no confidence lines are fitted for it. Run it on the account that is NOT running 20y.
""")
code(_head_step('the width-120 head, second seed', 'm1_mixclean_w120_seed1', '--hidden 120 --seed 1',
                'INFORMATION ONLY, the decision uses seed 0',
                "ok = g >= -0.5 and w >= -0.5\nimport torch\n"
                "n_par = sum(v.numel() for v in torch.load(f'{RUN}/best.pt', map_location='cpu')['model'].values())\n"
                "print('parameters:', n_par, '(limit 100000)')\n"
                "if n_par >= 100000:\n    ok = False",
                calib=False).replace('-> KEEP: ', '-> SAME RULE MET (information only; the decision uses seed 0): ')
     .replace('--out {RUN} --seed 0 --hidden 120 --seed 1', '--out {RUN} --seed 1 --hidden 120'))

md("""
**20z · Window vote on long tracks (inference only, no training; first a 5-minute test, then ~1-2 h, GPU).** The normal search scores a
whole track at once. When its first coarse guess is wrong (seconds away), nothing later repairs it. The **vote** repeats the same
search on 10 s pieces of the track (step 5 s) and keeps the offset most pieces agree on. Validation clips are only 3 to 5 s long, so
this is tested on the real-life Val videos **joined back into 10 to 30 s tracks** (the length of real use), each with synthetic recorders
(levels C0/C1/C2, modes VID/CAM) at a known offset. Every case is scored twice on the same embeddings: normal and with the vote
(paired). **Rule written BEFORE any result (25 Nov):** keep the vote only if Acc@1f over all cases is at least **+1.0 point** above the
normal search AND the cases it fixes are at least **twice** the cases it breaks, with at least **100** paired cases. If the vote and the
normal answer disagree, the output is the vote's offset and the result goes to **review** (never automatic). 15 s pieces are only
reported. Hard stop: Friday 27 Nov 12:00; no clear pass means dropped. **20z-1** is the 5-minute test on 3 tracks: it only checks that
nothing crashes (its numbers mean nothing).
""")
_VOTE_CELL = r"""
import os
import torch
if not torch.cuda.is_available():
    raise SystemExit('NO GPU in this tab. Runtime -> Change runtime type -> L4 -> Save, then START HERE and this cell again.')
PRE_WILD = '/content/data/wild_proc/preprocessed.csv'
EXC = f'{PERSIST}/manifests/ava_exclude_clean.txt'
NOISE = '--musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs'
TAG0 = 'm1_mixclean_seed0'                         # the final head: the vote changes only the search, not the model
OUT = f'{PERSIST}/eval/vote_val@SUFFIX@.csv'
if not os.path.exists(PRE_WILD):
    raise SystemExit('The real-life crops are not loaded (no wild_proc/preprocessed.csv). Run START HERE again.')
!python scripts/vote_eval.py --pre {PRE_WILD} --exclude {EXC} --ckpt {PERSIST}/checkpoints/{TAG0}/best.pt \
    --syncnet third_party/syncnet_python {NOISE} --out {OUT} @LIMIT@
print('Send Claude a screenshot of ALL the lines above.')
"""
code(_VOTE_CELL.replace('@SUFFIX@', '_smoke').replace('@LIMIT@', '--limit 3'))

md("""
**20z-2 · The window vote on ALL the long Val tracks (~1-2 h, GPU).** Same cell without `--limit`. It writes
`eval/vote_val.csv`, one row per paired case, and prints the table and the line `WINDOW VOTE KEPT: YES/NO` (the rule above).
If Colab stops: START HERE, then this cell again (finished tracks are skipped). Run 20z-1 first.
""")
code(_VOTE_CELL.replace('@SUFFIX@', '').replace('@LIMIT@', ''))

md("""
**20z-3 · The vote as a safety check on TikTok A (~2.5 h, GPU; only if 20z-2 says KEEP: YES).** The final tool with `--vote` on the
11 TikTok A clips (4 known shifts + another clip's sound). TikTok A is our development set, so this is only a check. **Rule written
BEFORE the result:** within 1 frame must not be lower than the final model's by more than one case (0.023), and another clip's sound must
never be synced automatically (1.00). Also printed: how many cases the vote fixed and broke, and how many answers are more than 1 s away.
""")
code(r"""
import os, glob, json, csv
import numpy as np
import torch
if not torch.cuda.is_available():
    raise SystemExit('NO GPU in this tab. Runtime -> Change runtime type -> L4 -> Save, then START HERE and this cell again.')
TAG0 = 'm1_mixclean_seed0'
EV, WIN, WOUT = f'{PERSIST}/eval', f'{PERSIST}/wild_in', f'{PERSIST}/wild_out'
for f in (f'{PERSIST}/checkpoints/{TAG0}/best.pt', f'{EV}/confidence_{TAG0}.json', f'{WOUT}/{TAG0}/wild_results.csv'):
    if not os.path.exists(f):
        raise SystemExit(f'Missing {f}. Tell Claude.')
VIDS = sorted(f for f in glob.glob(f'{WIN}/*') if f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv', '.webm')))
if len(VIDS) < 2:
    raise SystemExit('The TikTok group A clips are not in MyDrive/autosync/wild_in.')
vids = ' '.join(f'"{v}"' for v in VIDS)
!python scripts/wild_test.py --videos {vids} --syncnet third_party/syncnet_python \
    --ckpt {PERSIST}/checkpoints/{TAG0}/best.pt --conf {EV}/confidence_{TAG0}.json --out {WOUT}/{TAG0}_vote --max-seconds 20 --vote
# the final model's saved TikTok A rows (made without the timing fix): add the fix, as 20y-2 / 20t-2 do
bias0 = json.load(open(f'{EV}/confidence_{TAG0}.json')).get('offset_bias_s', 0.0)
rows0 = [r for r in csv.DictReader(open(f'{WOUT}/{TAG0}/wild_results.csv'))]
def applied(r):
    f = f"{WOUT}/{TAG0}/{r['video']}/{r['case']}/report.json"
    return float(json.load(open(f)).get('offset_bias_s', 0.0)) if os.path.exists(f) else 0.0
def err0(r):
    return float(r['err']) + (bias0 - applied(r)) / 0.04
sh0 = [r for r in rows0 if r['case'] != 'mismatch' and r['err'] != '']
w0 = float(np.mean([abs(err0(r)) <= 1.0001 for r in sh0]))
mm0 = [r for r in rows0 if r['case'] == 'mismatch']
rows1 = [r for r in csv.DictReader(open(f'{WOUT}/{TAG0}_vote/wild_results.csv'))]
s1 = json.load(open(f'{WOUT}/{TAG0}_vote/wild_summary.json'))
by0 = {(r['video'], r['case']): r for r in sh0}
fixed = broken = far0 = far1 = 0
for r1 in rows1:
    k = (r1['video'], r1['case'])
    if r1['case'] == 'mismatch' or r1['err'] == '' or k not in by0:
        continue
    a0, a1 = abs(err0(by0[k])) <= 1.0001, abs(float(r1['err'])) <= 1.0001
    fixed += int((not a0) and a1); broken += int(a0 and not a1)
    far0 += int(abs(err0(by0[k])) > 25); far1 += int(abs(float(r1['err'])) > 25)
reviews = sum(1 for r in rows1 if r['case'] != 'mismatch' and r['status'] == 'review')
print('\n=== TikTok group A: final model, normal search vs with the window vote ===')
print(f"{'':28s} {'within 1 frame':>15s} {'auto-synced':>12s} {'wrong sound not synced':>23s}")
print(f"{'normal (saved, + timing fix)':28s} {w0:15.3f} {'-':>12s} {np.mean([r['status'] != 'auto' for r in mm0]):23.2f}")
print(f"{'with the vote':28s} {s1['within_1f']:15.3f} {s1['auto']:12.3f} {s1['mismatch_not_auto']:23.2f}")
print(f'cases fixed by the vote: {fixed}, broken: {broken}; answers more than 1 s away: normal {far0}, vote {far1}')
ok = s1['within_1f'] >= w0 - 0.023 - 1e-9 and s1['mismatch_not_auto'] >= 0.999
print(f"\nWINDOW VOTE PASSES THE TIKTOK A CHECK: {'YES' if ok else 'NO'} "
      '(rule: within 1 frame not lower by more than one case AND wrong sound never synced)')
print('Send Claude a screenshot of the lines above.')
""")

md("""
**20u · Ask three heads and average their answers (an ensemble) (~3–5 h, GPU, no training).** The three heads we already
trained on the same features (the final model, 20g and 20k) make different small mistakes. An **ensemble** averages
their outputs, so a mistake that only one head makes is outvoted; this often helps a little for free. The members are
fixed here, BEFORE any result: the final model `m1_mixclean_seed0`, `m1_mixclean_hard_seed0` (20g) and
`m1_mixclean_cf_seed0` (20k). The small 20j head is left out on purpose, because it is a compressed copy of the final
model. The three heads are put into one file (`scripts/make_ensemble.py`), then Val is scored exactly as for every other
model. Rule written BEFORE the result (same as 20g): keep it only if GRID Val mean Acc@1f is +1 point or more AND real-life
Val is not lower than −0.5 point. The ensemble is 3 times slower in the head, but the head is tiny next to SyncNet, so
the tool is hardly slower. If it passes, it fits its own lines on Calib (+4–8 h; run the cell again, it continues).
""")
code(_head_step('an ensemble of three heads', 'm1_mixclean_ens_seed0', '',
                'GRID +1 or more AND real-life not lower than -0.5', 'ok = g >= 1 and w >= -0.5',
                build=r"""
MEMBERS = [TAG0, 'm1_mixclean_hard_seed0', 'm1_mixclean_cf_seed0']        # fixed before any result
PATHS = [f'{PERSIST}/checkpoints/{m}/best.pt' for m in MEMBERS]
missing = [m for m, p in zip(MEMBERS, PATHS) if not os.path.exists(p)]
if missing:
    raise SystemExit(f'These heads are not on Drive yet: {missing}. Run their steps first (20g, 20k), or tell Claude.')
if not os.path.exists(f'{RUN}/best.pt'):
    !python scripts/make_ensemble.py --members {' '.join(PATHS)} --out {RUN}
"""))

md("""
**20x · The 80 ms window of error and a lower "answer by itself" line (28 Nov, the professor's change; ~2–5 min, CPU is enough, no GPU, nothing is retrained).**
The professor asked for two things. (1) A **window of error of 80 ms** instead of 40 ms: an answer now counts as right when it is
within 2 frames of the truth (before: 1 frame). (2) A **lower confidence threshold** (the line above which the tool fixes the video by
itself), "around 0.75" instead of 0.831. The two go together: the confidence is the chance that an answer is right, and the old one
meant "right within 40 ms", so with a wider window the same answer is right more often and the line moves down. This cell does it
the same way as before, only with the new window: it refits the confidence on the same Calib clips with "right = within 80 ms" and
sets the line by the **same rule** as before (the lowest confidence at which 95 out of 100 automatic answers are right). The rule was
written before any number: the line becomes whatever the rule gives; 0.75 is printed next to it so you can see both. It also prints
the accuracy of the final model on every Val set within 40 ms and within 80 ms, and, for each choice (A now, B same confidence with
0.75, C refitted with the rule, D refitted with 0.75, E refitted with real-life clips too), how many answers the tool gives by itself,
how many of those are right, and how many wrong audio files it accepted (must stay 0). On the 11 TikTok A clips it shows A and B from
the saved confidences. It writes `confidence_m1_mixclean_seed0_w80.json` (the old file is never changed). The freeze (21-0) uses that file.
""")
code(r"""
if 'PERSIST' not in globals():
    raise SystemExit('Colab restarted: run START HERE first (top of the notebook), then this cell again.')
import os, subprocess
TAG0 = 'm1_mixclean_seed0'
EV = f'{PERSIST}/eval'
OLD, CAL, RL = f'{EV}/confidence_{TAG0}.json', f'{EV}/calib_{TAG0}.csv', f'{EV}/calib_rl_{TAG0}.csv'
for f in (OLD, CAL):
    if not os.path.exists(f):
        raise SystemExit(f'Missing {f}: the final model\'s files from the earlier steps are not on Drive. Tell Claude.')
vals = [f'{n}={EV}/val_{n}_{TAG0}.csv' for n in ('grid', 'wildval', 'avaclean2') if os.path.exists(f'{EV}/val_{n}_{TAG0}.csv')]
if not vals:
    raise SystemExit('No Val files (eval/val_*_m1_mixclean_seed0.csv) on Drive. Tell Claude.')
cmd = f'python -u scripts/window_threshold_report.py --conf {OLD} --calib {CAL} --val {" ".join(vals)} --out-conf {EV}/confidence_{TAG0}_w80.json'
if os.path.exists(RL):
    cmd += f' --calib-rl {RL}'
if os.path.isdir(f'{PERSIST}/wild_out/{TAG0}'):
    cmd += f' --wild-dir {PERSIST}/wild_out/{TAG0}'
p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end='', flush=True)
if p.wait() != 0:
    raise SystemExit('FAILED (see the lines above). Send Claude a screenshot of ALL the lines above.')
print('\nDONE. Send Claude a screenshot of ALL the lines above (it is long: scroll and send 2 or 3 screenshots).')
""")

md("""
**20x-2 · Why is the confidence lower on TikTok videos? Is it the grey padding? (28 Nov; ~3–10 min, CPU is enough, no GPU, nothing is retrained).**
The professor's guess: the network pads the vertical video with grey and that lowers the confidence. The face model does not see the
whole video: SyncNet cuts a **square** face crop (224 x 224) around the detected face. A vertical video is never squeezed or padded as a
whole; the only grey fill is where that square crop reaches past the border of the frame (a big face, or a face near an edge). So we
measure it. For the real-life Val clips (TikTok videos), GRID and the movie clips, at the clean level (C0, the clips as they are), it
computes each clip's confidence and its automatic factors (brightness, sharpness, loudness, noise floor, length, and the share of the
crop that is grey fill), prints the sets side by side (what is different about TikTok), the correlation of every factor with the
confidence, and the confidence by amount of padding. The rule for "do we need the partition step (several crops of the frame, averaged)"
was written before any number: YES only if at least 15 % of the clips have 5 % or more padding AND those clips have a mean confidence at
least 0.10 lower than clips without padding AND the rank correlation is −0.25 or lower.
""")
code(r"""
if 'PERSIST' not in globals():
    raise SystemExit('Colab restarted: run START HERE first (top of the notebook), then this cell again.')
import os, subprocess
TAG0 = 'm1_mixclean_seed0'
EV = f'{PERSIST}/eval'
PRE_WILD, PRE_AVA = '/content/data/wild_proc/preprocessed.csv', '/content/data/ava_proc/preprocessed.csv'
if not os.path.exists(PRE_WILD):
    raise SystemExit('The real-life crops are not loaded (no wild_proc/preprocessed.csv). Run START HERE again.')
sets = [f'--set wildval={PRE_WILD}={EV}/val_wildval_{TAG0}.csv']
if PRE_GRID and os.path.exists(f'{EV}/val_grid_{TAG0}.csv'):
    sets.append(f'--set grid={",".join(PRE_GRID)}={EV}/val_grid_{TAG0}.csv')
if os.path.exists(PRE_AVA) and os.path.exists(f'{EV}/val_avaclean2_{TAG0}.csv'):
    sets.append(f'--set avaclean2={PRE_AVA}={EV}/val_avaclean2_{TAG0}.csv')
cmd = f'python -u scripts/why_low_confidence.py --conf {EV}/confidence_{TAG0}.json {" ".join(sets)} --out {EV}/why_low_confidence_{TAG0}.json'
p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end='', flush=True)
if p.wait() != 0:
    raise SystemExit('FAILED (see the lines above). Send Claude a screenshot of ALL the lines above.')
print('\nDONE. Send Claude a screenshot of ALL the lines above.')
""")

md("""
**21-0 · The freeze: write down the final choice (1 s, on 25 Nov, after the team agrees).** Saves `FREEZE.json` with the
final model, the sound cleaner (on or off) and the calibrator file. Steps 18h, 21 and 25 read it, so all three use
the same frozen system. Change the three lines only as Claude tells you after the 20e/20g/20h verdicts.
""")
code(r"""
import json, os, datetime
FINAL = {'model_tag': 'm1_mixclean_seed0',          # 20g may change it (only if its verdict says KEEP)
         'enhance': 'none',                         # 'dfn' only if 20e-C keeps the cleaner
         'conf_file': 'confidence_m1_mixclean_seed0_w80.json'}   # (28 Nov) made by step 20x: confidence for the 80 ms window
f = f"{PERSIST}/eval/{FINAL['conf_file']}"
if not os.path.exists(f) or not os.path.exists(f"{PERSIST}/checkpoints/{FINAL['model_tag']}/best.pt"):
    raise SystemExit('The model or the calibrator file does not exist. If it is the _w80.json file: run step 20x first. Otherwise check the three lines.')
FINAL['frozen_at_utc'] = datetime.datetime.utcnow().isoformat(timespec='seconds')
json.dump(FINAL, open(f'{PERSIST}/FREEZE.json', 'w'), indent=2)
print(json.dumps(FINAL, indent=2)); print('Saved FREEZE.json. Send Claude a screenshot.')
""")

md("""
## 21 · Final tests: ONLY AFTER THE FREEZE (25 Nov). Run once, never change anything afterwards.
GRID test speakers (T1), CREMA-D (T-CREMA, the main cross-dataset test), AVA test films (T2, once
cropped) and the held-out Shofo videos (T-Shofo, step 19t) with the frozen model and calibrator. `--frozen` is the deliberate "the freeze has happened" switch.
""")
code(r"""
FROZEN = False          # set to True only on/after 25 Nov, when the team agrees the model is final
TAG, ENH = 'm1_mixclean_seed0', 'none'
if os.path.exists(f'{PERSIST}/FREEZE.json'):          # (22 Nov) model + sound cleaner as frozen
    _fz = json.load(open(f'{PERSIST}/FREEZE.json'))
    TAG, ENH = _fz.get('model_tag', TAG), _fz.get('enhance', ENH)
CONF = f'{PERSIST}/eval/confidence_{TAG}.json' if ENH == 'none' else f'{PERSIST}/eval/confidence_{TAG}_enh-{ENH}.json'
if os.path.exists(f'{PERSIST}/FREEZE.json') and _fz.get('conf_file'):
    CONF = f"{PERSIST}/eval/{_fz['conf_file']}"           # (23 Nov) the frozen lines, e.g. 20h's
EV = f'{PERSIST}/eval/final'
if not FROZEN:
    raise SystemExit('Not frozen yet: the test sets stay closed until 25 Nov.')
os.makedirs(EV, exist_ok=True)
TESTS = {'T1_grid': [p for p in ['/content/data/grid_proc_aya/preprocessed.csv', '/content/data/grid_proc/preprocessed.csv'] if os.path.exists(p)],
         'T_crema': ['/content/data/crema_proc/preprocessed.csv'],
         'T2_ava': ['/content/data/ava_proc/preprocessed.csv'],
         'T_shofo': ['/content/data/wild_proc/preprocessed.csv']}      # (18 Nov) held-out Shofo videos (step 19t)
for name, pre in TESTS.items():
    pre = [p for p in pre if os.path.exists(p)]
    if not pre:
        print(name, 'not cropped, skipped'); continue
    !python scripts/evaluate.py --frozen --pre {' '.join(pre)} --split test --ckpt {PERSIST}/checkpoints/{TAG}/best.pt \
        --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan --rirs /content/data/noise_small/rirs \
        --out {EV}/{name}.csv --per-speaker 100 --enhance {ENH}
    !python scripts/report.py --pred {EV}/{name}.csv --conf {CONF} --out {EV}/{name}_report
""")

md("""
## 22 · The report's figures and the fairness table (after step 21, ~5–10 min, no GPU needed)
Everything here only READS the saved test predictions of step 21 (nothing is retrained or re-run on the model).
**Figures and statistics** (`final_figures.py`): Acc@1f, Acc@2f and Acc@5f per cell with 95 % bootstrap confidence intervals,
the McNemar test (face model vs SyncNet alone), the decision confusion matrix, the ROC curve and AUC (also per damage
level) and the reliability plot with the expected calibration error. **Fairness table** (`clip_factors.py` +
`subgroup_report.py`): for the held-out Shofo test videos the computer measures brightness, sharpness, loudness, noise
floor, clip length and face coverage (nobody labels anything), cuts each into low / mid / high thirds, and reports the
accuracy per third with a 95 % CI and the largest gap between thirds. Clips cut from one video are not independent, so the
statistics resample whole videos (`--key speaker`). Hand labels (gender, skin tone, glasses ...) are added later for the
small TikTok B set only: `subgroup_report.py --results wild_results.csv --labels labels.csv`.
""")
code(r"""
import glob
if not os.path.exists(f'{PERSIST}/FREEZE.json'):
    raise SystemExit('Not frozen yet: run step 21-0 and step 21 first.')
_fz = json.load(open(f'{PERSIST}/FREEZE.json'))
TAG = _fz['model_tag']
CONF = f"{PERSIST}/eval/{_fz['conf_file']}"
EV = f'{PERSIST}/eval/final'
preds = [f'{os.path.basename(f)[:-4]}={f}' for f in sorted(glob.glob(f'{EV}/T*.csv'))]
if not preds:
    raise SystemExit('No test predictions in eval/final: run step 21 first.')
print('using', preds)
!python scripts/final_figures.py --pred {' '.join(preds)} --conf {CONF} --out {EV}/figures
!cat {EV}/figures/summary.md
if os.path.exists(f'{EV}/T_shofo.csv'):
    !python scripts/clip_factors.py --pre /content/data/wild_proc/preprocessed.csv --split test --by speaker --out {EV}/factors_shofo_test.csv
    !python scripts/subgroup_report.py --pred {EV}/T_shofo.csv --key speaker --factors {EV}/factors_shofo_test.csv --tol-frames 2 --out {EV}/subgroups_shofo
print('Figures are in', f'{EV}/figures', 'and the fairness table in', f'{EV}/subgroups_shofo. Send Claude screenshots of the tables.')
""")

md("""
## 25 · The AutoSync web page (the course's "API + interface"), ~3 min to start
The same API that is in the Docker image (`src/autosync/serving/app.py`): upload a video (with or without sound) and
its separate audio file, see the answer, watch BEFORE / AFTER, download the synced video. (20 Nov) It also shows the
decision rule with each video's numbers, the **+/- final touch** buttons, and a **Saved results (validation)** tab: every
run the notebook saved in `tool_out` and `wild_out` (6 cases 18h, known shifts 18b, phone tests 18/18f) as tables with
PASS / FAIL; **Open** shows any run with its videos and the +/- buttons, so nothing has to be opened in Drive.
**This cell works on its own** (no START HERE needed), also in a second tab with **no GPU** (Runtime → Change runtime
type → CPU): it is slower on a CPU (about 1–3 min per 30 s video) but works. Do not run it in the tab where a long step
is running. It also copies the two model files to `MyDrive/autosync/release_model/<model>/` (what Docker needs).
Stop it with the stop button.
""")
code(r"""
import os, glob, json, shutil, subprocess, sys, time, urllib.request
from google.colab import drive
if not os.path.exists('/content/drive/MyDrive'):
    drive.mount('/content/drive')
PERSIST = '/content/drive/MyDrive/autosync'
TAG = 'm1_mixclean_seed0'                # (21 Nov) the final model, chosen on TikTok A (18b)
ENH = 'none'                             # (22 Nov) 'dfn' = with the sound cleaner (20e; needs 20e-A first)
if os.path.exists(f'{PERSIST}/FREEZE.json'):
    _fz = json.load(open(f'{PERSIST}/FREEZE.json'))
    TAG, ENH = _fz.get('model_tag', TAG), _fz.get('enhance', ENH)
# 1. the code (the newest zip in MyDrive/autosync), only if this tab does not have it yet
if not os.path.exists('/content/autosync/src/autosync/serving/app.py'):
    import zipfile
    zips = [z for z in sorted(glob.glob(f'{PERSIST}/autosync_code*.zip'), key=os.path.getmtime)
            if 'src/autosync/serving/app.py' in zipfile.ZipFile(z).namelist()]      # (only zips that have the web page)
    if not zips:
        raise SystemExit('No code zip with the web page in MyDrive/autosync: upload autosync_code_20Nov.zip there, wait 1 min, run again.')
    !rm -rf /content/autosync && mkdir -p /content/autosync && unzip -q -o "{zips[-1]}" -d /content/autosync
    if not os.path.exists('/content/autosync/src/autosync/serving/app.py'):
        raise SystemExit(f'{zips[-1]} is an old zip without the web page. Upload autosync_code_20Nov.zip, then run again.')
# 2. SyncNet + its face detector (weights from Drive, saved there by START HERE)
SN = '/content/autosync/third_party/syncnet_python'
if not os.path.exists(f'{SN}/run_pipeline.py'):
    !git clone -q https://github.com/joonson/syncnet_python {SN}
os.makedirs(f'{SN}/data', exist_ok=True); os.makedirs(f'{SN}/detectors/s3fd/weights', exist_ok=True)
for n, d in {'syncnet_v2.model': f'{SN}/data', 'sfd_face.pth': f'{SN}/detectors/s3fd/weights'}.items():
    if not os.path.exists(f'{d}/{n}'):
        shutil.copy(f'{PERSIST}/weights/{n}', f'{d}/{n}')
# 3. the model files (also what the Docker image needs)
REL = f'{PERSIST}/release_model/{TAG}'
os.makedirs(REL, exist_ok=True)
shutil.copy(f'{PERSIST}/checkpoints/{TAG}/best.pt', f'{REL}/best.pt')
_cf = f'{PERSIST}/eval/confidence_{TAG}.json' if ENH == 'none' else f'{PERSIST}/eval/confidence_{TAG}_enh-{ENH}.json'
if os.path.exists(f'{PERSIST}/FREEZE.json') and _fz.get('conf_file'):
    _cf = f"{PERSIST}/eval/{_fz['conf_file']}"            # (23 Nov) the frozen lines, e.g. 20h's
shutil.copy(_cf, f'{REL}/confidence.json')
print('model:', TAG, '| sound cleaner:', ENH, '-> model files for Docker in', REL)
if ENH != 'none':
    !pip install -q nara_wpe loguru appdirs icecream dfnstream-py > /tmp/enh_pip.log 2>&1
# 4. start the API + page
!pip -q install fastapi "uvicorn[standard]" python-multipart python_speech_features scenedetect==0.6.7.1 webrtcvad-wheels > /tmp/pip_api.log 2>&1
env = dict(os.environ, PYTHONPATH='/content/autosync/src', AUTOSYNC_SYNCNET=SN, AUTOSYNC_CKPT=f'{REL}/best.pt',
           AUTOSYNC_CONF=f'{REL}/confidence.json', AUTOSYNC_MODEL_NAME=TAG, AUTOSYNC_WORK='/content/api_jobs',
           AUTOSYNC_RESULTS=f'{PERSIST}/tool_out:{PERSIST}/wild_out',   # (20 Nov) the "Saved results" tab
           AUTOSYNC_ENHANCE=ENH)                                         # (22 Nov) the sound cleaner, if frozen with it
subprocess.run(['pkill', '-f', 'autosync.serving.app'])
api = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'autosync.serving.app:app', '--host', '127.0.0.1', '--port', '8000'],
                       cwd='/content/autosync', env=env, stdout=open('/content/api.log', 'w'), stderr=subprocess.STDOUT)
for _ in range(60):
    time.sleep(1)
    try:
        print('health:', urllib.request.urlopen('http://127.0.0.1:8000/health').read().decode()); break
    except Exception:
        pass
else:
    print(open('/content/api.log').read()[-2000:]); raise SystemExit('the API did not start (log above)')
from google.colab import output
from google.colab.output import eval_js
print('>>> OPEN THE AUTOSYNC PAGE:', eval_js('google.colab.kernel.proxyPort(8000)'), '<<<')   # (19 Nov: the link button no longer shows)
print('For programs: the same address + docs shows the API. The page is also shown below.')
output.serve_kernel_port_as_iframe(8000, height=1100)
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
      "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("autosync_colab.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(cells), "cells")
