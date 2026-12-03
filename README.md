# AutoSync (EECE 490, Fall 2026–27)

**Problem.** A video and a separately recorded audio file (a second phone, a laptop, a field recorder) start at
different moments. Today an editor lines them up by hand, by eye and ear, or with a clap. AutoSync answers three
questions for one video + one audio file:

1. Is this audio the sound of this video? (**match: yes / no / unsure**)
2. If yes, how far is it shifted? (**offset** in seconds, measured to one video frame = 40 ms; an answer counts as
   right when it is within **2 frames = 80 ms** of the true offset, the window of error set on 28 Nov)
3. How sure is it? (**calibrated confidence**) → a **synced video** when it is sure, otherwise a **manual-review** flag
   with its best guess (or "no match").

**Method.** Two routes and a calibrated decision:
* *audio-to-audio* (baseline, no ML): if the video has its own sound, GCC-PHAT compares it with the audio file;
* *face model M1* (ML): every face in the video is tracked; the pretrained SyncNet (frozen) turns 5 frames of a face
  and 0.2 s of audio into embeddings; our trained **match-and-offset head** (1D CNN, 107,553 parameters, 31 offset
  classes + a match output) reads the whole SyncNet score curve around each coarse candidate and picks the offset;
* a *calibrator* fitted on a separate Calib split turns the scores into probabilities and three bands
  (auto / review / no match). Baselines: GCC-PHAT, SyncNet's own argmin offset (b) and SyncNet confidence.

**Report:** [`report/AutoSync_Final_Report_3Dec.pdf`](report/AutoSync_Final_Report_3Dec.pdf). **More detail:**
[architecture diagrams](docs/ARCHITECTURE.md), [model card](docs/MODEL_CARD.md), [the 6 cases](docs/SIX_CASES.md),
[load test](docs/LOAD_TEST.md).

## Run it in VS Code

You need these once:

| Tool | Windows | macOS | Ubuntu / Debian |
|---|---|---|---|
| [VS Code](https://code.visualstudio.com/) with the **Python** extension | installer | installer | installer |
| Python 3.11 (3.10 or newer) | python.org installer, tick "Add python.exe to PATH" | `brew install python@3.11` | `sudo apt install python3 python3-venv` |
| Git | `winget install Git.Git` | `brew install git` | `sudo apt install git` |
| FFmpeg (includes `ffprobe`) | `winget install Gyan.FFmpeg` | `brew install ffmpeg` | `sudo apt install ffmpeg` |

Restart VS Code after installing, so it sees the new programs. A GPU is not needed (on a CPU it is only slower).

**1. Get the code.** In VS Code: `Ctrl+Shift+P` (macOS `Cmd+Shift+P`) → **Git: Clone** → paste
`https://github.com/ayaa73/autosync-490` → **Open**. Then open a terminal with **Terminal → New Terminal**.
All commands below are typed there, in the project folder.

**2. Create a Python environment and install.**

Windows (PowerShell):

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r docker/requirements-serve.txt -e .
```

macOS / Linux:

```bash
python3 -m venv .venv                # macOS with Homebrew: python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch                    # Linux without a GPU: add --index-url https://download.pytorch.org/whl/cpu
pip install -r docker/requirements-serve.txt -e .
```

If VS Code asks to use the new environment, answer **Yes** (or `Ctrl+Shift+P` → **Python: Select Interpreter** → `.venv`).

**3. Download SyncNet and its face detector** (`joonson/syncnet_python`, MIT licence, about 140 MB).

Windows (PowerShell):

```powershell
git clone https://github.com/joonson/syncnet_python third_party/syncnet_python
git -C third_party/syncnet_python checkout 907c0b579c2e2d83f0eae1b2ac9e720cde4e5623
cd third_party/syncnet_python
New-Item -ItemType Directory -Force data, detectors/s3fd/weights
curl.exe -L -o data/syncnet_v2.model http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model
curl.exe -L -o detectors/s3fd/weights/sfd_face.pth https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/sfd_face.pth
cd ../..
```

macOS / Linux:

```bash
git clone https://github.com/joonson/syncnet_python third_party/syncnet_python
git -C third_party/syncnet_python checkout 907c0b579c2e2d83f0eae1b2ac9e720cde4e5623
cd third_party/syncnet_python
mkdir -p data detectors/s3fd/weights
curl -L -o data/syncnet_v2.model http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model
curl -L -o detectors/s3fd/weights/sfd_face.pth https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/sfd_face.pth
cd ../..
```

The trained head and the calibrator are already in `models/`; there is nothing else to download.

**4. Check, then start.**

```bash
python scripts/run_gui.py --check    # should end with: All files found.
python scripts/run_gui.py
```

The page opens in your browser (usually <http://127.0.0.1:8000>). Choose a video and the separate audio file and press
**Sync**. Press `Ctrl+C` in the terminal to stop. Next time: open the folder, activate `.venv`, run
`python scripts/run_gui.py`.

The three answers:

- **AUTO**: AutoSync is sure enough; the audio is moved and the synced video is ready to download.
- **REVIEW**: AutoSync gives its best guess and asks a person to check the preview.
- **NO MATCH**: the audio file does not seem to belong to this video; nothing is moved.

After a result you can move the audio by hand, listen, and download that version.

**If something goes wrong**

| Problem | Fix |
|---|---|
| `AutoSync cannot start yet` | the message names the missing file or package and where it looked; redo step 2 or 3 |
| `ffmpeg` or `ffprobe` is not recognised | install FFmpeg, then close and reopen VS Code |
| `No module named torch` or similar | the environment is not active: activate `.venv` and redo step 2 |
| A downloaded weight file is only a few KB | the download failed; run its `curl` line again (`syncnet_v2.model` is over 40 MB, `sfd_face.pth` over 80 MB) |
| Port 8000 is busy | the app takes the next free port and prints the address; or use `--port 9000` |

---

## Other ways to run it

**Docker** (no Python setup needed):

```bash
docker build -t autosync .                       # also downloads the SyncNet weights
docker run -p 8000:8000 -v "$PWD/models:/models:ro" autosync      # then open http://localhost:8000
```

NVIDIA GPU: add `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124` to the build and `--gpus all` to the run.

**Command line** (same code the web page runs):

```bash
python scripts/autosync_sync.py --video talk.mp4 --audio recorder.wav --syncnet third_party/syncnet_python --ckpt models/best.pt --conf models/confidence.json --out out
```

**API:**

```bash
curl -F video=@talk.mp4 -F audio=@recorder.wav -F use_camera_sound=true localhost:8000/api/sync   # -> {"job_id": ...}
curl localhost:8000/api/jobs/<job_id>
curl -O localhost:8000/api/jobs/<job_id>/media/synced.mp4
curl -X DELETE localhost:8000/api/jobs/<job_id>
```

(In Windows PowerShell type `curl.exe`.) Uploads are deleted after 6 hours or on request. Interactive documentation is
at <http://localhost:8000/docs> in Developer mode (select **Developer** in the page's sidebar).

| Endpoint | |
|---|---|
| `GET /health` | 200 when the model files are present |
| `GET /api/info` | readiness and retention. In developer view, model settings, thresholds, and upload checks |
| `POST /api/sync` | form: `video`, `audio` (files), `use_camera_sound` (true/false; false = lips only) |
| `GET /api/jobs/{id}` | status, friendly outcome, available videos, and editable timing. Developer mode also includes the full log, report, and raw output files |
| `GET /api/jobs` | job history for the Job, Status, Created, and Queue position columns |
| `GET /api/jobs/{id}/media/{name}` | available user videos under neutral names, such as `before.mp4`, `after.mp4`, and `synced.mp4` |
| `POST /api/jobs/{id}/nudge/{direction}` | move the audio `earlier` or `later` and render the updated video. Optional `step_ms` accepts 1–5000 whole milliseconds and defaults to 40 |
| `GET /api/jobs/{id}/audio` | preview audio for Final touch |
| `POST /api/jobs/{id}/adjust` | form: `offset_s` renders the timing selected in Final touch |
| `DELETE /api/jobs/{id}` | delete the uploads and results now |
| Developer-only endpoints | Available in a Developer-mode session |
| `GET /api/jobs/{id}/files/{name}` | `1_BEFORE_*.mp4`, `2_AFTER_*.mp4`, `synced.mp4`, `3_ADJUSTED_*.mp4`, `report.json` |
| `POST /api/jobs/{id}/feedback` | form: `correct` (yes / no / unsure), `offset_s` (optional), `comment` (optional, ≤ 500 characters) → appends one line to `AUTOSYNC_FEEDBACK_LOG`; 404 when it is not set |
| `GET /api/results` | saved validation runs as tables (6 cases, known shifts, other runs); only when `AUTOSYNC_RESULTS` is set |
| `POST /api/results/open` | form: `run` → opens a saved run like a finished job (decision, rule, BEFORE / AFTER, +/- buttons) |

Errors come back as `{"detail": "<one sentence>"}`: 400 unreadable, wrong-type or too-short file; 413 too long or too
large; 429 too many uploads per minute; 503 queue full or model files missing. Limits are set with
`AUTOSYNC_MAX_SECONDS` (600), `AUTOSYNC_MAX_MB`, `AUTOSYNC_MAX_QUEUE` (5) and `AUTOSYNC_RATE_PER_MIN` (6).
Load test: `python scripts/load_test.py` (results: `results/LOAD_TEST_RESULTS_29Nov.md`).

**6 cases demo** (own sound, silent video, wrong audio, several people, audio later / earlier, no face and no sound),
built from one video of one person and one of several people:

```bash
python scripts/demo_six_cases.py --talk one_person.mp4 --group podcast.mp4 --syncnet third_party/syncnet_python --ckpt models/best.pt --conf models/confidence.json --out six_cases_out
```

**Colab:** notebook step 25 starts the web page on a Colab GPU (do not use `run_gui.py` there).

---

## How it decides

**Decision rule (thresholds fitted on the Calib split, `confidence.json`):**

| Answer | Rule |
|---|---|
| **auto** (synced video) | face model confidence ≥ 0.823 **and** match probability ≥ 0.616, or camera-sound (GCC-PHAT) confidence ≥ its own threshold |
| **no match** | every face's match probability < 0.184 |
| **review** (a person checks the best guess) | everything in between, and when two confident faces, or a confident face and confident camera sound, disagree by more than 2 frames |

0.823 is the lowest confidence at which 95 % of automatic answers on Calib are within 2 frames (80 ms); the professor's
suggestion of about 0.75 was measured and not adopted (it breaks that 95 % rule on the lab videos, see `docs/MODEL_CARD.md`); 0.184 is low
enough that at most 5 % of true pairs fall below it. After any answer the user can move the audio by hand with the
**+/- buttons** (±10 ms, ±1 frame, ±0.5 s) on the web page, hear it at once, and download that version.

---

## Repository structure

| Folder | What is in it |
|---|---|
| `src/autosync/data/` | data processing: sources, leakage-free splits, known shifts, conditions C0/C1/C2 and one-damage levels, crops, embedding cache |
| `src/autosync/augment/` | audio (noise, echo, codec, gain) and video (blur, compression, small face, occlusion) degradations |
| `src/autosync/models/` | model logic: frozen SyncNet wrapper, the match-and-offset head, the Wav2Lip expert (tested, not used) |
| `src/autosync/inference/` | coarse search, head input, fused rule, prediction for M1 and the baselines |
| `src/autosync/eval/` | metrics (Acc@1f, ...) and the calibrator |
| `src/autosync/baselines/` | GCC-PHAT (audio-to-audio) |
| `src/autosync/media.py` | ffmpeg helpers: move the audio by an offset and mux it with the video |
| `src/autosync/tool.py` | the final decision rules (routing between faces, camera sound, review, no match) |
| `src/autosync/serving/` | serving: the FastAPI app and the web page |
| `scripts/` | command-line steps: preprocessing, caching, training, evaluation, the final tool `autosync_sync.py` |
| `notebooks/autosync_colab.ipynb` | the Colab notebook that runs every step in order (generated by `make_notebook.py`) |
| `tests/` | automated tests on synthetic data (no licensed media) |
| `Dockerfile`, `docker/` | the API image |

No media, faces, audio or crops are in this repository (`.gitignore`). The small trained head and the calibrator are in `models/` (SHA-256 in `models/SHA256SUMS` and `models/FREEZE.json`).

---

## Model files

The final model is **in this repository**, in `models/` (frozen on 28 Nov 2026; see `models/README.md`):

| File | What |
|---|---|
| `models/best.pt` | the trained head (107,553 parameters, 0.4 MB) |
| `models/confidence.json` | the calibrator: weights and the auto / match / no-match thresholds (0.823 / 0.616 / 0.184, window of error 80 ms). This is the name the Docker image reads. |
| `models/confidence_m1_mixclean_seed0_w80.json` | the same file under its original name (the GUI reads `confidence_*.json`) |
| `models/FREEZE.json`, `models/SHA256SUMS` | the freeze record and the checksums: `cd models && sha256sum -c SHA256SUMS` must print OK three times |

The pretrained SyncNet and its face detector are not ours and are not in the repository (step 3 above fetches them).

To try the code without the real model, `python scripts/make_smoke_model.py --out models_smoke` writes an **untrained** head
and a placeholder calibrator into a separate folder (never into `models/`): everything runs, but the answers are meaningless.

---

## Tests

With `.venv` active:

```bash
pip install -e ".[dev]"
python -m pytest -q
```

The tests use synthetic data. With FFmpeg 9 one video test (`test_h264_is_frame_exact`) is known to fail; FFmpeg 8 passes it.

---

## Reproduce the main results

Everything runs in `notebooks/autosync_colab.ipynb` on Colab (T4 or L4). Data, caches, checkpoints and results are
kept in `MyDrive/autosync`, so a disconnect resumes where it stopped. Run **START HERE** first after every reconnect.

| Result | Steps |
|---|---|
| Data: GRID download, splits by speaker, face crops, noise for the degradations | 3, 4, 6, 7, 14 |
| Movie data (AVA-ActiveSpeaker): crops and the sync check per film | 15, 16, 16b, 16c, 19j |
| EDA (sources, brightness, sharpness, mouth motion, SyncNet confidence) | 17, 19x |
| First model (5 GRID speakers), evaluation, baseline comparison, calibration, shuffled-label control | 8, 9, 11, 11b, 12, 13 |
| Embedding cache, the head on 17 GRID speakers (`m1_all_seed0`), its calibrator, validation tables | 19a, 19b, 19c, 19d |
| Ablations: no strong augmentation, seeds, more candidates, fine-tuning SyncNet (M2), Wav2Lip expert, movies | 19e, 19i, 19h, 19g/19g2/19p, 19n, 19f/19k |
| Real-life data (Shofo talking heads) and the model `m1_wild_seed0` | 19s, 19w, 19m, 19u, 19v |
| One damage at a time | 19z |
| Real videos: known delays, TikTok clips, phone + laptop, longer windows, speed and memory | 18e, 18b, 18d, 18f, 18c, 18g |
| Same person in train and test (face check) | 19y |
| Locked tests after the freeze: GRID test speakers, CREMA-D, Shofo test videos (the AVA test films were not prepared) | 20, 21 |

Every number in the report is in `MyDrive/autosync/eval/*.csv` and the notebook output; `results/RESEARCH_LOG.md` logs each
decision with its reason.

### Results so far (validation, then the locked tests of 28 Nov)

Acc@2f = share of files whose offset is within 2 frames (80 ms), the window of error since 28 Nov. Acc@1f (40 ms) stays
as the strict number. Final model `m1_mixclean_seed0`, mean over the six mode x level cells of each validation set
(the timing fix of +16.7 ms is added to every face-model offset, as the tool does):

| Validation set | Acc@1f raw (earlier tables) | Acc@1f with the timing fix | **Acc@2f (80 ms) with the timing fix** |
|---|---|---|---|
| GRID (lab studio) | .721 | .678 | **.752** |
| Real-life clips (TikTok-style) | .715 | .740 | **.842** |
| Movies | .640 | .519 | **.674** |

On the 11 development TikTok clips (44 known-shift cases) the answers are within 2 frames in .977 of the cases (old file) /
.932 (80 ms file; one clip with four faces and one clip that is itself 80 ms out of sync explain the difference). Details and
every experiment, including the ones that were not adopted: `docs/MODEL_CARD.md`, `results/RESEARCH_LOG.md` and
`results/C_experiments_not_adopted_26Nov.md`.

**Locked tests (run once on the frozen system, 28 Nov 2026), Acc@2f, mean of the six cells, with the timing fix:**

| Locked set | Face model M1 | SyncNet alone | Validation counterpart |
|---|---|---|---|
| GRID test, 8 unseen speakers | **.755** | .729 | .752 |
| CREMA-D, 91 unseen actors | **.795** | .779 | n/a |
| Shofo test, 50 unseen TikTok creators | **.795** | .791 | .842 |

The result on unseen data matches Validation on the lab videos and is 5 points lower on unseen TikTok creators. The head is clearly better
than SyncNet alone only when the camera sound is badly damaged (CAM C2: +14.2 / +4.2 / +3.6 points); elsewhere it is within about 2
points. With usable camera sound, plain sound-to-sound matching (GCC-PHAT, no ML) is more accurate than the face model, which is why the tool tries
it first. Wrong audio accepted by itself: 1.7 % (GRID), 0.9 % (CREMA-D), 0.12 % (Shofo); the 95 % precision target of automatic
answers is not fully kept on unseen sets (85 to 98 %). The AVA movie test was not prepared. Full tables: `results/LOCKED_TEST_RESULTS_28Nov.md`.

On the Calib split, M1 is equal to SyncNet (b) within about 1 point at the clean and medium levels and better at the hardest level with camera sound
(Calib, CAM C2: +11.7 points, McNemar p = 1e-8). Video-only C2 (heavy noise + small, compressed, partly hidden
face) is the main weakness. Three seeds give a standard deviation <= 0.005 in every cell.

---

## Data

| Data | Use | Licence / access |
|---|---|---|
| GRID audio-visual corpus | train / Calib / Val / test, split by speaker | CC BY 4.0 (Zenodo 3625687) |
| AVA-ActiveSpeaker films | train (clean subset) / Val, split by film (test films were not prepared) | CC BY 4.0 annotations, YouTube videos |
| CREMA-D | test only (cross-dataset) | ODbL |
| Shofo talking-head (TikTok) | train / Calib / Val / test, split by video (the final model uses Val and test, plus the Calib clips only to measure the +16.7 ms timing fix; train clips were used in experiments that were not adopted) | Hugging Face, gated; crops only, never redistributed |
| MUSAN, RIRS_NOISES | noise and room echo for the degradations | OpenSLR (CC BY 4.0 / Apache 2.0) |
| TikTok clips (group A dev, group B final) and our own recordings | real-world tests only | not redistributed |

## Limitations

* The offset is found reliably on clear faces; with heavy noise and a small, compressed or hidden face and no camera
  sound (VID C2) it is right (within 80 ms) only about 21 to 31 % of the time on the locked tests, so the tool sends such files to manual review.
* On phone videos the confidence is often below the auto threshold, so many correct answers still come as "review".
  Step 20h tried a confidence model with one more input (does the face model's offset agree with SyncNet-alone's
  offset?), fitted on Calib with real-life clips (`scripts/fit_confidence.py --features m1_agree`), and was not kept
  (results/C_experiments_not_adopted_26Nov.md, row 20h): the frozen tool uses the single calibrator in `models/`.
* One face must be the person speaking in the audio; a voice-over, dubbing or music video is out of scope.
* Faces are found by SyncNet's S3FD detector; very small faces (< 40 px) are ignored.

## Team

rabab Kanaan and Aya Halawi. Who did what is recorded in [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md) and in the report ("Team contributions").
