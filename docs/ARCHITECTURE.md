# AutoSync architecture

Five views of the same system, from the outside in. Every box names the file that implements it.

1. [System layers](#1-system-layers): data processing, model, evaluation and serving are separate
2. [The inference pipeline](#2-the-inference-pipeline-one-video--one-audio-file): what happens to one video + one audio file
3. [The model (M1)](#3-the-model-m1-frozen-syncnet--trained-head): frozen SyncNet + our trained head
4. [The decision rule](#4-the-decision-rule-thresholds): the thresholds behind auto / review / no match
5. [Deployment](#5-deployment-docker-api-web-page): Docker, the API and the web page
6. [The training pipeline](#6-the-training-pipeline-how-the-model-files-were-made): how the model files were made

---

## 1. System layers

```mermaid
flowchart TB
  subgraph DATA["Data processing  (src/autosync/data, src/autosync/augment, scripts/preprocess_*, prepare_*)"]
    D1[Sources: GRID, AVA movies, Shofo phone videos, CREMA-D test only] --> D2[Splits by PERSON / film / video<br/>train · val · calib · test, leakage check]
    D2 --> D3[Face crops 25 fps + 16 kHz audio]
    D3 --> D4[Known shifts + damage conditions C0/C1/C2]
    D4 --> D5[SyncNet embeddings cache, int8]
  end
  subgraph MODEL["Model  (src/autosync/models, src/autosync/inference)"]
    M1[Frozen pretrained SyncNet] --> M2[Coarse search over the whole file<br/>up to 10 candidates]
    M2 --> M3[Match-and-offset head, 1D CNN<br/>107,553 parameters]
    M3 --> M4[Fused rule + sub-frame refine]
  end
  subgraph EVAL["Evaluation  (src/autosync/eval, scripts/evaluate.py, fit_confidence.py)"]
    E1["Acc@2f and Acc@1f per condition, baselines GCC-PHAT and SyncNet"] --> E2[Calibrator: logistic regression on Calib<br/>thresholds auto / match / no match]
  end
  subgraph SERVE["Serving  (src/autosync/tool.py, scripts/autosync_sync.py, src/autosync/serving)"]
    S1[Final tool: routing + decision] --> S2[FastAPI job queue] --> S3[Web page: result, thresholds,<br/>BEFORE / AFTER, +/- final touch]
  end
  DATA --> MODEL --> EVAL --> SERVE
```

The layers talk through files only (crops, the embedding cache, `best.pt`, `confidence.json`), so each can be
run and tested on its own. The API does no ML itself: it runs the same tool script as the notebook.

## 2. The inference pipeline (one video + one audio file)

```mermaid
flowchart LR
  V[Video] --> P1[25 fps video, 16 kHz audio<br/>ffmpeg fps filter]
  A[Audio file] --> P2[16 kHz mono]
  P1 --> F[Find and track EVERY face<br/>S3FD + SyncNet pipeline]
  F --> M[Face model M1 per track<br/>offset, match probability, confidence]
  P2 --> M
  P1 -- camera's own sound? --> G[GCC-PHAT sound-to-sound<br/>offset + confidence]
  P2 --> G
  M --> R{Decision rule<br/>src/autosync/tool.py}
  G --> R
  R -- auto --> O1[synced.mp4]
  R -- review --> O2[best guess + manual-review flag]
  R -- no match --> O3[no match]
  O1 & O2 --> O4[BEFORE / AFTER videos<br/>+/- final touch on the web page]
```

## 3. The model M1 (frozen SyncNet + trained head)

```mermaid
flowchart TB
  subgraph FROZEN["Frozen pretrained SyncNet (not trained by us)"]
    FV[5 face frames, mouth area] --> EV[video embedding 1024]
    FA[0.2 s audio, MFCC] --> EA[audio embedding 1024]
  end
  EV & EA --> COS[Cosine similarity for every shift<br/>k = -15 ... +15 frames around a candidate]
  COS --> X["Head input 33 x T<br/>31 similarity rows + face confidence (fixed at 1) + voice activity (VAD)"]
  X --> C1[Conv1d 33→128, kernel 5, ReLU]
  C1 --> C2[Conv1d 128→128, kernel 5, ReLU]
  C2 --> AP[Attention pooling over time + dropout 0.2]
  AP --> OH[Linear 128→31<br/>offset class]
  AP --> MH[Linear 128→1<br/>match logit]
  OH & MH --> FU["Fused rule: argmax( match logit − 2 · normalised SyncNet distance )<br/>then sub-frame refine (parabola) and +16.7 ms timing fix"]
```

Training loss = cross-entropy (offset class) + binary cross-entropy (match). SyncNet's weights stay fixed
(**frozen pretrained feature extractor**, transfer learning); only the head (107,553 parameters) is trained.
Search: two coarse searches over the whole file (cosine similarity by FFT, and SyncNet's mean distance) each give 5
candidate offsets (at least 16 frames apart), so up to 10; the head looks at the 31 shifts around each candidate.

## 4. The decision rule (thresholds)

```mermaid
flowchart TB
  S[Scores of every face track<br/>and of the camera sound] --> Q1{"Two confident faces, or a confident face and<br/>confident camera sound, more than 80 ms apart?"}
  Q1 -- yes --> REV[REVIEW]
  Q1 -- no --> Q2{Camera sound confidence ≥ gcc_auto?}
  Q2 -- yes --> AUTO[AUTO, synced video]
  Q2 -- no --> Q3{Best face: confidence ≥ 0.823<br/>AND match probability ≥ 0.616?}
  Q3 -- yes --> AUTO
  Q3 -- no --> Q4{"At least one face, no face matches,<br/>and every face has match probability < 0.184?"}
  Q4 -- yes --> NO[NO MATCH]
  Q4 -- no --> REV
```

| Threshold | Value (m1_mixclean_seed0, 80 ms file, Calib) | How it is chosen |
|---|---|---|
| `face_auto` (theta) | 0.823 | lowest confidence at which 95 % of automatic answers on Calib are within 2 frames = 80 ms (precision target 95 %) |
| `face_match` (theta_match) | 0.616 | match probability that best separates right and wrong audio on Calib (balanced accuracy) |
| `face_nomatch` (theta_nomatch) | 0.184 | at most 5 % of true pairs on Calib fall below it |
| `gcc_auto` | 0.968 | the 95 % precision threshold for the sound-to-sound route |

This is **selective prediction with a reject option**: the system answers automatically only when the calibrated
confidence passes the threshold, and hands the rest to a person (**coverage vs precision** trade-off). The
thresholds are read from `confidence.json`; the values above are the ones in the current file and change if the
calibrator is refitted.

## 5. Deployment (Docker, API, web page)

```mermaid
flowchart LR
  U[Browser: User and Developer pages<br/>serving/index.html and serving/dev.html] -- "POST /api/sync (video, audio)" --> API
  U -- "GET /api/jobs/{id} (poll)" --> API
  U -- "GET /api/jobs · GET /api/jobs/active · POST /api/jobs/{id}/cancel" --> API
  U -- "POST /api/jobs/{id}/nudge/{direction} (+/-)" --> API
  subgraph DOCKER["Docker container (Dockerfile)"]
    API[FastAPI app<br/>src/autosync/serving/app.py] --> Q[Job queue, 1 worker]
    Q --> T[scripts/autosync_sync.py<br/>same tool as the notebook]
    T --> SN[(SyncNet + S3FD weights<br/>/opt/syncnet_python)]
    T --> MD[(best.pt + confidence.json<br/>/models, mounted)]
    T --> J[(job folder: uploads + results<br/>deleted after 6 h or on request)]
  end
```

One job runs at a time. The server saves an atomic `job.json` snapshot and an append-only `job.log` in each
job folder under `AUTOSYNC_WORK`. On restart it restores queued jobs in order and marks previously running
jobs as interrupted. The browser keeps only the selected job ID and reloads progress from the server.
Cancellation stops the worker process tree and removes the job's media while retaining its history.
Completed job folders expire after 6 hours by default and can also be removed with "Delete my files now".
The sidebar mode cookie controls which job fields and templates the server returns. Both modes use the same
video aliases and nudge endpoint. The server applies the nudge and renders a new video with the existing media tool.

## 6. The training pipeline (how the model files were made)

```mermaid
flowchart LR
  C["1 Collect<br/>train: GRID, AVA<br/>Shofo: Val, timing fix, test"] --> PR[2 Preprocess<br/>crops, splits by person] --> E[3 EDA<br/>scripts/eda.py] --> TR[4 Train head<br/>scripts/train_head.py] --> EV[5 Evaluate on Val<br/>scripts/evaluate.py] --> CA[Calibrate on Calib<br/>scripts/fit_confidence.py] --> DE[6 Deploy<br/>Docker API + web page]
  EV -. locked tests once, after the freeze .-> LT[Test: GRID test speakers,<br/>CREMA-D, Shofo test videos]
```

The runs were done in Google Colab (notebook generated by `notebooks/make_notebook.py`), but nothing in serving
depends on Colab: the API needs only the two model files and the public SyncNet weights.
