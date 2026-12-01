# AutoSync: the five generalization levers, and how to defend them

This code follows plan v6. Every number that controls timing lives in
`src/autosync/constants.py` (25 fps, 16 kHz, 40 ms frames, 31 offset classes, 2 s minimum
overlap). Sign convention: at video time t the recorder audio is at τ + t; τ < 0 means the
recorder started after the camera; e = τ̂ − τ, e > 0 means audio leads.

Run `python -m pytest -q` first. 109 tests cover the levers below with exact answers.

---

## Lever 1 · Varied training data (GRID + AVA films; CREMA-D held out)

**Code:** `data/sources.py`, `scripts/preprocess_grid.py`, `scripts/prepare_ava.py`, `data/crops.py`

- GRID gives clean, controlled talking faces. AVA films add real lighting, head poses, face
  sizes and languages. CREMA-D is never cached for training, validation or calibration; it is
  only the final cross-dataset test (T-CREMA).
- GRID crops come from SyncNet's own `run_pipeline.py`, so the frozen encoders see the input
  they were trained on. AVA crops use a line-by-line port of the same crop geometry with
  AVA's provided boxes (`test_crops.py` checks the geometry: face = 1/1.4 of the crop).
- Audio is cut to exactly the face track's frames (samples 640·f0 to 640·(f1+1)), so crop
  frame i and audio sample 640·i start together.
- **AVA was checked before use.** A 3-film pilot (crops + sync check) passed and the professor
  approved AVA (29 Oct), so it is used: 70 films cropped (16, 16b), films with a delayed sound
  track excluded (16c), a clean-clip subset kept (19j). Result: training on movies, all or clean
  only, did not beat GRID-only (19f, 19k), because most movie clips are noisy (only ~29 % clear).

*If asked "how do you know the model generalizes?":* it is trained on GRID (+ movies
and real-life talking-head videos in the ablations) and scored on CREMA-D, a dataset it never saw, plus your own recordings. The
GRID-only vs GRID+AVA ablation measures what the film data adds.

## Lever 2 · Strong audio and video augmentation

**Code:** `augment/audio.py`, `augment/video.py`, `data/conditions.py`

- Two separate things: the **evaluation levels** C0/C1/C2 (fixed definitions from section 01,
  identical for every method) and the **training chain** (broader random noise, music beds,
  reverb, codecs, band-limiting, resampling, gain, clipping, compression; colour, flip,
  affine, face downscaling to 20–100 px, blur, occlusion, H.264 CRF 23–40, frame-rate
  conversion, dropped/duplicated frames).
- CAM/VID is a separate axis: in CAM the camera audio is degraded and the recorder is the
  clean track + lavalier EQ + 40 dB noise floor; in VID the recorder itself is degraded.
- **The key property: augmentation never moves the audio in time**, because the offset
  label is fixed before augmentation. Filters are zero-phase, impulse responses are trimmed
  to their direct path, and MP3/AAC encoder delay is measured and removed. The tests run
  GCC-PHAT between the clean and the augmented signal for every function and every
  C-level × mode and require a lag of exactly 0 samples. Video augmentations keep the frame
  count and move a frame by at most one index.

*If asked "doesn't MP3 shift the audio?":* yes, encoders add priming samples; we measure and
remove it, and `test_codec_delay_is_removed` proves the lag is 0 after the round trip.

## Lever 3 · Pretrained SyncNet encoders (frozen) + trained match-and-offset head

**Code:** `models/syncnet.py`, `data/cache.py`, `inference/search.py`, `models/head.py`,
`train/head_data.py`, `scripts/train_head.py`

- Encoders: syncnet_python, frozen. Inputs copied from its demo (BGR 224 px crops, raw
  0–255; MFCCs on int16-scale audio). `scripts/check_syncnet.py` must reproduce the demo
  (AV offset 3, confidence ≈ 10) before anything else.
- **SyncNet's printed "AV offset" is −δ in our convention.** The wrapper converts it, so the
  two are never mixed.
- Full-file search: cosine similarity for every shift by FFT, only within
  −(Tv − 2 s) ≤ τ ≤ Ta − 2 s, scored on overlapping windows only, then 5 candidates at least
  16 frames apart.
- Head, one candidate at a time: input 33 × T (31 similarity channels for k = −15…+15, face
  confidence, recorder VAD at the candidate). Conv1d(33→128, k5) + ReLU, Conv1d(128→128, k5) +
  ReLU, attention pooling over unmasked frames, dropout 0.2, Linear→31 offset classes and
  Linear→1 match. **Measured: 107,553 parameters (≈ 0.11 M).**
- Labels: d* = round(τ / 40 ms), k* = d* − δ0. If |k*| ≤ 15 and the file is right, class
  k* + 15 and match = 1; otherwise match = 0 and no offset loss. τ̂ = (δ0 + ĉ − 15) × 40 ms.
- Loss = cross-entropy (offset, matching examples only) + BCE (match, all examples).
- Training: AdamW 3e-4, weight decay 0.01, 1-epoch warm-up + cosine, early stopping
  (patience 5, max 40), best checkpoint by Val Acc@1f in VID mode averaged over C0–C2,
  resumable checkpoints every epoch. Padding never changes the output (`test_shapes.py`).
- Embeddings are cached as int8 directions (cosine error < 2e-3, tested) and packed into a
  memory-mapped array, so training doesn't need all of them in Colab RAM.

*If asked "what does the trained part add?":* `syncnet_rule_offset` is SyncNet's own rule on
the same embeddings and candidates (baseline B2b). The head must beat it on Val.

## Lever 4 · Hard examples: near offsets and same-speaker negatives

**Code:** `data/shifts.py`, `data/sampler.py`

- Recorder files: τ ~ U(−10, 20) s with the lower bound raised so overlap ≥ 2 s. For τ < 0 the
  first |τ| s of the clip's audio are dropped, the rest starts at time 0, and those video
  frames are masked; the label stays the signed τ. Offsets are sample-exact
  (`test_sign_convention.py`: 0, +7, −7 frames and a fractional shift recover exactly).
- Example mix from v6: in sync 10 %, shifted 50 % (k uniform over −15…+15), wrong position
  10 %, wrong audio 30 % (other speaker 40 %, **same speaker, different sentence** 40 %,
  noise/music 20 %).
- **Hard near-offsets (our addition, switchable):** 25 % of shifted examples use |k| = 1–3
  frames, the decisions that decide Acc@1f; half of wrong-position examples sit just outside
  the window (|k| = 16–20). `--p-near 0` gives the plan's uniform k, and notebook cell 13
  runs that as the ablation.
- **A shortcut we closed:** if a clip's cached audio stopped at the clip edges, the pattern
  of empty (zeroed) entries would reveal the offset class. Every clip's audio is therefore
  surrounded by 2.5 s of other same-split speech before embedding (`pad_with_context`).

*If asked "is the model recognising the voice instead of timing?":* same-speaker negatives
make that useless during training, and the "wrong audio, same speaker" control checks it.

## Lever 5 · Leakage-free splits and honest testing

**Code:** `data/splits.py`, `scripts/make_splits.py`, `tests/test_no_leakage.py`

- Split by speaker (GRID 17/3/5/8), by film (AVA 40/5/5 from AVA-train, T2 = 15 from AVA-val),
  CREMA-D all test. Fixed seed 0. The code can balance by gender (`configs/grid_genders.csv`), but
  GRID's website gives only totals (18 male, 16 female), not each speaker's gender, so the splits
  are a seeded random draw. Say this in the report as a limitation.
- Split first, then derive: `derive_row` copies the parent's split and refuses to change it.
  Filler speech and babble come from the clip's own split only.
- `check_no_leakage` fails if a speaker, film or source is in two splits, a derived row
  leaves its parent's split, or any CREMA-D row is outside test. The tests show it catches
  each of these.
- Manifests are written sorted with fixed columns, so the SHA-256 in `hashes.json` is stable;
  the script refuses to rerun with a different seed.

---

## M2: fine-tuning SyncNet (approved 29 Oct)

**Code:** `train/finetune.py`, `scripts/finetune_syncnet.py`, test in `test_finetune.py`.

- Objective from the plan: for each video window, pick the in-sync audio window among the 31 shifts of the same
  clip, with the other clips' in-sync windows as extra negatives; cross-entropy over cosine × learned scale
  (temperature starts at 0.07). Strong augmentation on the fly; it never shifts audio, so the label stays exact.
- AdamW lr 1e-5, weight decay 0.01, at most 10 epochs, patience 5, 16 clips per batch; BatchNorm statistics frozen.
- **The pretrained model is the bar to beat:** it is scored on the same Val clips first (epoch −1). If no epoch is
  better, `best.pt` stays the pretrained weights, and the report says fine-tuning did not help.
- After fine-tuning: `check_syncnet.py --weights` (the demo must still give offset 3), re-embed every split with
  `--weights`, retrain the head, evaluate. M2 vs M1 is ablation (6).
- **Drive space:** a second cache needs about 6 GB. Before re-embedding, delete `MyDrive/autosync/cache/` (the
  per-clip M1 files; `processed/packed_grid.tar` holds the same data) and, if needed, the raw GRID zips
  (the crops in `processed/grid_proc.tar` are what every later step uses).

*If asked "doesn't fine-tuning on GRID ruin generalization?":* it can, which is why the learning rate is small,
augmentation is strong, AVA is added when ready, and the decision is made on Val against the pretrained score.

---

## Evaluation (section 06): how the numbers are made

**Code:** `eval/metrics.py`, `eval/confidence.py`, `inference/predict.py`, `scripts/evaluate.py`,
`scripts/fit_confidence.py`, `scripts/report.py`; tests in `test_metrics.py` (hand-computed values),
`test_predict.py`, `test_evaluate_pipeline.py`.

- **Realistic files, not cut-outs.** Each clip is hidden at a random signed offset τ ~ U(−10, 20) s inside a
  longer recorder file filled with other same-split speech, and the whole recorder file goes through the
  level's chain (C0/C1/C2; VID: recorder degraded; CAM: camera audio degraded). The search covers the whole
  file, so the model has to find the take, not just refine a known position.
- **One run gives offset, matching and rejection.** Clips are scored in groups of M = 10: each video against
  its own recorder (offset metrics) and the 9 others (top-1, MRR, no-match). Some of the 9 are the same
  speaker saying another sentence, so voice recognition alone can't win.
- **Methods on identical inputs:** M1 (ours), SyncNet (b) = the same embeddings and full-file range with
  SyncNet's own rule (minimum mean Euclidean distance, parabolic refinement, confidence = median − min),
  GCC-PHAT in CAM mode (confidence = peak-to-sidelobe ratio), B0 chance. `m1_coarse` (the search's best
  candidate before the head) shows what the head adds on top of the search.
- **Metrics:** Acc@1f (primary), Acc@2f, EBU R37 window, MAE, median, P90, bias; top-1 and MRR with M stated;
  McNemar (exact) and a speaker-cluster bootstrap interval for M1 − SyncNet (b). With only a few speakers in
  Val the interval is approximate, and the report must say so (the plan's main significance test is on
  CREMA-D, 91 actors).
- **Confidence (Calib only):** logistic regression for P(right file and |e| ≤ 2 frames = 80 ms). M1 uses its match and
  offset probabilities, the margin to the runner-up candidate, clip length, SyncNet's distance margin (depth of the dip)
  and face coverage (always 1.0 in the final model, because every track shows its face, so it carries no information);
  each baseline gets the same model on its own score. θ is the lowest threshold that keeps 95 % precision on Calib (at least 20
  accepted); θ_match maximises balanced accuracy. Fitting and scoring use 1 wrong-file pair per right-file pair
  (50 % no-match), stated in the report. ECE uses 10 equal-width bins.
- **Test sets are locked:** `evaluate.py --split test` refuses to run without `--frozen`.
- **Control:** `--shuffle-frames` shuffles the video frames; accuracy should fall to about chance.

*If asked "why not just test on 3-second clips?":* because a real recorder file is long and contains other
speech. Searching the whole file is the hard part, and it is what the tool has to do.

---

## Things to tell the plan / the professor

1. **Head size:** plan v6 says about 0.03 M parameters; the specified layers have 107,553
   (measured in `test_shapes.py`). The plan should say ≈ 0.11 M.
2. **Storage:** the plan's "150 KB per 3-s clip including 3 augmented versions" is one
   embedding sequence. With versions per level it is about 1.5 MB per clip even in int8, so
   the cache starts with 300 sentences per GRID speaker (the plan's own fallback).
3. **GRID clips are 75 frames**, shorter than run_pipeline's default minimum track (100), so
   preprocessing passes `--min_track 50`.
4. **AVA run length:** the plan keeps speaking runs ≥ 1 s, but the search needs 2 s of
   overlap, so `prepare_ava.py` defaults to ≥ 3 s.
5. **Hard near-offset oversampling** is an addition to the plan's mix; it is reported as an
   ablation against the uniform mix.
6. **GRID genders:** the plan asks for gender-balanced splits, but no per-speaker gender list
   was available, so the splits are a seeded shuffle.
7. **Not verified here:** SyncNet weights and real datasets could not be downloaded in my
   environment. Everything was tested on synthetic signals; the Colab cells 5 and 8 are the
   first real checks.

### Candidate rules (added 30 Oct)

The first Val evaluation showed M1 picking the wrong place in long recordings: its rule "highest match
probability among the cosine top-5" made gross errors, while SyncNet's mean-distance search found the
right place more often. evaluate.py now also records rules m1t1 (head refines cosine top-1), m1eu
(distance top-5, head picks), hyb (head refines the distance top-1) and every candidate with the head's
outputs, so `scripts/tune_rules.py` can test a fused rule offline. Rules are chosen on Val and confirmed
on Calib; Test stays closed.

Result on Val (30 Oct): the fused rule (`inference/rules.py`: match logit − w × normalised SyncNet distance,
w = 2, keeping SyncNet (b)'s sub-frame offset when the pick agrees within 2 frames) beat or tied SyncNet (b)
in all six cells (mean Acc@1f 0.756 vs 0.724) and is now M1 (`--rule fused`, constants `FUSE_W`). The weight
was chosen on Val, so the Calib run (step 12) is its unbiased check. `scripts/apply_rule.py` rewrites an
older evaluation file with the fused rule from its stored candidates (no SyncNet pass); the first rule
stays in the m1h_* columns for comparison.


Confidence (30 Oct): M1's confidence model also uses SyncNet's distance margin for the same file (`b_conf`),
and M1 has a second Calib-fitted logistic model, P(right file), used for match = yes / no and, in the
report, for ranking the M files. Reason: on Val, SyncNet's margin ranked the right file first far more
often than the head's match output (top-1 0.93 vs 0.67 on CAM C0).
