# Model card: AutoSync (m1_mixclean_seed0)

Draft of 24 Nov 2026, updated 28 Nov (80 ms window of error, final line 0.823; locked-test results of the evening of 28 Nov added). TikTok B and the hand-labelled subgroup audit are still TBD.
All numbers below come from the Validation split.

## What it does
AutoSync takes a video of a talking person and a separately recorded audio file. It decides **match / no match /
review**, estimates the **time offset** between them (25 fps, 40 ms per frame), and writes the synced video.
- **Model:** a frozen pretrained **SyncNet** (audio-visual embeddings) plus a small trained 1D-CNN **match-and-offset
  head** (107,553 parameters).
- **Decision:** a fused decision rule, then a **calibrated confidence** (logistic regression fitted on the Calibration
  split only) with **selective prediction**. The tool answers automatically only when the calibrated confidence passes
  a threshold chosen for 95 % precision on Calibration; otherwise it sends the clip to human **review**.

## Intended use
- Re-syncing a separately recorded voice track (lavalier mic, phone, dubbing booth) with a talking-head video:
  podcasts, interviews, lectures, short social videos.
- An assistant for an editor. Uncertain cases go to **review** with the best guess and +/- buttons for a manual fix.

## Not intended for
- **Deepfake or manipulation detection.** "No match" means "this sound does not fit these lips", not "this video is
  fake". A good lip-sync deepfake can pass.
- Identifying or verifying people. The model only uses mouth motion and sound.
- Surveillance, or any decision about a person.
- Music videos, singing, dubbed speech in another language, off-screen narrators, faces smaller than about 60 px.

## Training data
- **GRID:** 17 speakers, studio recordings.
- **AVA movie clips:** only clips that are clearly in sync.
- **Splits:** by speaker or video, so the same video or speaker never appears in two splits. Shofo has no creator labels; a same-face screening script exists (`scripts/same_face_check.py`, step 19y) but its output was not saved, so we cannot rule out that a creator appears in both training and test.
- **Shofo real-life talking-head clips:** the final model's training and its confidence lines (Calibration = GRID + clean movie clips, 3,756 pairs) use **no** Shofo clips. Shofo is used for Validation and as the locked Test (50 creators). The Shofo Calibration clips (292) were used for one thing in the final system: measuring the +16.7 ms timing fix (median error of the face model on real-life Calib, checked on real-life Validation). Shofo train clips exist, but only in experiments that were not adopted (19m / 19p training; variant E of the 80 ms refit, line 0.807, also used Shofo Calib).
- **CREMA-D and TikTok group B:** test only, and never looked at before the freeze.

## Results (Validation; Acc@1f = offset within 1 frame = 40 ms, the strict column; Acc@2f = within 2 frames = 80 ms, the window of error of the decision rule)

| Set | CAM C0 | CAM C1 | CAM C2 | VID C0 | VID C1 | VID C2 | mean |
|---|---|---|---|---|---|---|---|
| GRID | .990 | .990 | .445 | .975 | .805 | .090 | .716 (Acc@2f .752) |
| Real-life (Shofo) | .800 | .823 | .715 | .823 | .838 | .292 | .715 (with timing fix .740; Acc@2f .842) |
| Movies (AVA, clean) | 1.000 | .860 | .349 | .907 | .535 | .186 | .640 (Acc@2f .674) |

- CAM = the video has its own camera sound; VID = silent video.
- C0 / C1 / C2 = clean / medium / hard damage (noise, echo, compression, small face).
- TikTok A (11 clips, 4 known shifts each):
  - within 1 frame .52, or .61 with the offset-bias correction; within 80 ms .932 with the final 80 ms file (.977 with the old 40 ms file; the loss is two cases, see below);
  - relative to the clip's own sync .98;
  - another clip's sound synced automatically: 0 of 11.
- **Final confidence line 0.823** (the lowest confidence at which 95 % of automatic answers on Calib are within 80 ms). The
  professor suggested about 0.75; it was measured and not adopted. Same Val clips, wrong-file pairs accepted by themselves:
  GRID Val (1800 wrong-file pairs): 0.823 auto .189 (share of all cases answered by itself), right within 80 ms .929 (share of those automatic answers), wrong sound accepted 47; 0.75 auto .236, right .886, wrong 96.
  Real-life Val (780 wrong-file pairs): 0.823 auto .162, right .984, wrong 3; 0.75 auto .194, right .980, wrong 4.
  Calib (where the line is fitted): 0.823 right .951, 0.75 right .927. On TikTok A (44 cases) 0.823 answers 10 by itself and 0.75
  answers 11, all right; wrong sound synced by itself: 0 of 11 for both. So on real-life videos the two lines are almost the same;
  on lab videos 0.75 doubles the wrong sound accepted and drops precision below 95 %. The 95 % promise is met on Calib, not on every Val set.
- **Safety rule for the line (pre-registered 28 Nov) failed for both lines**: (a) no wrong sound synced by itself on TikTok A passed;
  (b) within 80 ms not lower than the old run's .977 by more than one case did not pass (.932). The cause is two cases that are
  not about the line: a 4-face clip where no face clearly matches (the guess flipped to another face) and a clip that is itself
  about 80 ms off (79.8 -> 80.2 ms). Reported as failed, not loosened.
- **Changed after the locked tests (3 Dec):** the no-match line was raised by hand from 0.184 to **0.40** after a wrong audio
  scored 0.362 and went to review. Chosen from that one example, not refitted on Calib. The locked results below used 0.184.
  A higher line rejects more wrong audio and also more right pairs. The page offers **Sync anyway** on a no-match result.
- **Locked test results (run once on the frozen system, 28 Nov 2026; mean over the six mode x level cells, within 80 ms, with the +16.7 ms timing fix):**

  | Locked set | Face model | SyncNet alone | Validation counterpart |
  |---|---|---|---|
  | GRID test, 8 unseen speakers (800 clips per cell) | .755 | .729 | GRID Val .752 |
  | CREMA-D, 91 unseen actors (799 per cell) | .795 | .779 | none |
  | Shofo test, 50 unseen TikTok creators (280 per cell) | .795 | .791 | real-life Val .842 |

  The head is clearly better than SyncNet alone only when the camera sound is badly damaged (CAM C2: +14.2 / +4.2 / +3.6 points);
  everywhere else it is within about 2 points. When the video has usable camera sound, plain sound-to-sound matching (GCC-PHAT, no
  ML) is more accurate than the face model (GRID 1.000 / .993, Shofo 1.000 / .989 at C0 / C1); the tool routes camera sound first and
  the face model matters for silent or badly damaged sound. Wrong audio accepted by itself: 80 of 4,800 pairs (1.7 %) on GRID,
  45 of 4,794 (0.9 %) on CREMA-D, 2 of 1,680 (0.12 %) on Shofo. **The 95 % precision of automatic answers fitted on Calib is not
  fully kept on unseen sets (85 to 98 %).** Confidence is under-confident on real recordings (ECE .114 Shofo, .071 CREMA-D) and well
  calibrated on lab video (.030). The AVA movie test set was never prepared (movies are reported on Validation only). TikTok B: TBD.
  Full tables and the 40 ms numbers: `LOCKED_TEST_RESULTS_28Nov.md` in the submission pack.

## Known limitations
- **Hard silent videos (VID C2)** are weak (.09 on GRID, .29 on real-life). The frozen SyncNet features are the
  bottleneck (a **representation bottleneck**): head retraining with more data, hard-example oversampling (20g),
  curriculum + focal loss (20k) and three SyncNet fine-tunes did not raise it by the 1-point bar.
- **Automatic answers are rare on real-life clips** (about 12 % of right-file pairs). Precision of automatic answers on
  real-life Val is .90, below the 95 % target. This is a **calibration shift** from Calibration to Val, and part of
  it is label noise: the clips' own soundtracks are themselves 1-2 frames off.
- Multi-face videos: the tool tracks every face and picks the speaking one. Camera cuts between people can split
  tracks.

## Fairness and bias (Responsible ML)
- **GRID:** has few speakers and no reliable gender labels, and its studio setting does not show real-life variety.
- **Real-life data:** Shofo is English TikTok talking heads; other languages are under-represented.
- **Automatic factors (no labelling):** `scripts/clip_factors.py` measures face brightness, face sharpness, speech
  loudness, noise floor, clip length and face coverage for every held-out Shofo test video, cuts each into low / mid /
  high thirds of that set, and the same report gives the accuracy per third. The bootstrap resamples whole videos, not
  clips, because clips of one video are not independent. **Results (Shofo test, 79 speaker tracks, accuracy within 80 ms by third of each
  factor):** face brightness low .81 / mid .78 / high .80; sharpness .82 / .78 / .78; speech loudness .78 / .79 / .84; padding .79 / .84 / .78;
  none of these gaps excludes zero. Noise floor low .76 / mid .77 / high .88: gap +0.13 (95 % interval +0.04 to +0.24), the only one that
  excludes zero, and in the opposite direction from the feared one (clips with a louder noise floor were more accurate). It is one of five
  factors, without correction for multiple comparisons and with 20 to 33 tracks per group, so it is an observation, not an explanation.
- **Audit by hand-labelled groups:** `scripts/subgroup_report.py` reports the metrics per subgroup with 95 % bootstrap
  CIs and the largest gap between groups. Subgroups: light, face size, glasses, beard, people on screen, language, speech rate, perceived
  gender, skin tone (Monk scale grouped into 3). The TikTok B test clips are labelled by two annotators. The labels
  are perceived, not self-reported: a limitation. Groups with fewer than 5 clips are reported as "too few to judge".
  Results: not run yet (no labels exist; to be limited to TikTok B or stated as a limitation).

## Privacy
- **Uploads:** deleted after 6 h or on request (DELETE /api/jobs/{id}). Nothing outside the job folder is logged.
- **Optional feedback log:** stores no file names, no IP addresses and no media.
- **Rate limiting:** kept in memory only.
- **Report and slides:** show no third-party faces (blurred). The code repository holds no data, faces or audio; it holds only the small trained head and calibrator
  (`models/`, checked by SHA-256).
- **Licences:** GRID CC BY 4.0, CREMA-D ODbL; Shofo is a gated dataset used under its access terms; AVA annotations
  are CC BY 4.0 and the films are used for research only. (Check each against the dataset page before submission.)

## Robustness
- **Training augmentation:** noise (MUSAN), room echo (RIRs), MP3 and video compression, small faces and a hidden
  mouth.
- **Validation:** results are reported per damage level (C0-C2) and per factor (19z).
- **Upload checks:** the API rejects unreadable, too short or too long files with a plain error before running.

## Misuse and mitigation
- **Risk:** the sync step can make dubbed or swapped audio look natural.
- **Mitigations:**
  - The tool never changes the picture or the sound content, only the timing.
  - The report shows the confidence and the decision.
  - Another clip's sound is rarely synced automatically. On Val, with the current thresholds: GRID 21 of 1200
    (same-speaker hard negatives), real-life 1 of 780, movies 0 of 258. On TikTok A: 0 of 11.
