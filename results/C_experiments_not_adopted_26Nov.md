# AutoSync: everything we tried that did not work (26 Nov, numbers corrected)

> **Status note added 28 Nov 2026 (interim pack).** Written 26 Nov. Since then one more experiment was closed: the window vote (20z) passed its Validation rule but gave no real gain on TikTok A, so it stays off (24 experiments not adopted in total). "Within 1 frame" here is the old 40 ms window; the headline window is now 80 ms. Rules for every experiment were written before the result.

Why this document exists: the professor values evidence. Every experiment below had a **keep rule written before the result**, so a "no" is a result, not a failure. Numbers come from the Validation split unless stated. Source of every number: `report_notes.md` (dated entries, in `../04_Research_Log/`).

**Correction (25 Nov):** a paired comparison on identical cases found that the final model's GRID Validation file covered only 200 clips (speakers s13 and s9) while every other head was scored on 300 (s13, s5, s9). Speaker s5 is easier, so earlier GRID differences were about 1 point too good for the other heads. The final model was scored again on all 300 clips; the GRID numbers below are the 300-clip ones (old 200-clip numbers are named where they differ). Real-life and movie Validation were never affected.

**The one lesson behind almost all rows:** every change to the trained head stayed within about 1 point, and every change to SyncNet itself made things worse or left them level. The limit is in the frozen SyncNet features (the **representation bottleneck**), not in the amount of data or the training tricks.

## 1. Training changes

| Step | What we tried | Result | Decision |
|---|---|---|---|
| 19b-19d | More GRID speakers (all 17 instead of a few) | Same as the smaller model on Val: CAM C0/C1/C2 .957/.963/.457, VID C0/C1/C2 .970/.830/.133 | No gain: we need diversity, not more of the same |
| 19e | Training without the strong augmentation | Same within 1 point on GRID Val | Do not claim that augmentation helps |
| 19f | Add 70 AVA movie films | On movie Val: mix = all = SyncNet. GRID CAM C2 slightly worse (.42 vs .46) | Not helpful. Only about 29 % of movie clips are really in sync |
| 19k | Train on the clean movie clips only | GRID mean .716 vs .718; clean movies .640 vs .636 | No gain: label noise was not the main limit |
| 19m | Add Shofo TikTok clips to training | TikTok A within 1 frame .52 (same as the final model), relative accuracy .93 vs .98 | Not better, final model kept |
| 20g | Hard-example oversampling (hardest level half of the time) | GRID -0.3 on all 300 clips (-0.8 on the 200 clips shared with the old baseline), real-life -0.1 (rule: GRID +1 and real-life not below -0.5) | Not kept |
| 20k | Curriculum learning (easy, then medium, then hard) plus focal loss | GRID -0.1 on 300 clips (+0.5 against the old 200-clip baseline), real-life +0.1, movies -0.8. With the old baseline: GRID VID C2 .090 to .140, but CAM C0 .990 to .957 | Not kept: accuracy moved from easy to hard cases, the mean did not pass +1 |
| 20t | Attention (Transformer) head over the whole window, 290,465 parameters | GRID +1.1 on 300 clips (+0.4 on the shared 200; about +0.4 on s13 and s9 and +2.5 on s5), real-life +0.1, movies +3.4 (43 clips). Easy clean GRID cells lower with the old baseline (CAM C0 .990 to .943). **TikTok A (11 clips, 44 cases, decision-level check 20t-2):** within 1 frame .523 vs .614, relative accuracy .909 vs .977, automatic share .091 vs .091, wrong sound never synced in both | Passed the Val rule narrowly, then failed the decision-level check on TikTok A (rule written before: not lower by more than one case, and a wrong sound never synced). **Not adopted.** The Val gain did not carry over to real clips. Also 2.9 times the 100k parameter limit |
| 31 Oct | A learned ranker to pick the right file | No gain | Dropped |
| 19g, 19g2 | Fine-tune SyncNet itself (all-pairs negatives, then in-clip negatives) | First run broken (NaN gradient scaler), fixed. Fixed runs: no epoch beat the original; C2 fell from .35 to .25 by epoch 4 (forgetting); best .763 vs .770 | Dropped. SyncNet stays frozen |
| 19p | Partial fine-tune of the last SyncNet layers | Level with the original on Val (details in `report_notes.md`) | Dropped |
| 20e-D | Retrain the head on cleaned sound | Stopped after 500 of 5,363 clips in 4.6 h (33 s per clip: about 2 more days and about 100 compute units for an expected 0-2 points) | Stopped on purpose |
| 20j, 20j-2 | Knowledge distillation: a head with half the width (33,313 instead of 107,553 parameters) that copies the final model | Val: GRID -0.7 on all 300 clips (-1.1 on the 200 shared clips), real-life -0.1, movies -0.4 (rule: -0.5 or better on both GRID and real-life: missed on GRID). TikTok A (11 clips, 44 cases): within 1 frame .523 vs .614, relative accuracy .932 vs .977; automatic share 18 % vs 9 %; another clip's sound never synced in both | Not adopted (rule written before: not lower by more than one case). Reported as the lighter option: 69 % fewer head parameters, equal on real-life Val and 0.7 points lower on GRID Val. Speed was not measured |
| 20y | A head just under the professor's 100k line: width 120, 96,033 parameters, final model's recipe (seed 0 decides; a second seed is information only) | Val, mean within 1 frame against the final model, same 300 GRID clips: GRID .717 vs .721 (-0.4), real-life .708 vs .715 (**-0.8**; rule: not lower than -0.5), movies .628 vs .640. Weakest on the noisy camera case (real-life CAM C2 .715 to .669). Second seed real-life .717, so two runs of the same head differ by about 0.9 points, the size of the gap to the final model | Not adopted (rule fixed before: GRID and real-life each not lower than -0.5 AND under 100,000 parameters; real-life missed by 0.3). TikTok A check not run. The final model stays at 107,553 parameters (7.5 % over 100k), reported with the 33k and 96k heads as the lighter options that did not pass |

## 2. Inference changes (no training)

| Step | What we tried | Result | Decision |
|---|---|---|---|
| 19h | 10 candidate guesses instead of 5 | Recall up (CAM .77 to .94, VID .66 to .83) but accuracy only CAM C2 .457 to .503, VID C2 .133 to .140, VID C1 -1.7 | Keep 5 |
| 19n | A second pretrained expert (Wav2Lip lip-sync) next to SyncNet | Adds nothing on Calib (-0.1 point); alone much weaker than SyncNet | Dropped (the professor allowed it; the data said no) |
| 18c | A 30 s window instead of 20 s | Automatic share 0 vs 0 | Keep 20 s |
| 20e | Sound cleaner (DeepFilterNet3) at test time | Val better (real-life .715 to .729, GRID .716 to .748). TikTok A with the same timing fix on both: within 1 frame .614 to .500; automatic share .09 to .21; wrong sound never synced | Not adopted (rule: within 1 frame must not be lower) |
| 20u | Ensemble: average the outputs of three trained heads (final, 20g, 20k) | Val mean within 1 frame: GRID 72.1 to 72.1 (+0.0 on 300 clips; +0.5 against the old 200-clip baseline), real-life .715 to .715, movies .640 to .636. Same pattern as its members: easy clean GRID cells lower (CAM C0 .990 to .957), hard silent cells higher (VID C2 .090 to .143) | Not kept (rule: GRID +1 or more AND real-life not below -0.5). The members share the same frozen SyncNet features, so their errors are correlated and averaging them adds little |
| 20z | Window vote on long inputs (12 s or more): repeat the search on 10 s pieces (step 5 s) and take the offset most pieces agree on; if it disagrees with the normal answer the result is forced to review | Shofo Validation rejoined into 23 long tracks, 138 paired cases: within 1 frame .761 to .783 (+2.2 points), 3 cases repaired, 0 broken, 13 sent to review. Gains only in the noisy-camera cases (.739 to .826); silent-sound cases still mostly wrong (12 of 23 more than 1 s away). 15 s pieces: +0.7 (reported only). Only 3 cases changed (sign test p about 0.25) | Passed the Validation rule fixed before (at least +1.0, repaired at least twice the broken, at least 100 cases) but **not adopted**: on TikTok A (11 clips) it fixed 0 cases and broke 1. Thin evidence |

## 3. Confidence and thresholds

| Step | What we tried | Result | Decision |
|---|---|---|---|
| 19v | Refit the confidence lines with real-life clips in Calib | TikTok A automatic share fell to 0-2 %, no accuracy gain | Not adopted |
| 20h | Add agreement features (does the face model agree with SyncNet alone?) | Pooled Calib: real-life automatic share .032 vs .117. Original Calib: .103 vs .117 | Not kept. SyncNet's distance curve is already inside the fused rule, so agreement adds no new information |
| 20m | One set of thresholds per input mode (CAM / VID) | GRID: wrong sound synced automatically 21 to 0 of 1,200, but automatic share .337 to .090. Real-life: automatic answers only 89.6 % right (need 95 %) | Not kept |

## 4. Not tried (and why)

- **LRS2 / LRS3 / VoxCeleb:** need licences and weeks of GPU time.
- **Phonemes (CMU dictionary, Whisper), a new lip-reading front end (lipformer / ViT), self-supervised pretraining, lip-to-speech:** each needs a new model and large datasets, so they are future work.
- **Stuttering speech:** no data source in time.
- **Other languages:** Shofo is English only. Only a few hand-picked clips can test it, or the report states it as a limit.

## 5. What did work (for balance)

- **Fused decision rule:** on unseen speakers, CAM C2 +11.7 points over SyncNet alone (p = 1e-8), level elsewhere.
- **Three-band decision** (automatic / review / no match) with thresholds fitted on Calib for 95 % precision, and 0 wrong sounds synced automatically on TikTok A.
- **Offset bias fix (20f):** +16.7 ms. Real-life Val .715 to .740, TikTok A .523 to .614.
- **Data bug fixes:** the 25 fps conversion bug (two duplicated first frames), the clip-sync filter, the same-face leak test.

## 6. Sentence for the report

"We ran 24 experiments to improve the hard cases, most of them with a keep rule fixed before the result. None was adopted (the smaller head 20j was 0.7 points lower on GRID Validation and worse on the phone-style test; the attention head 20t gained 1.1 points on GRID Validation but was worse on TikTok A; the 96k-parameter head 20y was 0.8 points lower on real-life Validation (rule: at most 0.5)): head training changes moved Validation accuracy by less than one point, and changes to the pretrained encoder reduced it. We therefore report the representation of the frozen pretrained encoder as the limiting factor and give the evidence above."
