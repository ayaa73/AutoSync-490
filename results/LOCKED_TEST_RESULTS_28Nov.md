# AutoSync: results of the locked final tests (run once, evening of 28 Nov 2026)

Source: the output of the cell `paste_cells/21-both_freeze_and_final_tests.py`, pasted by Rabab on 28 Nov 2026, 21:14 Beirut. The files are on Rabab's Drive in `autosync/eval/final/` (`T1_grid.csv`, `T_crema.csv`, `T_shofo.csv`, the `*_report` folders, `figures/`, `factors_shofo_test.csv`, `subgroups_shofo/`). Nothing was tuned on these sets: the system was frozen first (`FREEZE.json`, 28 Nov 15:22 UTC; best.pt sha256 `37e78674...`, calibrator `d0b391ea...`).

## 1. What was run

| Locked set | What it is | Size used |
|---|---|---|
| GRID test (`T1_grid`) | 8 lab speakers never seen in training | 2,400 clips exist; `--per-speaker 100` gives 800 clips per cell and 4,800 right/wrong-file pairs |
| CREMA-D (`T_crema`) | 91 emotional actors, test only (a different recording setup) | 840 clips, 799 per cell after 1 to 2 clips per group were left out as shorter than 2 s; 4,794 pairs |
| Shofo test (`T_shofo`) | 50 held-out English TikTok creators | 280 clips (28 groups of 10), 1,680 pairs |
| AVA movie test (`T2_ava`) | never prepared, **skipped** (to state in the report); movies are reported on Validation only | 0 |

Frozen system: `m1_mixclean_seed0` (107,553 parameters), confidence file `confidence_m1_mixclean_seed0_w80.json`, window of error **80 ms**, automatic line **0.823**, match 0.616, no-match 0.184, camera-sound 0.968, **timing fix +16.7 ms**. Cells: mode CAM (the video has its own camera sound) or VID (silent video) times level C0 clean / C1 medium / C2 hard damage, on synthetic recorders.

Two kinds of tables appear in the output, and they differ on one point: the `report.py` tables score the face model **without** the +16.7 ms timing fix (they are the raw head); the `final_figures.py` tables **add** the timing fix, as the tool does. The headline numbers below are the ones with the fix (the tool as delivered); the raw ones are the ablation.

## 2. Headline: accuracy within 80 ms (Acc@2f), with the timing fix, with 95 % intervals (bootstrap over speakers or clips)

| Set | CAM C0 | CAM C1 | CAM C2 | VID C0 | VID C1 | VID C2 | Mean of 6 |
|---|---|---|---|---|---|---|---|
| **GRID test** (800 per cell) | .960 (.945-.974) | .960 (.945-.974) | .608 (.575-.640) | .951 (.936-.966) | .845 (.820-.870) | .206 (.179-.235) | **.755** |
| SyncNet alone | .963 | .953 | .466 | .953 | .840 | .201 | .729 |
| **CREMA-D** (799 per cell) | .956 (.942-.969) | .971 (.959-.982) | .872 (.849-.895) | .924 (.905-.942) | .768 (.740-.797) | .279 (.248-.310) | **.795** |
| SyncNet alone | .935 | .947 | .830 | .924 | .770 | .268 | .779 |
| **Shofo test** (280 per cell) | .914 (.879-.946) | .911 (.879-.943) | .818 (.771-.861) | .929 (.900-.957) | .886 (.846-.921) | .311 (.257-.364) | **.795** |
| SyncNet alone | .918 | .929 | .782 | .914 | .893 | .307 | .791 |

Compared with Validation (same window, same system): GRID Validation mean .752 against **.755 on the locked GRID test**; real-life Validation .842 against **.795 on the locked Shofo test** (5 points lower on 50 unseen creators); CREMA-D has no Validation counterpart.

**Difference to SyncNet alone (points, mean of six cells): GRID +2.6, CREMA-D +1.6, Shofo +0.4.** Per cell the difference is within about 2 points everywhere except the **noisy-camera-sound cell (CAM C2): +14.2 (GRID), +4.2 (CREMA-D), +3.6 (Shofo)**.

## 3. Strict window (40 ms, Acc@1f), with the timing fix

| Set | CAM C0 | CAM C1 | CAM C2 | VID C0 | VID C1 | VID C2 | Mean | SyncNet alone mean |
|---|---|---|---|---|---|---|---|---|
| GRID test | .945 | .938 | .544 | .907 | .667 | .120 | .687 | .705 |
| CREMA-D | .911 | .924 | .831 | .885 | .733 | .242 | .754 | .673 |
| Shofo test | .729 | .732 | .646 | .768 | .732 | .204 | .635 | .545 |

At 40 ms the timing fix costs accuracy on the lab videos (GRID .687 against SyncNet .705; the McNemar test printed by the script, which runs at 40 ms with the fix, says SyncNet alone is better on GRID: 163 clips only the model right, 252 only SyncNet right, p = 1.5e-05) and helps a lot on real recordings (CREMA-D +8.1, Shofo +9.0 points). Both facts are consequences of the same +16.7 ms shift (fitted on real-life data). On CREMA-D the model is right where SyncNet alone is not (487 against 97, p = 1.9e-63) and on Shofo (235 against 84, p = 1.1e-17), mostly because of that shift. At the new 80 ms window the difference on GRID disappears (section 2).

## 4. Raw head without the timing fix (report.py), Acc@1f / Acc@2f, with the non-ML baseline

| Set, cell | face model (raw) | SyncNet alone | GCC-PHAT (camera sound, no ML) |
|---|---|---|---|
| GRID CAM C0 / C1 / C2 | .946/.960, .958/.960, .568/.608 | .949/.963, .950/.953, .440/.466 | 1.000, .993, .807 |
| GRID VID C0 / C1 / C2 | .940/.951, .804/.846, .163/.215 | .941/.953, .799/.840, .154/.201 | not applicable (no sound) |
| CREMA-D CAM C0 / C1 / C2 | .751/.931, .793/.946, .705/.857 | .757/.935, .793/.947, .682/.830 | .977, .960, .677 |
| CREMA-D VID C0 / C1 / C2 | .840/.906, .715/.766, .244/.280 | .855/.924, .720/.770, .230/.268 | n.a. |
| Shofo CAM C0 / C1 / C2 | .568/.918, .593/.929, .546/.814 | .568/.918, .593/.929, .521/.782 | 1.000, .989, .900 |
| Shofo VID C0 / C1 / C2 | .682/.914, .682/.882, .232/.329 | .682/.914, .693/.893, .214/.307 | n.a. |

McNemar (face model against SyncNet alone, Acc@1f, raw): significant gains only in the noisy-camera cell: GRID CAM C2 +12.8 points (107 against 5 clips, p = 5e-26, interval +8.9 to +17.2), CREMA-D CAM C2 +2.3 (29 against 11, p = .006), Shofo CAM C2 +2.5 (8 against 1, p = .039). One significant loss: CREMA-D VID C0 -1.5 (5 against 17, p = .017). Every other cell is not significant (p between .07 and 1).

**Reading (stated plainly, for the report):**
- The trained head reproduces on unseen data what Validation said: it matches SyncNet alone in clean and medium cells and is clearly better only when the camera sound is badly damaged (CAM C2).
- **Whenever the video has usable camera sound, plain sound-to-sound matching (GCC-PHAT, no ML) is more accurate than the face model:** GRID 1.000 / .993 against .96, Shofo 1.000 / .989 against .91-.93, and on the noisy cell GRID .807 and Shofo .900 against .608 and .818. The exception is CREMA-D CAM C2, where the face model (.872 at 80 ms) is far better than GCC-PHAT (.678). The tool already routes camera sound first; the face model is what is needed when there is no camera sound (silent video) or when it is too damaged, and for judging whether the audio belongs to the video. This is the honest answer to "is the ML justified".
- The hardest silent-video cell (VID C2) stays at .21 / .28 / .31 for the model and for SyncNet alone: the limit is the frozen SyncNet features, as the 24 earlier experiments indicated.

## 5. Match decision, automatic answers, wrong audio (final_figures, with timing fix)

| Set | Telling right from wrong audio (ROC AUC) | AUC by level C0 / C1 / C2 | Calibration error (ECE) | Automatic on right file | Automatic on WRONG file | "No match" on wrong file |
|---|---|---|---|---|---|---|
| GRID test | .751 | .96 / .87 / .61 | .030 | 1,810 of 4,800 (37.7 %) | **80 of 4,800 (1.7 %)** | 358 of 4,800 (7.5 %) |
| CREMA-D | .791 | .92 / .84 / .67 | .071 | 1,365 of 4,794 (28.5 %) | **45 of 4,794 (0.9 %)** | 510 of 4,794 (10.6 %) |
| Shofo test | .879 | .99 / .95 / .75 | .114 | 541 of 1,680 (32.2 %) | **2 of 1,680 (0.12 %)** | 189 of 1,680 (11.3 %) |

Validation comparison: wrong audio accepted by itself was 47 of 1,800 (2.6 %) on GRID Validation and 3 of 780 (0.4 %) on real-life Validation. Most wrong-audio pairs go to manual review rather than "no match".

Precision of the automatic answers (face model, `report.py`; the Calib target was 95 %; "coverage" = share answered by itself): GRID .918 / .918 / .848 (CAM C0 / C1 / C2) and .919 / .898 (VID C0 / C1), coverage .42 / .31 / .03 and .33 / .08; CREMA-D .938 / .927 / .932 and .955 / .978, coverage .31 / .26 / .07 and .18 / .06; Shofo .903 / .949 / .938 and .881 / .912, coverage .35 / .28 / .06 and .23 / .06. **So the 95 % promise fitted on Calib is not fully kept on unseen sets: the automatic answers were right 85 to 98 % of the time, mostly somewhat below 95 %.** The confidence is under-confident on real recordings (ECE .114 on Shofo, .071 on CREMA-D) and well calibrated on lab video (.030).

## 6. Fairness table, Shofo test (accuracy within 80 ms by group; groups are thirds of an automatically measured factor; 79 speaker tracks in total, 20 to 33 per group, so the intervals are wide)

| Factor | low | mid | high | Largest gap (95 % interval) |
|---|---|---|---|---|
| Face brightness | .81 | .78 | .80 | +0.03 (-0.07 to +0.14) |
| Face sharpness | .82 | .78 | .78 | +0.05 (-0.06 to +0.17) |
| Speech loudness | .78 | .79 | .84 | +0.05 (-0.07 to +0.18) |
| Noise floor (level of the quietest 10 % of 20 ms frames, dBFS) | .76 | .77 | **.88** | **+0.13 (+0.04 to +0.24), the only gap whose interval excludes 0** |
| Padding of the face crop | .79 | .84 | .78 | +0.06 (-0.06 to +0.17) |

Clip length, face coverage and black bars had no spread and are left out. **Reading:** no factor makes the tool worse in the way one would fear; the one significant gap goes the opposite way (clips with a louder noise floor were more accurate, .88 against .76). That is one of five factors tested without correction for multiple comparisons, on small groups, so it is reported as an observation and not explained. **Not measured:** demographic groups (gender, age, skin tone, language); no labels exist, and the data is English TikTok talking heads only.

## 7. What this means for the claims we may make

- **May claim:** on speakers, actors and TikTok creators never seen in training or tuning, the frozen system gives the right offset within 80 ms in about .76 (lab), .80 (CREMA-D) and .80 (TikTok) of the six synthetic-recorder conditions on average, the same level as on Validation (lab) or 5 points lower (TikTok); it never beats SyncNet alone by more than 2.6 points on average, and clearly beats it only when the camera sound is badly damaged; wrong audio is accepted by itself in 0.1 to 1.7 % of wrong-file pairs.
- **Must not claim:** "95 % of automatic answers are right" on unseen data (85 to 98 % were); "the ML model beats the non-ML baseline" in general (it does not when camera sound is usable); anything about demographic fairness; anything about movies on a locked test (AVA skipped).
- **Open from this run:** the per-cell numbers above are of the face model on synthetic recorder conditions; the end-to-end tool (camera-sound route first) was not scored as a single system on these sets. The six-case and demo runs and the human-versus-tool test cover the end-to-end behaviour.
