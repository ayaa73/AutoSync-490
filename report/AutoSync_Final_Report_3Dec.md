# AutoSync: Final Project Report

**EECE 490/690 – Introduction to Machine Learning**
**Team:** rabab Kanaan and Aya Halawi
**Date:** December 3, 2026

## Where to Find Each Criterion

Repository: https://github.com/ayaa73/AutoSync-490 (public). Section numbers below are the sections of this report; one command checks the model and one command rebuilds the main comparison (see `REVIEWER.md` in the repository).

| # | Criterion | Answered in | Evidence in the repository |
|---|---|---|---|
| 1 | User and problem | Section 1 | Angie's recorded account (YouTube link in Section 1); sources listed in Section 1 |
| 2 | Definition of success | Section 2 | Section 2 (95% target, 80 ms window); `docs/SIX_CASES.md` |
| 3 | Current alternative | Section 3 | `src/autosync/baselines/gcc_phat.py`; `results/LOCKED_TEST_RESULTS_28Nov.md` (GCC-PHAT, SyncNet alone) |
| 4 | ML design decision | Section 4 | `results/C_experiments_not_adopted_26Nov.md`; `results/RESEARCH_LOG.md`; `scripts/match_ablation.py`; `scripts/compare_models.py` |
| 5 | Data and test validity | Section 5 | `src/autosync/data/splits.py`; `scripts/same_face_check.py`; `models/FREEZE.json` (freeze record) |
| 6 | Measured user outcome | Section 6 | `results/LOCKED_TEST_RESULTS_28Nov.md`; per-clip files in `results/per_clip/` |
| 7 | Failure analysis | Section 7 | `scripts/why_low_confidence.py`; `results/DEMO_V2_RESULTS_28Nov.md` |
| 8 | Approved constraint | Section 8 | `docs/LOAD_TEST.md`; `results/LOAD_TEST_RESULTS_29Nov.md` |
| 9 | Responsible ML | Section 9 | `docs/MODEL_CARD.md`; `scripts/subgroup_report.py` |
| 10 | Working application | Section 10 | `Dockerfile`; `src/autosync/serving/`; `scripts/run_gui.py`; `README.md` (Run it); `docs/screenshots/` |
| 11 | End-to-end reliability | Section 11 | `tests/test_api_robust.py`; `results/DEMO_V2_RESULTS_28Nov.md`; `results/LOAD_TEST_RESULTS_29Nov.md`; demo video links in Section 11 |
| 12 | Recommendation and depth | Section 12 | Section 12; `results/RESEARCH_LOG.md` (the full chain of decisions) |
| 13 | Independent reproduction | Section 13 | `scripts/rebuild_locked_table.py` with `results/per_clip/`; `models/SHA256SUMS`; `REVIEWER.md`; `CONTRIBUTIONS.md` (who did what) |

## 1. User and Problem

**The User and the Task:** The primary users of AutoSync are filmmakers, podcasters, reel creators, influencers, and video editors who routinely record audio and video on separate devices (dual-system sound). Industry workflow guides describe recording sound separately as the typical modern practice, and note that the two recordings must then be synced in post-production (No Film School, 2020). Manual audio-video synchronization is therefore a common and time-consuming step in post-production.

Film-school teaching material treats this as a standard step. A CalArts School of Film/Video technical guide (2026) tells students: "it's time to sync your audio files and camera files so that you can edit using the mic(s) of your choice." No Film School (2020) says that "any time they are recorded separately, they have to be synced in post-production."

Videomaker, a video-production magazine, writes that "virtually all film sound is recorded on separate devices" and that dual-system sound "requires some extra effort" in shooting and editing (Videomaker, "Dual-System Sound"; the article is by its contributing editor Hal Robertson, and the page shows no date).

**Tracing a Real Case:** We discovered the severity of this problem through a real user: Angie, a friend of our team and a student majoring in Media and Communications at the American University of Beirut (AUB). For a final film assignment, Angie had to sync separately recorded audio and video using CapCut. Because she had to align the audio by hand, by eye and ear, syncing 30 minutes of audio and video took her 5 to 6 hours. Her videos had their own camera sound, so the problem was not a missing camera track: aligning it by hand was slow and error-prone even then. Furthermore, any single mistake in her manual alignment cost her hours of corrective work. We experienced this cost firsthand during our own independent project when our microphones failed; we were forced to record video and audio separately on our phones, and syncing the footage manually consumed hours of our time.

**How Often:** In our experience, influencers and content creators need this on a daily basis, every time they film content with audio recorded apart from the camera. Filmmakers need it when filming a movie in which the actors are far from the camera, because the camera microphone cannot capture their voices and the sound must be recorded separately and synced afterwards. We have no count for how many people do this, so we describe it as our experience and do not claim a statistic.

**The Decision and Its Consequence:** When an editor uses AutoSync, the tool must make a critical decision: is the tool confident enough to sync the files automatically, or must it flag the case for manual human review? The consequence of this decision is high. If the tool makes a wrong automatic sync, it ruins the take, forcing the editor to manually salvage the footage, which defeats the purpose of the tool. If the tool correctly auto-syncs, it saves the editor the manual work. If it correctly flags an uncertain case for review, it prevents a harmful wrong-sync error while providing a best-guess offset for the editor to quickly adjust.

**Credible Published Evidence:** The cost of a wrong sync breaks the viewer's experience. According to the ITU-R BT.1359-1 (1998) standard for broadcasting, viewers begin to detect sound-to-picture offsets at about +45 ms (sound ahead) or -125 ms (sound behind), and find them unacceptable beyond about +90 ms or -185 ms. Similarly, the EBU Technical Recommendation R37 (2007) states that at the transmitter, sound must not precede the picture by more than 40 ms, nor follow it by more than 60 ms. One video frame at 25 fps lasts 40 ms. A two-frame offset (80 ms) with the sound ahead is therefore above the average detection threshold (+45 ms) but below the acceptability limit (+90 ms). Our 80 ms window is a usable-quality window, not a broadcast-grade one: it is wider than the EBU limits (40 ms / 60 ms). A tool that syncs video by itself must therefore be calibrated to stay within this window, or it must hand the decision to a human.

*Recorded statement by the user:* In a recorded video, Angie herself describes the syncing problem in her assignment and states that syncing took her a very long time (30 minutes of footage took 5 to 6 hours): https://youtube.com/shorts/wWenwpMX_mo. This is the user's own first-hand account of the cost. AutoSync was not run on her assignment; the video documents the problem, not a result.

*Sources:* ITU-R BT.1359-1 (1998), https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1359-1-199811-I!!PDF-E.pdf; EBU R37-2007, https://tech.ebu.ch/publications/r037; No Film School (2020), https://nofilmschool.com/how-sync-audio-modern-video-production-workflows; CalArts School of Film/Video, 2 Pop technical support guide (2026), https://2pop.calarts.edu/technicalsupport/sync-in-davinci-resolve/; Videomaker, "Dual-System Sound", https://www.videomaker.com/article/c4/13523-dual-system-sound/; Chung, J. S. and Zisserman, A., "Out of Time: Automated Lip Sync in the Wild", ACCV 2016 Workshops, LNCS 10117, pp. 251-263, https://doi.org/10.1007/978-3-319-54427-4_19; Ipser, A. et al., "Sight and sound persistently out of synch", Scientific Reports 7, 46413 (2017), https://www.nature.com/articles/srep46413

## 2. Definition of Success

**Metric and User Outcome:** We define success as Accuracy within 80 ms (Acc@2f), meaning the predicted offset is within 2 video frames of the true offset. This metric reflects the user outcome because the ITU-R and EBU standards show that offsets of a few frames start to be noticed by viewers. The 80 ms window (two frames) was set with the professor on 28 Nov 2026; it is inside ITU's acceptability limit (+90 ms / -185 ms) but wider than the EBU broadcast limits, so we also report the stricter 40 ms (one frame) column.

**Observable Acceptance Condition:** The tool must achieve a 95% precision target for automatic answers (fitted on a held-out Calibration split). This means that when the tool decides to sync the video by itself without human intervention, it must be correct 95% of the time within the 80 ms window. The confidence line that gives this precision on the Calibration split is 0.823.

**Justification (from the user's workflow):** The 95% target is where the user can act on the answer without checking it. When the tool's confidence is at or above the line, the answer is marked automatic and the user can take the synced video without reviewing it by hand. Below the line, the tool marks the case for review and the user is advised to watch the video before using it. With a 95% target, about 1 automatic answer in 20 may still be wrong (on the unseen test sets it was 85% to 98%, see Section 6), and the review band catches the uncertain cases. If the user finds the result not optimal, the application lets them shift the audio by hand (+/- buttons of 10 ms, 1 frame or 0.5 s), hear the change at once, and download that version. The tool is worth using if it saves the editor the manual syncing for the automatic cases and gives a best-guess starting point for the review cases. We measured how many cases that is: on the locked test sets the tool answered by itself for 37.7% (GRID), 28.5% (CREMA-D) and 32.2% (Shofo) of right-file pairs, so about one case in three needs no manual sync, and the rest come with a best-guess offset and the +/- buttons. The demo videos of the working website (listed in Section 11) show this workflow from upload to the synced video.

## 3. Current Alternative

**Credible Simple Baseline:** We implemented and evaluated GCC-PHAT (sound-to-sound waveform matching), a classical method that needs no machine learning and works only when the video has its own camera sound. We also evaluated SyncNet alone (the pretrained face model without our trained head). The third alternative is today's practice, syncing by hand by eye and ear. We have two first-hand records of its cost: Angie's assignment (30 minutes of footage took 5 to 6 hours, Section 1) and our own attempt, in which syncing a 30-minute video by hand in CapCut took about 4.5 hours and was very hard. In a small comparison, we took the same clips with their original, correctly synced audio and video, deliberately shifted the audio by a random amount, and two team members each tried to sync it back by hand in CapCut. We then compared each result with the original correct video. They ended up off by 120 ms and 160 ms, and neither noticed the remaining error by eye and ear. Both errors are larger than the 80 ms window we use to count AutoSync as correct, so a manual result can look right and still be wrong. This fits the published viewer tests behind ITU-R BT.1359-1 (at least 15 assessors), which found that offsets are not detected on average until about +45 ms (sound ahead) or -125 ms (sound behind): a person syncing by eye and ear cannot see an error smaller than that, and our two errors are about that size. A peer-reviewed study of lip-voice perception (Ipser et al., Scientific Reports, 2017) found that people's best-perceived sync point sat at an average auditory lag of about 100 ms and "varied widely between individuals", so what looks in sync to one person can be off by around 100 ms. This is only two people, so we report it as a small check and not as an average. These are team-reported times, not a controlled stopwatch test with several editors, so we use them as evidence of the order of magnitude and do not claim a precise average. Syncing by hand costs hours per recording. AutoSync takes about half a minute for a 20-second clip on a GPU (35.1 s on a T4 GPU, 120.7 s on CPU only, Section 8), and about one case in three needs no manual step.

**Settings and effort:** The comparison was not tilted toward our model. GCC-PHAT (Knapp and Carter, 1976) has no trained weights and no tuning on our data; its only settings are the range of offsets it searches (the offset must leave at least 2 seconds of overlap) and the confidence line, which was fitted on the same Calibration split, with the same 95% rule, as for the face model. SyncNet alone and AutoSync were scored on the same cases and the same 80 ms rule. The one thing that explains the large differences is available information: GCC-PHAT is near perfect when the camera sound is clean and cannot run when it is absent, while the face model works without it. We used GCC-PHAT as published, without tuning it on our data; tuning could only help it where camera sound exists, and it would still not run on a silent video.

**Why the face-based method is a credible alternative:** AutoSync's face model builds on SyncNet (Chung and Zisserman, "Out of Time: Automated Lip Sync in the Wild", ACCV 2016 Workshops), published work whose stated goal is "to determine the audio-video synchronisation between mouth motion and speech in a video" and whose network "is used to determine the lip-sync error in a video." We use that pretrained network frozen and add our own trained head for the match decision, the offset and the confidence. We measured SyncNet alone as a separate baseline (.729, .779, .791), so the gain of our head is reported against it, not assumed.

**Fair Comparison:** Both baselines were evaluated on the same locked test sets (GRID, CREMA-D, Shofo) and the same damage levels (Clean/Medium/Hard). GCC-PHAT was compared only in the camera-sound conditions, because it cannot work on a silent video.

**What makes AutoSync different:** Waveform-based sync compares the sound recorded by the camera with the separate audio, so it needs sound in the video. Our GCC-PHAT baseline shows this: it is .99 to 1.00 accurate with clean or medium camera sound but cannot work on a silent video. AutoSync's face model matches the speaker's lips to the speech, so it can still estimate an offset on a silent video. It also says whether the audio belongs to the video at all, and gives one of three answers (automatic, review, or no match) instead of a single guess.

**Result:** GCC-PHAT is highly accurate (.99 to 1.00) when the video has clean or medium camera sound. It cannot be used on silent videos, and it is weaker when the camera sound is heavily damaged. AutoSync's design checks whether available information explains the difference: it routes camera sound to GCC-PHAT first, and relies on the ML face model only when the camera sound is missing or too damaged to trust.

## 4. ML Design Decision

**Isolating the Team's Design:** Our core ML design addition is a fused decision rule (combining our trained head's logit with SyncNet's distance score) and a calibrated confidence threshold for selective prediction.

**How Our Model Differs from SyncNet and the Other Pretrained Models We Tried:** 

| | Original SyncNet | Fine-tuned SyncNet (tried, not used) | Wav2Lip lip-sync expert as a second model (tried, not used) | AutoSync (final) |
|---|---|---|---|---|
| What it is | Pretrained audio and face encoders; gives a distance for each possible offset | Same network with its weights retrained on our data (three attempts: all layers, all layers with in-clip negatives, last layers only) | A second pretrained lip-sync network (Prajwal et al., ACM MM 2020), added as a second vote with no retraining | SyncNet encoders kept frozen, plus our own trained 1D-CNN head of 107,553 parameters |
| Output | An offset guess | An offset guess | A second offset score | A match yes/no, an offset, a calibrated confidence, and one of three answers (automatic, review, no match) |
| Camera-sound handling | None | None | None | Routes to GCC-PHAT first when camera sound is good, and uses the face model otherwise |
| Result in our tests | Baseline (.729, .779, .791) | Never beat the original on Validation (within 1 frame). Full fine-tuning: best .763 against .770 for the original, and the hard noisy cell fell from .35 to .25. Last layers only: .730 against .740, and the hard noisy cell fell from .28 to .21. The network forgot part of what it learned from its large original training set | Added nothing on Calibration (-0.1 point), and alone it was much weaker than SyncNet; dropped under our keep rule (chosen on Validation, checked on Calibration) | .755, .795, .795; +14.2, +4.2, +3.6 points on badly damaged camera sound |

The fine-tuning and Wav2Lip numbers come from the Validation and Calibration splits, where we chose the design; only SyncNet alone and the final model were run on the locked test sets, as the table in Section 6 shows.

In short, SyncNet answers "where is the offset?"; AutoSync answers "does this audio belong to this video, what is the offset, how sure are we, and should a person check?" We did not fine-tune SyncNet in the final model: three fine-tuning attempts made it worse, so we keep it frozen and train only the head. The decision, the keep rules and the numbers for each attempt are in the experiments-not-adopted list in our hand-in files.

**Controlled Comparison:** We isolated what our design adds through ablation. On the Calibration split, the fused rule added +11.7 points of accuracy on hard noisy camera sound (CAM C2, McNemar p = 1e-8) compared to SyncNet alone. The same comparison was repeated on the locked test sets, which were opened once after the freeze: the face model with our head gains +14.2 points (GRID), +4.2 (CREMA-D) and +3.6 (Shofo) over SyncNet alone on badly damaged camera sound (CAM C2), and +2.6, +1.6 and +0.4 points on average over all six damage conditions (full table in Section 6). So the design's gain shows up on unseen data, not only on the split where we chose it, and it is clearly there only where SyncNet alone is weakest.

**Head size: what a smaller or larger head would change.** The trainable part is the only thing we chose to vary, so we compared it directly (Validation, mean within 1 frame, same GRID clips; TikTok A is our 11 phone-style clips):

| Head | Parameters | Result against the final head | Decision |
|---|---|---|---|
| Half-width head (copies the final model) | 33,313 | GRID -0.7 (rule: at most -0.5); TikTok A .523 against .614 | Not adopted |
| Width-120 head | 96,033 | GRID -0.4, real-life -0.8 (rule: at most -0.5); weakest on noisy camera sound (.715 to .669) | Not adopted |
| **Final head** | **107,553** (0.4 MB) | Reference | **Adopted** |
| Attention head over the whole window | 290,465 | GRID +1.1, but TikTok A .523 against .614 and easy clean cells lower (.990 to .943) | Not adopted |

Both smaller heads (33,313 and 96,033 parameters) lost to the final head under rules we fixed before the results, so we kept the final one. The head costs 0.4 MB and adds one small forward pass on top of frozen SyncNet. What it adds is measured above: +14.2, +4.2 and +3.6 points on badly damaged camera sound, and the match yes/no and calibrated confidence that SyncNet alone does not give. One honest limit: TikTok A is only 11 clips (44 cases), so the real-life part of these comparisons is small.

**Simplest Adequate Design:** We tested 24 alternative designs, documented in the experiments-not-adopted list (C_experiments_not_adopted_26Nov.md) in our hand-in files, including fine-tuning SyncNet, adding a second expert (Wav2Lip), attention heads, and ensembles. Fine-tuning SyncNet made hard cases worse (forgetting); larger heads did not pass our pre-set keep rules on Validation or on the TikTok A clips. The measured lack of benefit from these alternatives justifies our simplest adequate design: keeping SyncNet frozen as a feature extractor and training only a lightweight 107,553-parameter 1D-CNN head.

## 5. Data and Test Validity

**Tracing Preparation and Splits:** We used four public sources (GRID, AVA, Shofo, CREMA-D). Data was split by the correct unit (speaker, film, or video) so that the same person never appears in two splits.

**Checking Leakage:** We directly checked the main leakage risk by running a same-face embedding check (OpenCV SFace) of every Validation, Calibration and Test video against every training video, and removing any match.

**Evaluation Inputs Match Point-of-Use:** To ensure evaluation inputs match real-world use, we applied synthetic recorders (MUSAN noise, RIR room echo, MP3 compression, face occlusion) to create three damage levels (C0, C1, C2). The locked test sets were opened exactly once, after a freeze record stored the model and calibrator SHA-256 fingerprints. Every keep rule for an experiment was written before its result was known.

**Manual Check on Real Phone Videos:** Besides the locked tests, we tested 27 real TikTok videos by hand, one at a time, in the application running locally, and looked at each result on screen. The application deletes uploaded files after 6 hours, so these videos and their outputs are not kept and we report no numbers for them. The numbered result for real phone video is the Shofo locked test (50 held-out TikTok creators) and the TikTok A check (11 clips, 44 shifted cases), which is described in `results/RESEARCH_LOG.md` in the repository and used in the experiment comparisons of Section 4.

## 6. Measured User Outcome

**Task Outcome vs. Baseline:** On the locked held-out test sets, the mean Acc@2f (within 80 ms) over six damage conditions was: GRID .755, CREMA-D .795, Shofo .795. SyncNet alone scored .729, .779, and .791.

| Locked test set | AutoSync (within 80 ms) | SyncNet alone | Gain on badly damaged camera sound (CAM C2) | Automatic on right-file pairs | Wrong audio accepted by itself |
|---|---|---|---|---|---|
| GRID | .755 | .729 | +14.2 points | 37.7% | 80 of 4,800 (1.7%) |
| CREMA-D | .795 | .779 | +4.2 points | 28.5% | 45 of 4,794 (0.9%) |
| Shofo | .795 | .791 | +3.6 points | 32.2% | 2 of 1,680 (0.12%) |

**Counts and Size of Difference:** The face model adds +2.6, +1.6, and +0.4 points on average. It is clearly better only when the camera sound is badly damaged (CAM C2: +14.2, +4.2, +3.6 points; McNemar p = 5e-26 on GRID). The +0.4 gain on Shofo is within the noise of our measurements (the spread between two seeds of one head is about 0.9 points), so we do not claim a gain there.

**Acceptance Condition and Uncertainty:** The 95% precision target fitted on Calibration gave 85% to 98% precision on unseen sets (honestly reported as a calibration shift on real-life data), so the acceptance condition was not fully met. Wrong audio was accepted by itself in only 1.7%, 0.9%, and 0.12% of wrong-file pairs. We quantified uncertainty using 95% bootstrap confidence intervals (resampling by speaker or video) for every cell.

## 7. Failure Analysis

**Concrete Error and Mitigation:** The model fails on hard silent videos with heavy damage (VID C2 accuracy is .21 to .31). We tested plausible mitigations: a test-time sound cleaner (DeepFilterNet) improved real-life Validation but did worse than the version without it on the TikTok A clips (.500 against .614 within 40 ms); a window-voting mechanism fixed 3 cases and broke none on Validation (138 cases), but on TikTok A it fixed none and broke 1, so we left it off.

**Remaining Failure Rate and Human Action:** The limit is the frozen SyncNet features (a representation bottleneck). We tried fine-tuning SyncNet (Section 12) and it did not help, so we measure the remaining failure rate and route it: when the calibrated confidence is low (for example hard silent video), the tool refuses to auto-sync. It outputs a "review" status, giving the user the best-guess offset and interactive +/- buttons. This ensures that human action is needed, and the wrong auto-sync count was 0 of 12 in our end-to-end demo.

## 8. Approved Constraint

**Relevant Difficult Condition:** The real-world constraint we chose is computational time and concurrent users. Editors use standard laptops, and a web service must handle several users. This constraint was approved by the course professor.

**Measured Effect:** Processing a 20-second video took 35.1 s on a T4 GPU and 120.7 s on CPU only (about 6 times real time, so a 1-minute video takes about 6 minutes on CPU). In the load test on a Colab L4 GPU, 4 users with 3 uploads each finished 12 of 12 jobs in 237 s (median wait 76 s) with no crash. With 8 users and 2 uploads each (rate limit off), 12 jobs finished in 231 s and 4 of 16 uploads were refused.

**Trade-off and Usefulness:** When the queue (limit 5) was full, the system refused 25% of requests with an HTTP 503 "waiting line full" error and a Retry-After header instead of crashing or timing out. This observed trade-off specifies that the system remains useful for asynchronous, non-real-time editing workflows, provided users are politely queued.

## 9. Responsible ML

**System Evidence and Harm:** The tool works on faces and voices. We examined three topics: Fairness, Privacy, and Safe Automation.

**Consequential Risk Audit:** The most consequential risk is a wrong audio file synced by itself. It happened for 0.12% to 1.7% of wrong-file pairs on the locked sets, and for 0 of 12 cases in the demo; the 0.823 confidence line and the review band are the protection. For fairness, we audited five automatic clip factors (brightness, sharpness, loudness, noise floor, padding) on 79 Shofo test tracks. The only significant gap was noise floor, which went the opposite way from the feared one (+0.13 gap: clips with a louder noise floor were more accurate). These are clip factors, not demographic groups: we did not measure demographic groups, and hand-labelled audits by perceived gender, skin tone or language were not run for lack of labels. We state this as a limitation.

**Who Is Harmed, Protection, and Remaining Risk:**

| Risk | Who could be harmed | Protection and how much it lowers the risk | Risk that remains |
|---|---|---|---|
| A wrong audio file is synced by itself | The editor or creator who publishes the video without checking, and the viewers who then see lips and voice out of step | The 0.823 confidence line and the review band. On the locked sets, a wrong audio file was accepted by itself in only 1.7% (GRID), 0.9% (CREMA-D) and 0.12% (Shofo) of wrong-file pairs, and 0 of 12 in the demo. The 0.75 line was measured and would have raised wrong audio accepted by itself on the lab tests from 33 to 96, so we did not adopt it | A few wrong files can still pass (up to 1.7% of wrong-file pairs), and on unseen sets the automatic answers were 85% to 98% right, not 95% |
| Faces and voices of other people in uploaded videos | The people filmed, who may not know their footage is uploaded | Uploads are deleted after 6 hours (or on "Delete my files now"), the feedback log stores no file names, IP addresses or media, and the repository holds no faces, audio or data | The file sits on the server while it is processed, and a user could upload footage of someone without their consent |
| Worse results for some kinds of speakers or recordings | People whose voices or faces are under-represented in our data, such as other languages, fast speech or darker video, who would get more "review" answers or more mistakes | We audited five clip factors (brightness, sharpness, loudness, noise floor, padding) on 79 Shofo test tracks: the one significant gap, noise floor, went the opposite way from the feared one. The tool sends uncertain cases to review instead of guessing | We did not measure demographic groups (gender, skin tone, language) because we had no labels, and our real-life data is English TikTok. We state this as a limitation |
| Use of the tool to make a fake look real | Anyone shown in a video with a different voice put on it | The tool answers match yes or no and shows a confidence, but it is not a deepfake detector, and this report says it must not be used as one | A person could still use a good sync to line up a fake voice with a face |

**Protection and Residual Risk:** Privacy is protected by deleting uploads after 6 hours and storing no faces in the repository. Safe automation is protected by the 0.823 confidence threshold (selective prediction). The residual risk is that our real-life data is English TikTok; other languages and fast speech were not tested, which we state in the model card.

## 10. Working Application

**Fresh Representative Task:** The reviewer can complete a fresh task through the interface. By running `python scripts/run_gui.py` or using the Docker container, the reviewer opens a local web page. The application is run locally from the GitHub repository; there is no hosted website, which the course professor agreed to when we asked.

**Verification:** The reviewer uploads a video and an audio file. The page displays the decision (Auto/Review/No Match), the exact offset, the confidence, and the specific threshold rule that fired. It plays the BEFORE and AFTER videos side-by-side. The reviewer can then use the +/- final touch buttons to nudge the audio by 10 ms or 1 frame, hear the change live, and render the final version, verifying the output against the expected result.

## 11. End-to-End Reliability

**Demo run (12 cases):** 6 clips with camera sound: 5 answered automatically and correctly, 1 sent to review and correct. 6 silent clips: 0 automatic, 4 sent to review with the right offset, 2 sent to review with an offset that was off. 0 wrong automatic answers out of 12. Load test: 12 of 12 jobs completed, 0 crashes, and the server answered 503 when its queue was full.

**What was frozen and what was run on it:** The locked results in Section 6 come from the frozen model (frozen on 28 Nov 2026, 15:22 UTC, with SHA-256 checksums in `models/FREEZE.json`), run once on the locked test sets after the freeze. The demo run, the load test and the local application tests below show that the service works with that same frozen model; they are demonstrations, not extra tuning data.

**Local application tests:** The application is run locally from the GitHub repository (it is not hosted online). Demo videos of the working application, one per case: case 1, camera sound with clean audio (https://youtu.be/h89LksYtdGc); cases 2, 4 and 5 in one video (https://youtu.be/vZzIrA5qoOM); case 3, the wrong audio, which is a mismatch (https://youtu.be/Vo8pt7XQDEE); case 6, no face and no sound (https://youtu.be/PdIFMcz54lE); and several people plus noise (https://youtu.be/9PHByRNS_iI). They show videos tested locally in the application, from upload to the synced video. Uploaded files are deleted after 6 hours. The cases are the six defined in `docs/SIX_CASES.md`.

**Repeated Use and Operational Failure:** We checked repeated use via the load test (231 seconds for 12 jobs) and automated API robustness tests (`test_api_robust.py`).

**Recovery and Refusal:** We tested credible operational failures: corrupt uploads, files too short (<2 s), and files too large. The API catches these with ffprobe before queueing, returning plain-text 400/413 errors. If the tool crashes internally, the API catches the exit code and returns a plain-text error of at most 300 characters (no stack traces). The system recovers, keeping the server running for the next user.

## 12. Recommendation and Depth

**Recommendation:** Use AutoSync as an assistant for an editor, not an autopilot. With a video that has its own sound, it is dependable. With a silent video, treat its answer as a suggestion and check it using the +/- buttons. Do not use it to detect deepfakes.

**Tracing a Consequential Change:** Our decision to keep SyncNet frozen traces through our experiments. Initial finding: fine-tuning SyncNet on our data made hard cases worse (forgetting) and no epoch beat the original. Follow-up tests: we tried partially fine-tuning the last SyncNet layers (level with the original), and curriculum learning with focal loss on the head (no gain). Effect on recommendation: the limit is the representation of the frozen features, not the head. On our small data, fine-tuning did not help, so future work should look at better video backbones or self-supervised pretraining rather than more fine-tuning of SyncNet on small data.

**Tracing a Second Consequential Change: the automatic-answer line.** First finding: on 28 Nov the professor suggested lowering the automatic-answer confidence line to about 0.75, so that more answers would be automatic. Test: we measured it on the lab data. At 0.75 the share of right answers within 80 ms fell below our 95% rule (.886 on GRID Validation, .927 on Calibration), and wrong audio files accepted by itself rose from 33 to 96 on the lab tests. On real-life videos it would have given somewhat more automatic answers (16.2% to 19.4%). Decision: we kept the line at 0.823, which is the 95% rule for the 80 ms window, and documented 0.75 as a measured experiment that was not adopted. Follow-up: the locked tests were run once at 0.823 and gave 0.12% to 1.7% wrong audio accepted by itself. Effect on the recommendation: automatic answers are reserved for high confidence, everything else goes to a person, so the tool is an assistant to an editor and not an autopilot.

## 13. Independent Reproduction

**What a reviewer can check:** The repository contains the exact frozen model files (`models/best.pt`, `models/confidence.json`) and the freeze record (`models/FREEZE.json`) with SHA-256 checksums. A reviewer can run `sha256sum -c SHA256SUMS` to verify the exact weights, then run `docker build -t autosync .` and `docker run ...` to start the API. The automated checks run the tool on a known test pair (SyncNet's example video with its audio shifted by 0.30 s) and compare the answer with the expected offset. The locked-test tables are in the hand-in files (LOCKED_TEST_RESULTS_28Nov), and the Colab notebook (`autosync_colab.ipynb`) lists every step in order.

**Who did what:** The contribution record is in `CONTRIBUTIONS.md` in the repository. It states each member's role and the role of the AI coding assistant (Claude), which wrote most of the source code and first drafts of the documents, while the team set the goals, ran the experiments, verified the results and chose what to keep. rabab Kanaan containerized the service with Docker (the `Dockerfile` and the container setup used to run the API and web page).

**Rerunning the main comparison from the per-clip files:** The repository holds the per-clip results of the three locked tests (`results/per_clip/T1_grid.csv.gz`, `T_crema.csv.gz`, `T_shofo.csv.gz`: one row per clip and damage cell, with the error of AutoSync and of SyncNet alone). Running `python scripts/rebuild_locked_table.py` recomputes the headline comparison from these files: AutoSync .755 against SyncNet alone .729 on GRID, and .795 against .779 on CREMA-D, and .795 against .791 on Shofo (accuracy within 80 ms, mean of six damage cells; the Shofo SyncNet value rebuilds as .7905, within the .001 tolerance). The script prints MATCH when the rebuilt numbers equal the reported ones within .001; on the files in the repository they match.

**What a reviewer cannot rerun:** The model and the per-clip numbers can be checked as above, but producing the per-clip files again from the beginning, and retraining, need the gated Shofo data and the GRID and CREMA-D downloads, which we cannot redistribute.