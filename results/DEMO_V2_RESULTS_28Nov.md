# AutoSync demo v2 (2 clean, 2 medium, 2 hard; video with its own sound and silent video): results of 28 Nov 2026

Source: output pasted by rabab on 28 Nov 2026, 22:44 Beirut (cell `paste_cells/22-demo_2clean_2medium_2hard.py`). Frozen system `m1_mixclean_seed0`, confidence file `confidence_m1_mixclean_seed0_w80.json` (automatic line 0.823, window of error 80 ms). Two TikTok clips of the six-cases test: A (one person, `talk.mp4`) and B (`group.mp4`). Files on Drive: `autosync/tool_out/demo_levels/m1_mixclean_seed0_w80_v2/demo_levels.md` and `.json`.

**Verdicts: PASS 5, SAFE 7, MISSED 0, FAIL 0 (of 12).** FAIL (the tool synced by itself and was wrong) is the only really bad outcome: it did not happen.

## CAM: video with its own sound + separate audio (the sound-to-sound route, GCC-PHAT, is tried first)

| difficulty | clip | audio damage | picture damage | true shift (s) | decided by | answer | offset (s) | error (frames) | confidence | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | A | echo 0.1 s, noise, SNR +27 dB | x1.0, CRF 18 | +0.6 | GCC-PHAT | auto | +0.600 | +0.0 | 1.00 | PASS |
| medium | A | echo 0.3 s, music, SNR +12 dB | x0.5, CRF 28 | -0.8 | GCC-PHAT | auto | -0.800 | +0.0 | 1.00 | PASS |
| hard | A | echo 0.9 s, music, SNR 0 dB, MP3 32 kbps | x0.25, CRF 35 | +1.0 | GCC-PHAT | auto | +1.000 | +0.0 | 1.00 | PASS |
| clean | B | echo 0.3 s, noise, SNR +28 dB | x1.0, CRF 18 | -0.6 | GCC-PHAT | auto | -0.600 | +0.0 | 1.00 | PASS |
| medium | B | echo 0.5 s, music, SNR +15 dB | x0.5, CRF 28 | +0.8 | GCC-PHAT | auto | +0.800 | +0.0 | 1.00 | PASS |
| hard | B | echo 0.7 s, music, SNR -2 dB, MP3 32 kbps | x0.25, CRF 35 | -1.0 | face model (track 0) | review | -1.038 | -1.0 | 0.06 | SAFE (best guess right within 80 ms) |

## VID: silent video + separate audio (only the face model can decide)

| difficulty | clip | true shift (s) | answer | offset (s) | error (frames) | confidence | verdict |
|---|---|---|---|---|---|---|---|
| clean | A | +0.6 | review | +0.583 | -0.4 | 0.74 | SAFE (guess right) |
| medium | A | -0.8 | review | -0.800 | +0.0 | 0.11 | SAFE (guess right) |
| hard | A | +1.0 | review | +18.657 | +441.4 | 0.03 | SAFE (guess off) |
| clean | B | -0.6 | review | -0.619 | -0.5 | 0.21 | SAFE (guess right) |
| medium | B | +0.8 | review | +0.802 | +0.0 | 0.10 | SAFE (guess right) |
| hard | B | -1.0 | review | -3.312 | -57.8 | 0.01 | SAFE (guess off) |

Error basis: "raw" everywhere (the reference run of each clip was only "review", so the clip's own skew was not subtracted; the reference offsets were -0.022 s and -0.027 s, so the skew is small).

## Reading (to use in the report and the talk)

- **The tool never synced by itself with a wrong answer (0 FAIL of 12).** Both silent-video guesses that were off (hard A, hard B) had confidence 0.03 and 0.01, far under the 0.823 line, so a person is asked.
- **Video with its own sound:** 5 of 6 cases were synced by itself, with 0.0 frames of error, by the sound-to-sound route. The one hard case where the camera sound was too damaged (SNR -2 dB plus MP3 at 32 kbps) did not pass the camera-sound line (0.968), was handed to the face model and then correctly asked a person (confidence 0.06); its best guess was 1 frame off (within 80 ms).
- **Silent video:** none of 6 cases was synced by itself (all "review"); the best guess was right within 80 ms in 4 of 6 (all clean and medium cases), and off in both hard cases. The confidence of the correct guesses is low (0.74, 0.11, 0.21, 0.10): the face model is under-confident on real recordings, as the locked tests also said (calibration error .114 on the Shofo test). So in silent mode the tool mostly acts as a "suggest an offset, ask a person" tool at the 0.823 line.
- Consistent with the locked tests: sound-to-sound is the strong route when camera sound exists; the face model is needed (and weaker) for silent video, and its hard-damage cell stays hard.

## Limits (say them)

Two clips are a demonstration, not a measurement. The separate audio comes from the same recording as the clip, which is easier than a real second device. The picture damage is applied to the whole frame (the evaluation damages the 224 x 224 face crop), and the "hidden mouth" damage of the hardest level is not applied. Shifts were known (+0.6, -0.8, +1.0 s; the second clip has the opposite signs).
