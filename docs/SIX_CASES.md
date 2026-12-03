# The 6 cases AutoSync handles, and how to show them

| # | Case | What the tool gets | What it should answer | Why (which part decides) |
|---|---|---|---|---|
| 1 | Video with its own sound + audio file | phone video WITH its sound, laptop recording | **auto**, synced video | sound-to-sound comparison (**GCC-PHAT**), its calibrated confidence passes its threshold |
| 2 | Silent video + audio file | the same video with its sound removed, laptop recording | the same offset as case 1 (auto or review) | the lips: **face model M1** (frozen SyncNet + our head) |
| 3 | Wrong audio | the talk video, the recording of a DIFFERENT talk | **no match** (review is safe, auto would be wrong) | every face's match probability below the no-match threshold (0.184) |
| 4 | Several people | a video with 2+ faces, one talking, sound removed | the talking face is chosen, offset = the group's own sound | every face is **tracked and scored separately**; non-speakers drop out; two confident faces that disagree go to review |
| 5 | Audio earlier or later | the silent video + the laptop recording moved 1.0 s later / 0.6 s earlier | offset = case 1 + 1.0 s / − 0.6 s | the full-file **coarse search** finds the shift in both directions |
| 6 | No face and no sound | a video with no face and no sound | **review**: "cannot judge" | no route has evidence, so the tool abstains (**reject option**) |

The thresholds are explained in the README ("How it decides").

## The two videos (TikTok mode, the team's choice on 21 Nov)

We use two TikTok videos instead of own recordings:

* `talk.mp4`: ONE person talking to the camera, face clearly visible, their own real voice.
* `group.mp4`: TWO OR MORE people in the picture (a podcast or an interview), taking turns.

Both: 20 s to 3 min, no background music, no dubbing, no lip-sync trends, no fast cuts. Use TikTok group A (the
development clips); never group B (kept closed for the final test) and never a Shofo video (already used elsewhere in the project).

A TikTok has only one recording: the phone's own sound. So the "separately recorded audio file" is made from it:
the script moves it by a known amount (talk +0.8 s, group +0.5 s, as if a second recorder had started earlier) and
changes it to sound like a different microphone (band limits, a little room echo, a quiet background hiss). Because we
made every shift, every right answer is known exactly (**ground truth by construction**).

Limitation (for the report): the made audio file is the same recording as the camera sound, so case 1
(sound-to-sound) is easier than with a real second device, whose microphone, position and noise all differ. Cases
2-6 do not use the camera sound, so for them it makes no difference.

Faces: these are other people's videos. They may be used for testing; they stay out of the report and the slides
(blur the faces in any screenshot), as for all third-party clips.

Own recordings still work: put `talk_laptop.*` and `group_laptop.*` (a second device's recording) next to the videos
and the script uses them, with the truth taken from sound-to-sound alignment of the two real recordings.

## How to run

* Colab: put `talk.mp4` and `group.mp4` in `MyDrive/autosync/six_in`, run **START HERE**, then step **18h**. The
  table and every case's videos are then on the web page (step 25, tab **Saved results**).
* Your computer or Docker:

```bash
python scripts/demo_six_cases.py --talk talk.mp4 --group group.mp4 \
    --syncnet third_party/syncnet_python --ckpt models/best.pt --conf models/confidence.json --out six_cases_out
```

Output: `six_cases_out/six_cases.md` (the table with PASS / FAIL) and one folder per case with its BEFORE / AFTER
videos for the demo. In TikTok mode every true offset is made by the script, so it is exact. A case passes when the answer is the expected one and the offset is within 2 frames (80 ms).
