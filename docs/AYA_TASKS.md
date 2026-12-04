# AutoSync: Aya's tasks (from 31 Oct 2026)

Hi Aya! Rabab and you now split the Colab work. You run your part in **your own** Colab and
Google Drive, so the team gets double the free GPU time and double the Drive space (15 GB each).

**How to get help:** open your own Claude, paste the prompt from the box below, then paste this
whole file under it. Send it screenshots whenever you're unsure.

> I'm Aya, working with my teammate Rabab on our EECE 490 course project "AutoSync". AutoSync takes
> a video and a separate audio file and finds whether they match and by how much the audio is shifted
> (a lip-sync model built on the pretrained SyncNet, approved by our professor). The code and a Google
> Colab notebook are already written; Rabab coordinates the work. My part is a data-preparation job in
> my own Colab + Google Drive, described below. I'm new to Colab: please guide me one small step at a
> time in simple English, tell me exactly which cell to run and what I should see, and look at my
> screenshots. Don't change the code or the notebook beyond the two lines the sheet says to change.
> If something fails, help me with Colab basics (reconnect, run START HERE again); for anything else,
> tell me to send a screenshot to Rabab.

## NEW (10 Nov): 5 more speakers

Your 11 calib + test speakers are done, thank you! Next, the same job for 5 of the remaining **train**
speakers (Rabab does the other 5). In cell 14 set exactly:

```python
SPEAKERS = ['s26', 's28', 's29', 's30', 's31']
OUT = 'grid_proc_aya'
```

Then START HERE and cell 14 as before. They are saved next to your other speakers in
`autosync/processed/grid_proc_aya_parts`. Everything else about the project is in PROJECT_STATUS.md.

## Your first job (done 10 Nov): crop the faces of 11 GRID speakers

GRID is a dataset of people reading short sentences to a camera. "Cropping" means a face detector
finds the face in every video and cuts out a small square around the mouth area, which is what the
model looks at. Rabab does the training speakers; you do these:

| Order | Speakers | Split | Why |
|---|---|---|---|
| first | s15, s18, s27 | **Calib** | Used to tune the confidence ("sync automatically" or "check manually"). |
| then | s10, s17, s20, s24, s25, s32, s33, s34 | **Test** | The final exam. Nobody looks at their results until the very end. |

The splits were fixed on day one (seed 0) and never change. Cropping is only preparation and uses no
answers, so it is allowed for test speakers.

**Time:** about 40 minutes per speaker with a GPU, so about 7 hours in total. Spread it over several
sessions; it always continues where it stopped, and it saves to your Drive every 100 clips.

## What you need from Rabab

1. **autosync_code.zip** (the code)
2. **autosync_colab.ipynb** (the notebook)
3. this file

## Steps (one time)

1. Open Google Drive (your account) → **My Drive** → **New → Folder** → name it exactly `autosync`.
2. Drag **autosync_code.zip** into that `autosync` folder. The name must be exactly `autosync_code.zip`
   (if Drive shows `autosync_code (1).zip`, right-click → Rename → remove the " (1)").
3. Open https://colab.research.google.com → **File → Upload notebook** → choose `autosync_colab.ipynb`.
4. Top menu **Runtime → Change runtime type → T4 GPU → Save**.
5. Press ▶ on the first code cell, **START HERE**. Allow Google Drive access in the pop-up
   (choose your account → Allow on every screen). The first time takes about 3–5 minutes because it
   downloads SyncNet. Wait for the `===== STATUS =====` list. It's normal that most lines say "not yet".
6. Check: run step **2 · SyncNet check**. It should print offset 3 and a confidence of about 10.

## Steps (the actual work)

7. Open the table of contents (☰ icon, top of the left bar) → **14 · More GRID speakers**.
   In that cell, change only these two lines:

   ```python
   SPEAKERS = ['s15', 's18', 's27', 's10', 's17', 's20', 's24', 's25', 's32', 's33', 's34']
   OUT = 'grid_proc_aya'
   ```

8. Press ▶. For each speaker you'll see `===== s15`, a download pause of a few minutes, then progress
   lines `0 {'ok': 1}`, `50 {'ok': 51}` …, `s15 saved to Drive: 100 clips ok … checked` … and `s15 done: 300 rows`.
   Each speaker is saved in your Drive as its own file, `autosync/processed/grid_proc_aya_parts/s15.tar`
   (since 5 Nov; the older `grid_proc_aya.tar` holds the speakers done before that: keep it, never delete it).
   If you ever see **SAVE TO DRIVE FAILED**, your Drive is full: empty the Drive **Trash**, then run
   START HERE and cell 14 again.
9. **If Colab disconnects** (it will sometimes): click **Reconnect**, run **START HERE** again, then
   run cell 14 again (check the two lines are still yours). It skips finished work.
   If it says "Cannot connect to GPU backend", the free GPU time is used up for today: choose
   "Connect without GPU" (much slower, about 2–3 hours per speaker) or continue tomorrow.
10. Tips: don't press the stop button on the running cell; keep the tab open and click on the page
    now and then; set your laptop to never sleep while plugged in.

## Share with Rabab (do this after the first speaker is done, then just keep going)

11. In Google Drive, right-click your `autosync` folder → **Share** → enter Rabab's email →
    role **Viewer** → Send.
12. Send Rabab a screenshot of the last lines of cell 14 now and then.

Rabab adds a shortcut to your folder (named `autosync_aya`), and her notebook reads your crops from
there. Please don't delete or rename anything in your `autosync` folder afterwards.

## Rules

- Don't run evaluation (steps 11–13) or training. Your job is only steps START HERE, 2 and 14.
- Don't change any other line of the notebook. If something breaks, send Rabab a screenshot.
