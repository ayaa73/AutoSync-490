# GUI reliability retest

**Verdict: RELIABLE AND NOT SLOWER** with FFmpeg 8.0.1.

The port starts at `main` commit `b7ac9f5d`. It retains that commit's templates, mode switch, queue, and persistent job history.

| Change | Regression coverage |
| --- | --- |
| Developer-data gate | The existing mode switch and `/dev` require `AUTOSYNC_DEV=1`. With the flag off, the job details, history and active queue return public fields even with a developer cookie, a forged view, or an omitted view. Raw reports remain private. Display names are reduced to basenames, including data restored from older jobs. |
| Process cleanup | A lifetime pipe supervises the estimator, serving FFmpeg conversions, and exports. The supervisor uses a Windows Job Object or a POSIX process group. The Windows test kills a process with an FFmpeg grandchild and waits for FFmpeg to exit. Existing cancellation and restart tests exercise the job manager. |
| Export ordering | A busy export advertises `Retry-After`, and the GUI retries the requested offset. The ordered 50-request test retries the final +490 ms request and verifies the published media and response fields. |
| Preview | Active jobs are polled sooner. PCM WAV streams directly with byte ranges in the Final touch editor, with AAC available for other formats and browser fallback. The before and after players keep their existing sources. |
| Media compatibility | Silent video with a separate recording remains accepted. Shifts within ±600 seconds preserve the requested value, including shifts longer than the clip. Time beyond the recording exports as silence. Users get specific guidance for an out-of-range shift or missing FFmpeg. |
| Favicon | Both modes use the favicon declared in the shared dashboard template. |

## Test environment

- Windows, Python 3.11.9, FFmpeg and FFprobe 8.0.1, and headless Edge. The test environment installed the project with `.[serve,dev,train]`, Playwright, and psutil.
- `python -m compileall -q src scripts tests` passed. The focused `tests/test_jobs.py`, `tests/test_serving_process.py`, and `tests/test_api.py` run passed all 25 tests, including the Windows kill check, restart persistence, and export burst.
- A separate FFmpeg 9.1 check reproduced the existing `test_h264_is_frame_exact` failure. FFmpeg 9.1 rejects `-vsync passthrough`, which is used by the unchanged augmentation decode command. The full reliability suite used FFmpeg 8.0.1.
- Docker was unavailable. Local web checks used Uvicorn and generated media with a fixed fake estimator.
- The full suite, `python -m pytest -q --tb=short -rs`, finished with **313 passed and 8 skipped**. Six skips require optional analysis packages or Node.js. Two browser tests require Playwright's bundled Chromium, which was unavailable. Separate browser checks used the installed Edge.
- In Edge, the customer played both videos, used the separate preview audio, retried a deliberate busy response, exported and downloaded the new offset, and reopened it from persisted history. A fresh Uvicorn process restored the completed job, its +290 ms adjustment, and a playable ranged export. The developer view opened through `/dev` with the flag enabled and no password.

## Paired preview timings

Five trials per duration on `b7ac9f5d` and on the port used the same H.264 clips, 48 kHz PCM recordings, fixed estimator, and browser. Timing started at HTTP 202 and stopped when After began playing. Before also played in every trial. The browser runs covered 360 px and 1280 px in light and dark and checked for horizontal overflow. The port returned no HTTP errors in these trials.

| Clip | Main median (min–max) | Port median (min–max) |
| --- | --- | --- |
| 10 s | 2.097 s (2.078–2.137) | 1.003 s (0.996–1.049) |
| 60 s | 2.089 s (2.073–2.102) | 1.014 s (1.000–1.030) |
| 300 s | 2.082 s (2.075–2.091) | 0.999 s (0.988–1.041) |

Both long-clip previews beat the paired baseline. These measurements cover serving and browser playback with a fixed estimator.
