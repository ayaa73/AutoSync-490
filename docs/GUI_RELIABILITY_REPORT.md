# GUI reliability review

## Fixes and retest

**Verdict: RELIABLE AND NOT SLOWER** with FFmpeg 8.0.1 and the generated browser timing fixtures.

The fixes branch starts at review commit `5225f56`. The paired baseline is `main` at `339ff8e`.

| Finding | Change and regression coverage |
| --- | --- |
| Developer diagnostics | Job status returns the customer payload with developer mode off, including omitted and forged views. Raw reports require developer mode. The API test checks these cases and confirms that the developer view and report work with the flag on. |
| Child processes | The server supervises estimator, preview, export, and saved-run FFmpeg processes through a lifetime pipe. A Windows Job Object terminates descendants when the supervisor exits. POSIX uses a process group. A Windows regression test launched an FFmpeg grandchild and confirmed that it stopped when the worker was killed. |
| Concurrent exports | A busy response includes `Retry-After`, and both dashboards retry the requested offset. Busy retries leave the rate-limit budget available for accepted exports. The ordered 50-request burst test retries the latest offset and verifies that the published file and offset are both +490 ms. |
| Preview startup | Customer previews stream PCM WAV directly with byte ranges. Other input formats retain AAC conversion, and the browser starts video playback while audio loads. The API test verifies that a PCM byte-range request bypasses conversion. |
| Compatibility | Silent video with a separate recording is accepted. The API preserves requested shifts within ±600 seconds, including shifts longer than the clip. Customer errors give a specific offset range and identify missing FFmpeg. |
| Customer assets | Both pages declare a favicon. Developer decision selectors live in the developer page and network errors use customer-facing copy. A test checks both page declarations and the shared asset contents. |

### Paired preview readiness

Measured five trials at each duration in headless Edge with real HTTP, generated H.264 and 48 kHz mono PCM WAV, and the same fake estimator on both builds. The measurement starts at HTTP 202 and ends when After plays. On the candidate, the separate audio also had to be playable. This measures serving and browser playback with a fixed estimator. The first timing run was aborted after the harness waited indefinitely for a media event. The completed rerun used a bounded wait and verified that the candidate's audio element was playing.

| Clip | Main median (range) | Fixes median (range) |
| --- | --- | --- |
| 10 s | 2.068 s (2.052–2.072) | 1.104 s (1.095–1.141) |
| 60 s | 2.066 s (2.055–2.071) | 1.114 s (1.101–1.127) |
| 300 s | 2.062 s (2.061–2.075) | 1.168 s (1.163–1.179) |

**Speed gate passed** for the 60 s and 300 s fixtures.

### Functional checks

- `python -m compileall -q src scripts tests` passed on the candidate and baseline. The focused candidate API and process run passed all 22 tests with Python 3.11.9 and FFmpeg 9.1.
- `python -m pytest -q -rs --tb=short` with FFmpeg 8.0.1 finished with **312 passed, 6 skipped** on the candidate. On the baseline, **297 passed, 1 failed, 8 skipped**. The baseline failure was the saved-run test on Windows symlink error 1314. The six common skips require matplotlib, pandas, librosa, or Node.js. The baseline also skipped two browser tests because bundled Chromium was absent. The candidate ran its browser tests in Edge. A follow-up test run after supervising saved-run FFmpeg passed all 24 selected API, process, and tool tests.
- Real Uvicorn with `AUTOSYNC_DEV=1` served `/` and `/dev` without a password. Four Edge runs covered 360 px and 1280 px in light and dark. Each showed all five active steps, played both videos, applied 20 ms and 100 ms nudges, reset, and downloaded the MP4 and HTML report. There were zero console errors, external requests, or horizontal overflows in these four runs.
- Ten parallel uploads completed in 3.11 s. All 100 preview range, export, and download cycles completed in 26.38 s. The Uvicorn worker's sampled RSS went from 51.46 to 51.44 MiB, Windows handles from 268 to 216, and open files remained at three. These measurements cover one bounded run.
- Silent, rotated, variable-frame-rate, and 300 s clips produced readable H.264/AAC exports with matching stream durations. Rotation remained 90°. Offset measurements for the 10 s cases were within 2 ms of ±370 ms. The API preserved +11 s on a 10 s clip and produced silence beyond the recording. A 0.5 s upload still returned 400 under the existing minimum duration.
- Docker was unavailable. The checkout had no tracked sample video/audio pair or installed external SyncNet assets. Real-estimator parity and real-estimator timing were not run.

The original ad hoc helpers were absent from the temporary directory. The retest used the committed pytest coverage and replacement local Uvicorn, FFmpeg, and Playwright checks. The first full candidate run on FFmpeg 9.1 finished with 300 passed, 12 failed, and 6 skipped. All 12 failures traced to the existing augmentation decode command in the video, evaluation, and training tests. A standalone FFmpeg 9.1 probe confirmed that it rejects the command's `-vsync` option. FFmpeg 8.0.1 matches the original review toolchain.

## Original review of `gui-reliability`

**Historical verdict: NOT READY.** The customer interface and its normal API responses are simpler, and the branch handles several invalid inputs and expires old job folders more reliably. However, the developer-data restriction can be bypassed by changing the job API query, and the restart and concurrent-export checks do not meet the acceptance criteria. This review does not authorize a merge into `main`.

## Scope and setup

- Baseline `main` at `339ff8e97a436f331f2919361b1726ad4aed5e64` in `./base`. Candidate `gui-reliability` at `4dece51bb1f2bb05add2adc18384472b366d4d37` in `./new`. Both were detached worktrees of the corresponding GitHub heads.
- Windows, Python 3.11.18, FFmpeg and FFprobe 8.0.1, CPU PyTorch, FastAPI 0.165.0, Starlette 1.10.0, pytest 9.2.0, and headless Edge. Each checkout had its own editable `.[serve,dev]` install with CPU Torch, `webrtcvad-wheels`, `scenedetect==0.6.7.1`, `tqdm`, Playwright, and psutil. The pre-existing local SyncNet code and weights were used for the short real-model tests.
- The synthetic fixture invoked a fake estimator through the actual Uvicorn service. Uploads, FFprobe validation, HTTP Range, preview preparation, FFmpeg export, browser playback, and downloading exercised the actual app. Both builds used the same H.264 camera fixtures, separate 48 kHz mono WAVs, environment limits, and machine. Queue and rate limits were raised for the load tests so the application processed the specified volume.

### Commands

```powershell
git ls-remote --heads origin main gui-reliability
git diff main...gui-reliability -- src/autosync/serving tests
git worktree add --detach ./base 339ff8e
git worktree add --detach ./new 4dece51
git switch -c review/gui-reliability 4dece51

# In each checkout with its own Python 3.11 environment and FFmpeg 8.0.1 on PATH
python -m compileall -q src scripts tests
python -m pytest -q

# Local audit helpers in $env:TEMP/autosync-branch-review, with base or new as MODE
python audit.py base generate
python audit.py MODE api
python audit.py MODE formats
python audit.py MODE stress
python audit.py MODE real
python browser-audit.py MODE front
python browser-audit.py MODE progress_steps
python browser-audit.py MODE readings
python baseline-metrics.py
python burst.py
python loop-probe.py
```

The helpers were run from the parent of `base` and `new` using absolute paths to the temporary scripts. They launched `python -m uvicorn autosync.serving.app:app --port <free-port>` with each checkout’s `src` on `PYTHONPATH`. The fixture generators used FFmpeg to create 0.5 s, 3 s, 10 s, 60 s and 300 s inputs, add rotation metadata, and produce a variable-frame-rate clip. Export validation used `ffprobe -v error -show_streams -of json <export>` and cross-correlation of the original and decoded audio at 16 kHz.

## A. Correctness and API compatibility

| Check | `main` | `gui-reliability` |
| --- | --- | --- |
| Full test suite | FAIL. 297 passed, 2 failed, 7 skipped in 535.92 s. | PASS. 307 passed, 0 failed, 5 skipped in 568.01 s. No branch-only test failures. |
| `compileall` on `src`, `scripts`, and `tests` | PASS | PASS |
| Docker build | NOT RUN. Docker CLI unavailable. | NOT RUN. Docker CLI unavailable. |
| Existing `/api/sync` and `/api/jobs/{id}` | PASS. 202 with 3 fields and 200 with 11 fields. | PASS. Same statuses and fields for the legacy view. |
| Existing `/health`, `/api/info`, `/feedback` | PASS. 200 with 2, 15 and 1 fields, respectively. | PASS. Same statuses and fields with feedback enabled. |
| Existing `/adjust` contract | PASS as baseline. 200 with `offset_s`, `tool_offset_s`, `change_s`, and `file`. Requested +11 s was returned as +11 s on the 10 s clip. | FAIL compatibility. Same four fields on 200, but the same request becomes +10 s, filenames gain a render ID, and concurrent requests can return 409. |
| Real estimator on the same bundled sample and delayed recording | PASS. +250 ms, `review`, 87.1 s in a single run under concurrent review load. | PASS. +250 ms, `review`, 86.9 s in one run under concurrent review load. These are parity checks rather than speed benchmarks. |

The baseline failures were `test_saved_results_listed_and_opened`, which hit Windows symlink error 1314, and `test_run_gui_really_starts_and_answers`, which timed out making its cold `/api/info` request. The baseline browser tests require Playwright’s bundled Chromium. The candidate can fall back to Edge. Section E uses Edge explicitly on both.

## B. Customer privacy and error handling

| Check | `main` | `gui-reliability` |
| --- | --- | --- |
| `/` HTML and customer assets | FAIL. Unified page serves diagnostic labels and inline logic. Split assets absent (404). | FAIL under the strict source requirement. `/` had no scanner hits, but `customer.js` contains `TimeoutError` and `TypeError`, and the shared CSS contains `auto`, `review` and `no_match`. These source tokens differ from the API disclosure below. |
| Normal customer job poll | FAIL. `view=customer` still returned `report`, `log`, confidence and thresholds. | PASS. 200 with `{status, step, shift_ms, max_shift_ms, names}` on success and a friendly `code` and `message` on failure. |
| `/dev` gate | NOT RUN as a capability. 404 with the flag both off and on. | PASS. 404 with the flag unset, 200 with `AUTOSYNC_DEV=1`, and 404 for `/static/dev.html`. |
| Developer data with the flag unset | FAIL. 200 for `?view=developer` and the raw `report.json` route. | FAIL. Both requests still returned 200 without the flag. The job payload exposes diagnostics and the raw report exposes absolute input paths. The customer render alias itself returned 206, switching it to `view=developer` returned 404, and the underlying adjusted filename disclosed by the job payload was reachable with a 206. |
| Empty upload and text renamed `.mp4` | PASS. 400 in both cases. | PASS. Friendly 400 `file_type` in both cases. |
| Oversized file and WAV with a header and zero samples | FAIL on zero-duration validation. 413 for the configured size cap, 202 for the zero-sample WAV. | PASS. 413 `too_big` and 400 `file_type`. The size check used a deliberately low upload cap. |
| No face and missing FFmpeg | FAIL privacy. Both reached terminal job failure and the legacy 200 response exposed raw diagnostics in the fixture, including an exception name and path in the missing-FFmpeg case. | PASS for sanitization. Both reached terminal `failed` at poll HTTP 200. The no-face fixture showed a helpful message. Missing FFmpeg showed the generic failure message. Real no-face outcome recorded separately below. |
| Real no-face clip, 3 s | FAIL. Job failed and returned a PyTorch `RuntimeError` about output size in the poll response. | PASS for sanitization. Same underlying failure, but the customer poll returned 200 with `failed` and a generic message. The more specific no-face message was exercised with the fake estimator. |
| Audio much longer than video | FAIL. A 60 s audio file with a 3 s video was accepted with 202. | FAIL. Same 20:1 upload accepted with 202. |
| Offset beyond limit | PASS. +601 s returned 400 with a range explanation. | PASS rejection. +601 s returned friendly 400, but the customer message did not explain the range. |
| Unknown or deleted job | PASS. 404 for both. | PASS. 404 `expired` for both with a re-upload prompt. |
| Internal detail retention | FAIL for the full-detail requirement. Job logs kept the injected FFmpeg detail and the outer Uvicorn access log did not include it. | FAIL for the full-detail requirement. The same detail was available through the job log, with a 200-line limit and a 300-character per-line cap. It was not retained in the outer Uvicorn log. |
| Windows event-loop filtering | NOT RUN. No branch handler exists in `main`. | PASS for the simulated cases. The targeted Windows reset was suppressed, the unrelated error was forwarded, and the original handler was restored on exit. |

## C. Stress, lifecycle, and media formats

| Check | `main` | `gui-reliability` |
| --- | --- | --- |
| Ten parallel uploads | PASS. 10 queued and 10 completed, 5.796 s for submission in the first run. | PASS. 10 queued and 10 completed, 6.187 s for submission. |
| Fifty concurrent `/adjust` requests on one job | Initial run passed. 50 × 200 with readable final +490 ms. A repeat hit a Windows connection reset, so stability across both attempts failed. | FAIL last-wins requirement. 1 × 200, 49 × 409 and 0 × 500. The accepted file was readable. The server published +10 ms for an ordered input burst ending at +490 ms. |
| Fifty rapid browser nudges on one job | PASS. 50 local controls produced 0 `/adjust` calls, final +200 ms with the fixed 40 ms step. | PASS. 50 local controls produced 0 `/adjust` calls, final +160 ms with a 20 ms step. This is separate from the concurrent HTTP export test. |
| 100 preview, audio, adjust and download cycles | PASS. 100/100 in 46.81 s in the isolated repeat, with both ranges returning 206 and each export 200. One preview audio file and one export remained. No partial export remained. | PASS. 100/100, 59.80 s, HTTP 206 for both range probes and HTTP 200 for each export. The directory retained one preview picture, one preview audio file, and two export versions. No partial export remained. |
| RSS and file handles, before and after cycles | PASS in this bounded run. Uvicorn RSS 53.02 → 52.93 MiB, process handles 192 → 201, open files 3 → 3. | PASS for the sampled open-file count. Uvicorn RSS 52.60 → 53.44 MiB, process handles 192 → 209, open files 3 → 3. Handles peaked at 258 at the sampled checkpoints. A 100-cycle check cannot rule out longer-term growth. Windows handle and open-file counts stand in for Unix FD counts. |
| Kill during a job and restart | FAIL. Returned HTTP 200 on restart, but both the expired directory and FFmpeg child survived. | FAIL overall. Startup responded 200 and deleted the deliberately expired directory. The actual FFmpeg child remained alive after the Uvicorn worker was killed and the harness terminated it after observation. |
| Variable-rate H.264 preview and export | PASS. HTTP 206 for picture and audio. Export retained 167 frames at an average of 16.7 fps. Maximum stream duration delta 26 ms. | PASS. Same frame count, rate and range status, with 0 ms duration delta. |
| Rotated phone-style MP4 | PASS. 90° rotation retained, 16 ms duration delta. | PASS. 90° retained, 0 ms duration delta. |
| Mono 48 kHz audio | PASS. H.264 and 48 kHz AAC, 16 ms duration delta. | PASS. H.264 and 48 kHz AAC, 0 ms duration delta. |
| Missing audio track on video | PASS. The silent video was accepted and exported with the separate audio track. | FAIL playback compatibility. Customer upload returned a friendly 400 `video_audio`, so the same input cannot be previewed or exported. |
| Clip shorter than one second | FAIL playback case. The existing 2 s minimum rejected a 0.5 s clip with 400. | FAIL playback case. The same minimum returned friendly 400 `too_short`. No regression in the admission rule. |
| Five-minute media | PASS in the repeat. Both preview ranges returned 206. All 5 exports passed FFprobe with H.264 300.000 s and AAC 299.989 s (11 ms gap). | PASS in the repeat. Both ranges returned 206. All 5 exports had H.264 and AAC at 300.000 s (0 ms gap). One earlier browser preview exceeded the 12 s deadline. An earlier concurrent-load export probe exceeded 12 s on both builds. |
| Positive offset past audio EOF | PASS. +4 s with 3 s of source audio produced a valid silent AAC stream. Stream duration delta 16 ms. | PASS. Silent AAC, 0 ms duration delta. |
| `/adjust` signs | PASS. Requested ±370 ms measured exactly ±370.000 ms by cross-correlation on VFR, rotated and normal mono cases. | PASS. Same six measurements and sign. |

NOT RUN with the real estimator: ten parallel real-model jobs and a 100-job inference soak. The stress runs above used the fake estimator with real HTTP and FFmpeg. The short real-model checks in A and B are separate.

## D. Speed and resource use

Five successful trials per checkout and duration. Cells show median [min–max] unless all file sizes were identical. The initial baseline timing pass was discarded and repeated after the overlapping handle-count audit. The candidate 300 s pass used up to 60 s to allow for preview readiness after a separate 12 s timeout. The extended wait does not add to the measured time for a successful trial.

The clock started at the browser’s HTTP 202 response, after upload validation, and stopped when After played. Candidate readiness also required its separate audio to be ready. Export includes the completed download and the legacy page’s extra download-link activation. Both pages nudge an already-loaded source, so there is no newly rendered nudge video to time. The nudge row measures the synchronous click handler through its update and should not be read as audio latency.

| Measurement | 10 s main | 10 s branch | 60 s main | 60 s branch | 300 s main | 300 s branch |
| --- | --- | --- | --- | --- | --- | --- |
| Upload accepted → preview playable, seconds | 2.336 [2.287–2.436] | 1.562 [1.530–1.683] | 2.314 [2.302–2.337] | 3.026 [3.014–3.127] | 2.367 [2.339–2.452] | 9.212 [9.128–9.780] |
| One local nudge handler, ms | 1.400 [1.400–2.000] | 0.900 [0.800–1.000] | 1.900 [1.300–2.400] | 1.300 [1.200–2.500] | 2.100 [1.500–3.000] | 0.900 [0.800–1.300] |
| Export click → completed MP4 download, seconds | 1.279 [1.236–1.447] | 0.759 [0.678–0.927] | 2.284 [2.277–2.859] | 2.342 [2.296–2.413] | 14.770 [12.803–14.848] | 9.277 [9.011–9.550] |
| MP4 download, bytes | 588,407 | 588,943 | 3,528,995 | 3,529,394 | 17,655,515 | 17,655,934 |
| Preview assets selected for the two implementations, bytes | 878,176 | 509,011 | 5,227,814 | 3,035,608 | 26,132,834 | 15,174,935 |
| Retained Before/After artifacts plus preview cache, bytes | 1,040,829 | 1,387,187 | 6,201,908 | 8,263,422 | 31,001,502 | 41,307,769 |
| Peak Uvicorn process-tree RSS during job, MiB | 242.894 [241.703–243.238] | 86.805 [79.672–88.981] | 242.996 [242.598–245.512] | 87.668 [81.211–88.594] | 245.746 [243.586–246.906] | 89.359 [88.781–89.723] |
| Sampled process-tree CPU through preview readiness, seconds | 0.703 [0.547–0.828] | 0.906 [0.875–1.062] | 0.719 [0.672–0.734] | 2.469 [2.359–2.688] | 1.656 [1.375–1.859] | 9.719 [9.359–10.156] |
| Sampled process-tree CPU through export, seconds | 0.906 [0.750–1.047] | 0.453 [0.391–0.500] | 3.656 [3.531–3.938] | 2.281 [2.094–2.344] | 27.891 [24.734–28.000] | 9.906 [9.703–10.328] |

The preview-asset row counts the two baked preview MP4s for main and the cached silent MP4 plus AAC for the candidate. The retained row counts both baked MP4s plus generated preview caches for each build, excluding original uploads, the separate legacy synced.mp4, and exports. RSS includes the serving process and active child processes. CPU is sampled at 20 ms and can undercount very short processes. The legacy page requests /api/info, which imports Torch into the service during the browser session, so the memory difference here is a serving/UI result rather than evidence of a smaller real estimator.

| First-load check | main | gui-reliability |
| --- | --- | --- |
| / TTFB, ms | PASS. 3.613 [2.814–5.510] | PASS. 3.261 [2.805–6.728] |
| CSS and JS TTFB, ms | NOT RUN as assets. Both embedded in /. Static URL probes returned 404. | PASS. CSS 4.159 [2.929–82.426], JS 3.291 [2.916–3.733] |
| First navigation response bodies | PASS. 2 requests, 34,373 bytes. | PASS. 3 requests, 29,265 bytes. |
| Offline/CDN check | PASS. 0 external requests. | PASS. 0 external requests. |
| Five runs at each duration with the real estimator | NOT RUN. | NOT RUN. |

TTFB is five same-client probes to response headers on localhost. Navigation bytes are the browser-observed response bodies, excluding headers. The separate favicon probe returned 404 on both builds and was outside those page response counts.

**Speed gate: FAIL.** The branch’s shorter clip reached preview sooner. Readiness was slower for 60 s and 300 s (2.314 → 3.026 s and 2.367 → 9.212 s). The five-minute export median fell from 14.770 s in the baseline rerun to 9.277 s on the branch. The preliminary baseline median was 8.011 s, so the export speedup did not hold across baseline batches. The 5 s real sample checked inference parity. These benchmarks isolate serving, playback and FFmpeg with a fixed fake estimator. Five runs with real inference at the specified durations remain NOT RUN.

## E. Browser workflow

| Check | `main` | `gui-reliability` |
| --- | --- | --- |
| Upload, progress, and both players | PASS. Used keyboard activation for Sync and played both videos in 4/4 configurations. Saw Uploading, Working and Done. | PASS. Same 4/4 configurations. Recorded all five active progress steps, preview preparation and Ready in a separate paced run. |
| Nudge, reset, and download | FAIL exact 20 and 100 ms options. Keyboard nudging and Reset worked with the legacy jumps. Downloaded the video and `report.json` in 4/4. | PASS. 20 ms and 100 ms `+`/`−`, Reset, MP4 download and `sync-report.html` in 4/4. |
| 360 px and 1280 px, light and dark | PASS. 4/4 with no horizontal overflow. | PASS. 4/4 with no horizontal overflow. |
| Control gating during export | PASS. Render button disabled in 4/4. | PASS. Save disabled in 4/4. Local preview controls remain usable. |
| Browser console | FAIL. One first-load `/favicon.ico` 404 in the matrix, zero JavaScript exceptions. | FAIL. Same favicon 404 and zero JavaScript exceptions. |

Chromium file selection and media transport were automated by Playwright. Tab and Enter were used to exercise customer actions. Video playback and duration were observed through the media element.

## Findings and fixes needed

1. **High — Developer diagnostics are exposed with the gate off.** Enforce a server-side authorization check on job diagnostics and raw reports. Decide how legacy clients obtain authorized access and cover both omitted and forged `view` values with tests.
2. **High — Abrupt shutdown leaves FFmpeg running.** Manage the estimator process tree and verify termination and cleanup after a killed worker on Windows. Expiry-based directory cleanup does not terminate orphan processes.
3. **High — Concurrent export rejects later adjustments.** Define whether the API queues the latest request or returns an explicit busy result and make the client retry or coalesce as needed. Add a test that asserts the final requested offset is eventually published.
4. **Medium — Compatibility and input validation gaps.** Respect or version the legacy adjustment contract, resolve the silent-video policy for uploads with separate audio, and define the intended audio/video duration ratio. Provide specific customer messages for an offset beyond the limit and a missing FFmpeg install. Keep operator diagnostics out of public routes.
5. **Medium — Longer previews start later.** Measure and address the one-time AAC preparation and delivery cost for larger clips. Repeat the paired timings with the real estimator before claiming end-to-end gains.
6. **Low — Shared source tokens and missing favicon.** Split developer-only CSS if the strict source requirement stands, keep browser error classifications out of the served customer source if required, and serve or declare a favicon.

No application, model, evaluation, or test code was changed during the review. The report records the tested commits, limitations, and fixes needed. The merge gate remains closed.
