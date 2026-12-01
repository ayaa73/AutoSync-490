# AutoSync web service: load test (29 Nov 2026)

The course asks for a "real-world constraint". For a tool that editors use, one of them is: what happens when several people use the web service at the same time? This test answers it for our service.

**Setup.** The real service (`autosync.serving.app`, the same program as in the Docker image) was started on a Google Colab **NVIDIA L4** GPU with the final model (`m1_mixclean_seed0`, line 0.823, window 80 ms). The test video was the first 10 seconds of a TikTok talking-head clip; its audio file was the clip's own sound moved by 0.5 s. `scripts/load_test.py` simulated several users at once. **Each simulated user waits for its answer before it uploads again.** The cell was run by Aya Halawi on 29 Nov 2026 (the output was pasted by rabab Kanaan). Raw files on Drive: `autosync/eval/load_test_default_settings.json` and `load_test_speed_limit_off.json`.

**Service settings (defaults).** One job at a time, a waiting line of 5 jobs (`AUTOSYNC_MAX_QUEUE`), at most 6 uploads per minute per client address (`AUTOSYNC_RATE_PER_MIN`), upload checks before anything is queued (400 / 413), plain error codes: 429 = too many requests, 503 = waiting line full.

| | Run 1: default settings, 4 users x 3 uploads | Run 2: rate limit off, 8 users x 2 uploads |
|---|---|---|
| Uploads accepted (HTTP 202) | 12 of 12 | 12 of 16 |
| Uploads refused | 0 | 4 (HTTP 503, waiting line full) |
| Jobs finished / failed / timed out | 12 / 0 / 0 | 12 / 0 / 0 |
| Time to accept an upload (median / worst) | 0.23 s / 0.24 s | 0.26 s / 0.32 s |
| Health check answer (median / worst) | 3 ms / 0.10 s | 11 ms / 0.22 s |
| Time until the answer is ready (median / 95th percentile) | 76 s / 84 s | 114 s / 116 s |
| Whole test | 237 s | 231 s |

**Reading.**
- No crash, no failed job, no timeout in either run.
- Even while a job was running, the service accepted uploads and answered health checks in well under a second.
- Both runs finished 12 jobs in about 4 minutes: about 20 s per 10-second video, one job at a time on one GPU (about 3 jobs per minute).
- With 4 users at once each waited about 76 s. With 8 users at once the median wait was 114 s, and 4 of the 16 uploads (25 %) were refused with "waiting line full" (503) instead of the service failing. The 4 refused uploads were not retried by the test.
- The rate limit (429) did **not** trigger in run 1 (my earlier expectation was wrong): each simulated user waits for its answer before uploading again, so no computer sent more than 6 uploads in a minute. The 429 answer is covered by the automatic tests (`tests/test_api_robust.py`).

**Limits (say them).** One Colab GPU, one 10-second clip, simulated users on the same machine as the service (no real network), no long-run test. We claim only: one job at a time, a bounded waiting line, plain error codes, and no crash in this test. Nothing about real traffic or other hardware. To serve more users the service would need more workers or GPUs; the waiting line and the rate limit are settings (`AUTOSYNC_MAX_QUEUE`, `AUTOSYNC_RATE_PER_MIN`).
