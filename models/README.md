# Final model files (frozen on 28 Nov 2026, 15:22 UTC)

These are the files of the system that was tested once on the locked test sets (GRID test, CREMA-D, Shofo test).
One thing was changed after the freeze: on 3 Dec the no-match line was raised by hand from 0.184 to 0.40, to reject
more wrong audio. The locked test results used 0.184. The weights are unchanged; `FREEZE.json` records the change.

| File | What it is | SHA-256 |
|---|---|---|
| `best.pt` | the trained head `m1_mixclean_seed0` (1D CNN on frozen SyncNet features, 107,553 parameters) | `37e786749d5e685a8a0aa5ec5ed151d93e23e2e768805a2ea8340614082f9756` |
| `confidence_m1_mixclean_seed0_w80.json` | the calibrator and the lines: automatic >= 0.823 (with match >= 0.616), no match < 0.40, camera-sound line 0.968, timing fix +16.7 ms, window of error 80 ms (2 frames) | `75e31f38b10c363518ba36e8d3a1390579a86450736475a9f2af46ea4a867f53` |
| `confidence.json` | an identical copy of the file above; the Docker image reads this name | same as above |
| `FREEZE.json` | the freeze record (model, calibrator, time, code zip, checksums) | |
| `SHA256SUMS` | checksums of the three files above, for `sha256sum -c` | |

Check the files: `cd models && sha256sum -c SHA256SUMS` (three lines ending in `OK`).

Use them:

```bash
docker build -t autosync .
docker run -p 8000:8000 -v "$PWD/models:/models:ro" autosync     # then open http://localhost:8000
```

or without Docker: `python scripts/run_gui.py` (it finds `models/best.pt` and `models/confidence_*.json`).

The pretrained SyncNet and its face detector (joonson/syncnet_python, MIT licence) are downloaded by the Dockerfile / the
setup steps in the main README; they are not ours and are not stored here.
