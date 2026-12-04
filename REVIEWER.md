# Reviewer guide

One page that points to the evidence for each part of the project.

## Check the model in one command

You need Python 3.11, Git and FFmpeg (see `README.md`, step 1). Run these in a fresh clone, inside a virtual
environment (`README.md`, step 3).

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r docker/requirements-serve.txt pytest httpx matplotlib -e .
python -m pytest -q
python -c "import hashlib; print(hashlib.sha256(open('models/best.pt','rb').read()).hexdigest())"
```

Expected from the tests: no failures. On GitHub (Linux, Python 3.11, commit fc859c4): 324 passed, 7 skipped.

Expected from the last line (equals `models/FREEZE.json`):
`37e786749d5e685a8a0aa5ec5ed151d93e23e2e768805a2ea8340614082f9756`

## Rebuild the main comparison from the per-clip files

```bash
python scripts/rebuild_locked_table.py
```

Expected: `MATCH` for GRID (AutoSync .755, SyncNet alone .729), CREMA-D (.795, .779) and Shofo (.795, .791). The per-clip files are in
`results/per_clip/`.

## What the tool does

Input: one video and one separate audio file. Output: match yes/no, offset, a calibrated confidence, and one of three
answers (automatic, review, no match), plus a synced video for automatic answers. See `README.md` for install, the
web page and the Docker image.

## Where the evidence is

| Rubric item | Evidence |
|---|---|
| User and problem, definition of success | `report/AutoSync_Final_Report_3Dec.pdf`, Sections 1 and 2 |
| Current alternative (baselines) | Report Section 3; `src/autosync/baselines/gcc_phat.py`; `results/LOCKED_TEST_RESULTS_28Nov.md` |
| ML design decision | Report Section 4; `results/C_experiments_not_adopted_26Nov.md`, `results/RESEARCH_LOG.md`; `scripts/match_ablation.py`, `scripts/compare_models.py` |
| Data and test validity | Report Section 5; `src/autosync/data/splits.py`; `scripts/same_face_check.py`; `models/FREEZE.json` |
| Measured user outcome | Report Section 6; `results/LOCKED_TEST_RESULTS_28Nov.md` |
| Failure analysis | Report Section 7; `scripts/why_low_confidence.py`; `results/DEMO_V2_RESULTS_28Nov.md` |
| Approved constraint | Report Section 8; `docs/LOAD_TEST.md`; `results/LOAD_TEST_RESULTS_29Nov.md` |
| Responsible ML | Report Section 9; `docs/MODEL_CARD.md`; `scripts/subgroup_report.py` |
| Working application | `Dockerfile`, `src/autosync/serving/`, `README.md` (Run it); screenshots in `docs/screenshots/` |
| End-to-end reliability | Report Section 11; `tests/test_api_robust.py`; `results/` demo and load test |
| Recommendation | Report Section 12 |
| Independent reproduction | `README.md` (install and run), `notebooks/` (`autosync_colab_submission.ipynb`: experiment steps, plus section 26 to run the final app; saved results are in `results/`), `models/SHA256SUMS`, `CONTRIBUTIONS.md` |
