# Reviewer guide

One page that points to the evidence for each part of the project.

## Check the model in one command

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r docker/requirements-serve.txt -e ".[dev]"      # as in README.md, Install
python -m pytest -q      # README states 308 tests (5 skipped where a library is missing), about 2-3 min on a CPU
python - <<'PY'
import hashlib
print(hashlib.sha256(open("models/best.pt","rb").read()).hexdigest())
PY
# expected: 37e786749d5e685a8a0aa5ec5ed151d93e23e2e768805a2ea8340614082f9756   (equals models/FREEZE.json)
```

## What the tool does

Input: one video and one separate audio file. Output: match yes/no, offset, a calibrated confidence, and one of three
answers (automatic, review, no match), plus a synced video for automatic answers. See `README.md` for install, the
Docker image, the web page and the command line.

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
| Working application | `Dockerfile`, `src/autosync/serving/`, `README.md` (Start it); screenshots in `docs/screenshots/` |
| End-to-end reliability | Report Section 11; `tests/test_api_robust.py`; `results/` demo and load test |
| Recommendation | Report Section 12 |
| Independent reproduction | `README.md` (reproduce), `notebooks/` (`autosync_colab_submission.ipynb`: experiment steps, plus section 26 to run the final app; saved results are in `results/`), `models/SHA256SUMS`, `CONTRIBUTIONS.md` |
