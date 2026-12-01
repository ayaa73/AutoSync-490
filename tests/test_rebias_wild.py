"""24 Nov: one offset-bias correction for every row of a finished TikTok test."""
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(folder, applied):
    folder.mkdir()
    rows = []
    for v, ap in (("a", 0.0), ("b", applied)):                # clip a ran without the bias, b with it
        for s in (0.0, 1.0):
            found = s - 0.02 + ap                                  # the tool's raw answer is 0.5 frame early
            rows.append({"video": v, "case": f"shift{s:+.1f}", "expected_tau": s, "found_tau": round(found, 4), "err": "",
                         "err_rel": "", "match": "True", "status": "auto", "confidence": .9, "method": "m1", "partner": ""})
            d = folder / v / f"shift{s:+.1f}"
            d.mkdir(parents=True)
            (d / "report.json").write_text(json.dumps({"offset_bias_s": ap}))
    with open(folder / "wild_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_rebias_puts_every_row_on_the_same_bias(tmp_path):
    _run(tmp_path / "w", 0.02)
    (tmp_path / "c.json").write_text(json.dumps({"offset_bias_s": 0.02}))
    from importlib import util
    spec = util.spec_from_file_location("rb", ROOT / "scripts/rebias_wild.py")
    rb = util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    rows, n = rb.rebias(tmp_path / "w", 0.02)
    assert n == 2                                                  # only clip a's two rows were corrected
    assert all(abs(float(r["err"])) < 1e-6 for r in rows)
    out = subprocess.run([sys.executable, str(ROOT / "scripts/rebias_wild.py"), "--run",
                          f"x={tmp_path / 'w'}={tmp_path / 'c.json'}"], check=True, capture_output=True, text=True).stdout
    assert "clips in every run: 2" in out
