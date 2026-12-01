"""24 Nov: Responsible ML subgroup report."""
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _wild(path, n=12):
    rows = []
    for i in range(n):
        good = i % 2 == 0                                   # even clips (light 'good') are right more often
        for s in (-1.0, 0.0, 0.6, 1.8):
            err = 0.2 if good or s == 0.0 else 3.0
            rows.append({"video": f"v{i}", "case": f"shift{s:+.1f}", "expected_tau": s, "found_tau": s, "err": err,
                         "err_rel": err, "match": "True", "status": "auto" if good else "review", "confidence": 0.9,
                         "method": "m1", "partner": ""})
        rows.append({"video": f"v{i}", "case": "mismatch", "expected_tau": "", "found_tau": "", "err": "", "err_rel": "",
                     "match": "False", "status": "no_match", "confidence": 0.1, "method": "m1", "partner": "x"})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_template_then_report(tmp_path):
    _wild(tmp_path / "wild_results.csv")
    py, sc = sys.executable, str(ROOT / "scripts/subgroup_report.py")
    subprocess.run([py, sc, "--template", str(tmp_path / "wild_results.csv"), "--labels", str(tmp_path / "lab.csv")],
                   check=True, capture_output=True)
    rows = list(csv.DictReader(open(tmp_path / "lab.csv")))
    assert rows[0]["video"].startswith("#") and len(rows) == 13
    for r in rows[1:]:
        i = int(r["video"][1:])
        r["light"] = "good" if i % 2 == 0 else "dim"
        r["people_on_screen"] = "1" if i < 10 else "2+"          # only 2 clips with 2+: too few
    with open(tmp_path / "lab.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    subprocess.run([py, sc, "--results", str(tmp_path / "wild_results.csv"), "--labels", str(tmp_path / "lab.csv"),
                    "--out", str(tmp_path / "sg")], check=True, capture_output=True)
    res = json.loads((tmp_path / "sg/subgroups.json").read_text())
    g = res["light"]["within_1f"]
    assert g["groups"]["good"]["value"] == 1.0 and g["groups"]["dim"]["value"] == 0.25
    assert g["gap"]["best"] == "good" and g["gap"]["significant"]
    assert res["light"]["wrong_sound_safe"]["groups"]["dim"]["value"] == 1.0
    assert res["people_on_screen"]["within_1f"]["groups"]["2+"]["too_few"]
    assert res["people_on_screen"]["within_1f"]["gap"] is None
