# SPDX-License-Identifier: GPL-3.0-only
"""run.py, evaluate.py and summarize.py in a row, on answers whose verdict is known.

In place of rugnux there is a script that takes its "image" for the answer: it copies a merged
MTZ to p.mtz. It fails on an empty file, and, after writing p.mtz, when it is given two inputs.
rugnux itself, the GPU and the data are not needed.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

from synthetic import write_mtz

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUGNUX = '#!/bin/sh\ntest -s "$4" && cp "$4" p.mtz && touch scratch && test $# = 4\n'      # $4: the first input
CELL = [79.0, 79.0, 38.0, 90, 90, 90]
REFERENCE = {"sg": "P 43 21 2", "cell": CELL, "dmin": 2.0}
# id: (the row of the set list, the answer (None: rugnux fails), lattice, point group, space group, as deposited)
CASES = {
    "other_hand":      (REFERENCE, ("P 41 21 2", CELL), "right", "right", "right", "right"),
    "doubled_cell":    (REFERENCE, ("P 43 21 2", [79.0, 79.0, 76.0, 90, 90, 90]), "wrong", "wrong", "wrong", "wrong"),
    "lower_symmetry":  (REFERENCE, ("P 43", CELL), "right", "wrong", "wrong", "wrong"),
    "missed_screw":    (REFERENCE, ("P 4 21 2", CELL), "right", "right", "wrong", "wrong"),
    "offered":         (REFERENCE, ("P 4 21 2", CELL), "right", "right", "undetermined", "wrong"),    # with a report, below
    "also":            (dict(REFERENCE, also=[{"sg": "P 4 21 2"}]), ("P 4 21 2", CELL), "right", "right", "right", "wrong"),
    "point_group":     (dict(REFERENCE, sg="P 4 2 2", point_group_only=True), ("P 41 21 2", CELL), "right", "right", "", "right"),
    "failed":          (REFERENCE, None, "wrong", "wrong", "wrong", "wrong"),
    "failed_late":     (dict(REFERENCE, inputs=["failed_late", "failed_late"]), ("P 43 21 2", CELL), "wrong", "wrong", "wrong", "wrong"),
    "unusable":        (REFERENCE, ("P 43 21 2", CELL), "wrong", "wrong", "wrong", "wrong"),          # its p.mtz is damaged, below
    "point_group_failed": (dict(REFERENCE, sg="P 4 2 2", point_group_only=True), None, "wrong", "wrong", "", "wrong"),
    "control":         ({}, None, "right", "", "", ""),
    "control_merged":  ({}, ("P 1", CELL), "wrong", "", "", ""),
}


class Pipeline(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as wd:
            data, run = os.path.join(wd, "data"), os.path.join(wd, "run")
            os.mkdir(data)
            for name, (_, answer, *_) in CASES.items():
                open(os.path.join(data, name), "w").close()
                if answer:          # three reflections on 00l, at 9.5, 1.9 and 0.95 A; the last has no intensity
                    write_mtz(os.path.join(data, name), *answer, [[0, 0, 4], [0, 0, 20], [0, 0, 40]],
                              {"IMEAN": ("J", [5, 5, float("nan")]), "SIGIMEAN": ("Q", [1, 1, 1])})
            sets = [dict({"id": name, "inputs": [name]}, **row) for name, (row, *_) in CASES.items()]
            sets.append(dict(REFERENCE, id="no_data", inputs=["not_there"]))
            with open(os.path.join(wd, "sets.json"), "w") as f:
                json.dump({"sets": sets}, f)
            with open(os.path.join(wd, "rugnux"), "w") as f:
                f.write(RUGNUX)
            os.chmod(os.path.join(wd, "rugnux"), 0o755)

            def script(name, *arguments):
                return subprocess.run([sys.executable, os.path.join(HERE, name), *arguments],
                                      check=True, capture_output=True, text=True).stdout

            run_py = ("run.py", os.path.join(wd, "sets.json"), "--rugnux", os.path.join(wd, "rugnux"), "--data", data, "--out", run)
            self.assertEqual(script(*run_py).count("\n"), 14)
            self.assertEqual(sorted(os.listdir(os.path.join(run, "other_hand"))), ["done.json", "p.mtz", "run.log"])
            self.assertEqual(sorted(os.listdir(os.path.join(run, "failed"))), ["done.json", "run.log"])
            self.assertFalse(os.path.exists(os.path.join(run, "no_data")))
            self.assertEqual(script(*run_py).count("\n"), 1)         # again: nothing is run twice, no_data is still skipped
            os.remove(os.path.join(run, "failed", "done.json"))      # one set is left to do: not with another binary
            with open(os.path.join(wd, "other"), "w") as f:
                f.write(RUGNUX + "#\n")
            os.chmod(os.path.join(wd, "other"), 0o755)
            with self.assertRaises(subprocess.CalledProcessError):
                script(*run_py[:3], os.path.join(wd, "other"), *run_py[4:])
            self.assertFalse(os.path.exists(os.path.join(run, "failed", "done.json")))
            self.assertEqual(script(*run_py).count("\n"), 2)         # with the binary of the run: that set, and no_data skipped

            with open(os.path.join(run, "offered", "p_report.txt"), "w") as f:      # rugnux's report
                f.write("SPACE_GROUP_ALTERNATIVES=P 43 21 2 | P 41 21 2\n")
            with open(os.path.join(run, "unusable", "p.mtz"), "w") as f:            # exit code 0 and no MTZ in the file
                f.write("damaged")
            with open(os.path.join(run, "other_hand", "anom.json"), "w") as f:      # what anom.py would leave
                json.dump({"anomalous_peak": -9.0, "sites": 4}, f)

            script("evaluate.py", run)
            with open(os.path.join(run, "results.csv")) as f:
                rows = {x["id"]: x for x in csv.DictReader(f)}
            self.assertEqual({name: tuple(x[c] for c in ("lattice", "point_group", "space_group", "as_deposited")) for name, x in rows.items()},
                             {name: tuple(case[2:]) for name, case in CASES.items()})
            self.assertEqual([rows["other_hand"][c] for c in ("d_min", "d_min_ref", "anomalous_peak", "hand")], ["1.9", "2.0", "-9.0", "inverted"])
            self.assertEqual(rows["missed_screw"]["hand"], "")

            # lattice 7 of 13; point group 5 of the 11 with a crystal; space group 2 of the 9 whose reference
            # has one; 1 undetermined; as deposited 2 of 11; 1 with the hand inverted
            self.assertIn(f"| {run} | 13 | 7 / 13 | 5 / 11 | 2 / 9 | 1 | 2 / 11 | 1 |", script("summarize.py", run))


if __name__ == "__main__":
    unittest.main()
