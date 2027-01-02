# SPDX-License-Identifier: Apache-2.0
"""Every row of the set lists is one the scripts can use, and its own reference is judged right."""
import json
import os
import sys
import unittest

from servalcat import gemmi

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from evaluate import hard

KEYS = {"id", "inputs", "sg", "cell", "dmin", "pdb", "cod", "structure", "also", "point_group_only", "note"}
with open(os.path.join(HERE, "README.md")) as f:
    README = f.read()


class Sets(unittest.TestCase):
    def test_lists(self):
        for name in ("open", "inhouse", "heldout"):
            with open(os.path.join(HERE, "sets", name + ".json")) as f:
                sets = json.load(f)["sets"]
            self.assertIn(f"| `sets/{name}.json` | {len(sets)} |", README)
            self.assertEqual(len({e["id"] for e in sets}), len(sets), "an id is there twice")
            for e in sets:
                with self.subTest(list=name, id=e["id"]):
                    self.assertLessEqual(set(e), KEYS)
                    self.assertTrue(e["inputs"] and all(isinstance(p, str) for p in e["inputs"]))
                    if "structure" in e:
                        self.assertTrue(os.path.exists(os.path.join(HERE, e["structure"])))
                    if "sg" not in e:                  # a control with no crystal
                        self.assertLessEqual(set(e), {"id", "inputs", "note"})
                        continue
                    self.assertTrue(e["dmin"] is None or e["dmin"] > 0)
                    for ref in [e] + e.get("also", []):
                        self.assertLessEqual(set(ref) - set(e), {"note"})
                        sg, cell = gemmi.SpaceGroup(ref.get("sg", e["sg"])), ref.get("cell", e["cell"])
                        if "cell" in ref:              # an "also" without a cell borrows the row's
                            self.assertTrue(gemmi.UnitCell(*cell).is_compatible_with_spacegroup(sg))
                        self.assertEqual(hard(sg, cell, sg, cell, []), ("right",) * 3)


if __name__ == "__main__":
    unittest.main()
