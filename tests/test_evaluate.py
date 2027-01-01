# SPDX-License-Identifier: GPL-3.0-only
"""The hard rules of evaluate.py on answers whose verdict is known. python3 -m unittest discover tests"""
import json
import math
import os
import sys
import tempfile
import unittest

import gemmi

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import evaluate, hard

TETRAGONAL = [79.0, 79.0, 38.0, 90, 90, 90]          # lysozyme


def levels(sg, cell, ref_sg, ref_cell, alternatives=()):
    return hard(gemmi.SpaceGroup(sg), cell, gemmi.SpaceGroup(ref_sg), ref_cell, set(alternatives))


class Hard(unittest.TestCase):
    def test_same(self):
        self.assertEqual(levels("P 43 21 2", TETRAGONAL, "P 43 21 2", TETRAGONAL), ("right",) * 3)

    def test_other_hand_is_right(self):
        self.assertEqual(levels("P 41 21 2", TETRAGONAL, "P 43 21 2", TETRAGONAL), ("right",) * 3)

    def test_body_centred_pair_is_right(self):
        cell = [50, 60, 70, 90, 90, 90]
        self.assertEqual(levels("I 2 2 2", cell, "I 21 21 21", cell), ("right",) * 3)

    def test_missing_screw_is_wrong(self):
        self.assertEqual(levels("P 4 21 2", TETRAGONAL, "P 43 21 2", TETRAGONAL), ("right", "right", "wrong"))

    def test_missing_screw_offered_as_alternative_is_undetermined(self):
        self.assertEqual(levels("P 4 21 2", TETRAGONAL, "P 43 21 2", TETRAGONAL, [96]), ("right", "right", "undetermined"))

    def test_lower_point_group_is_wrong(self):
        self.assertEqual(levels("P 43", TETRAGONAL, "P 43 21 2", TETRAGONAL), ("right", "wrong", "wrong"))

    def test_doubled_cell_is_wrong(self):
        self.assertEqual(levels("P 43 21 2", [79.0, 79.0, 76.0, 90, 90, 90], "P 43 21 2", TETRAGONAL), ("wrong",) * 3)

    def test_edges_three_percent_off_is_wrong(self):
        self.assertEqual(levels("P 43 21 2", [81.4, 81.4, 38.0, 90, 90, 90], "P 43 21 2", TETRAGONAL), ("wrong",) * 3)

    def test_other_setting_of_the_lattice_is_right(self):      # C 2 and I 2 of one monoclinic lattice
        c2 = gemmi.UnitCell(100, 40, 60, 90, 120, 90)
        i2 = gemmi.SpaceGroup("I 1 2 1")
        op = gemmi.SpaceGroup("C 1 2 1").basisop.inverse().combine(i2.basisop)
        self.assertEqual(levels("I 1 2 1", c2.changed_basis_backward(op, True).parameters, "C 1 2 1", c2.parameters),
                         ("right",) * 3)


    ORTHORHOMBIC = [50.0, 60.0, 70.0, 90, 90, 90]
    TRIGONAL = [50.0, 50.0, 70.0, 90, 90, 120]
    MONOCLINIC = [11.4, 6.6, 11.5, 90, 96, 90]
    RHOMBOHEDRAL = [104.0, 104.0, 105.5, 90, 90, 120]

    def test_rhombohedral_axes_are_the_hexagonal_setting(self):
        a, c = 104.0, 105.5
        r = math.sqrt(a * a / 3 + c * c / 9)
        angle = math.degrees(math.acos((c * c / 9 - a * a / 6) / (r * r)))
        self.assertEqual(levels("R 3:R", [r, r, r, angle, angle, angle], "H 3", self.RHOMBOHEDRAL), ("right",) * 3)

    def test_primitive_cell_of_a_rhombohedral_lattice_is_wrong(self):
        self.assertEqual(levels("P 3", self.RHOMBOHEDRAL, "H 3", self.RHOMBOHEDRAL), ("wrong",) * 3)

    def test_higher_point_group_is_wrong(self):
        self.assertEqual(levels("R 3 2:H", self.RHOMBOHEDRAL, "H 3", self.RHOMBOHEDRAL), ("right", "wrong", "wrong"))

    def test_monoclinic_unique_axis_c_is_right(self):
        self.assertEqual(levels("P 1 1 21", [11.4, 11.5, 6.6, 90, 90, 96], "P 1 21 1", self.MONOCLINIC), ("right",) * 3)

    def test_other_glide_setting_is_right(self):
        self.assertEqual(levels("P 1 21/n 1", self.MONOCLINIC, "P 1 21/c 1", self.MONOCLINIC), ("right",) * 3)

    def test_centre_of_symmetry_alone_is_not_judged(self):      # P c and P 2/c: the same Laue group and absences
        self.assertEqual(levels("P 1 c 1", self.MONOCLINIC, "P 1 2/c 1", self.MONOCLINIC), ("right",) * 3)

    def test_same_axes_in_another_order_is_right(self):
        self.assertEqual(levels("P 21 2 21", [50.0, 70.0, 60.0, 90, 90, 90], "P 21 21 2", self.ORTHORHOMBIC), ("right",) * 3)
        self.assertEqual(levels("P m n b", [60.0, 50.0, 70.0, 90, 90, 90], "P n m a", self.ORTHORHOMBIC), ("right",) * 3)
        self.assertEqual(levels("A 21 2 2", [70.0, 50.0, 60.0, 90, 90, 90], "C 2 2 21", self.ORTHORHOMBIC), ("right",) * 3)

    def test_monoclinic_for_orthorhombic_is_a_wrong_point_group(self):
        self.assertEqual(levels("P 1 21 1", [50.0, 60.0, 70.0, 90, 90.2, 90], "P 21 21 21", self.ORTHORHOMBIC), ("right", "wrong", "wrong"))

    def test_screw_on_the_wrong_axis_is_wrong(self):      # no screw along 70 A in the reference, along 60 A in the answer
        self.assertEqual(levels("P 21 21 2", [50.0, 70.0, 60.0, 90, 90, 90], "P 21 21 2", self.ORTHORHOMBIC), ("right", "right", "wrong"))
        self.assertEqual(levels("P 2 21 21", self.ORTHORHOMBIC, "P 21 21 2", self.ORTHORHOMBIC), ("right", "right", "wrong"))
        self.assertEqual(levels("P 2 2 21", [70.0, 50.0, 60.0, 90, 90, 90], "P 2 2 21", self.ORTHORHOMBIC, [17]), ("right", "right", "undetermined"))

    def test_two_folds_on_the_other_axes_is_a_wrong_point_group(self):      # 321 and 312 merge different reflections
        self.assertEqual(levels("P 3 2 1", self.TRIGONAL, "P 3 1 2", self.TRIGONAL, [149]), ("right", "wrong", "wrong"))

    def test_missed_glide_is_a_wrong_space_group_only(self):      # P 21 for P 21/c: the Laue group is right
        self.assertEqual(levels("P 1 21 1", self.MONOCLINIC, "P 1 21/c 1", self.MONOCLINIC), ("right", "right", "wrong"))
        self.assertEqual(levels("P 1 21 1", self.MONOCLINIC, "P 1 21/c 1", self.MONOCLINIC, [14]), ("right", "right", "undetermined"))


class Control(unittest.TestCase):      # a row without "sg"
    def lattice(self, exit_code, mtz):
        with tempfile.TemporaryDirectory() as wd:
            with open(os.path.join(wd, "done.json"), "w") as f:
                json.dump({"exit_code": exit_code, "seconds": 1.0}, f)
            if mtz:
                open(os.path.join(wd, "p.mtz"), "w").close()
            return evaluate({"id": "nothing", "inputs": []}, wd)["lattice"]

    def test_control(self):      # ended without a merge: right; merged, timed out or killed: wrong
        self.assertEqual([self.lattice(c, m) for c, m in ((0, False), (1, False), (0, True), (None, False), (-11, False))],
                         ["right", "right", "wrong", "wrong", "wrong"])


if __name__ == "__main__":
    unittest.main()
