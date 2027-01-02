# SPDX-License-Identifier: Apache-2.0
"""anom.py, r1.py and rfree.py's Servalcat on data calculated from a structure, so that the answer is known."""
import gzip
import os
import sys
import tempfile
import unittest
import unittest.mock

from servalcat import gemmi
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import anom
import r1
import rfree
from synthetic import write_mtz


def model(carbons):
    """Two selenium atoms, and forty carbon atoms if wanted, at made-up places in a made-up cell."""
    st = gemmi.Structure()
    st.cell, st.spacegroup_hm = gemmi.UnitCell(30, 40, 50, 90, 90, 90), "P 21 21 21"
    st.add_model(gemmi.Model(1))
    st[0].add_chain(gemmi.Chain("A"))
    st[0][0].add_residue(gemmi.Residue())
    places = np.random.default_rng(1).uniform(0, 30, (42, 3))
    for n, xyz in enumerate(places if carbons else places[:2]):
        atom = gemmi.Atom()
        atom.name = "SE" if n < 2 else "C"
        atom.element, atom.pos, atom.b_iso = gemmi.Element(atom.name), gemmi.Position(*xyz), 20
        st[0][0][0].add_atom(atom)
    st.setup_cell_images()
    return st


def structure_factors(st, hkl):
    calc = gemmi.StructureFactorCalculatorX(st.cell)
    return np.array([calc.calculate_sf_from_model(st[0], h) for h in hkl.tolist()])


class Anomalous(unittest.TestCase):
    def test_peak_and_hand(self):
        st = model(carbons=True)
        hkl = gemmi.make_miller_array(st.cell, st.find_spacegroup(), 2.5)
        f, selenium = structure_factors(st, hkl), structure_factors(model(carbons=False), hkl)
        plus, minus = abs(f + 0.1j * selenium), abs(f - 0.1j * selenium)      # f" of selenium: a tenth of its f
        one = np.ones(len(hkl))
        peak = []
        with tempfile.TemporaryDirectory() as wd:
            with gzip.open(os.path.join(wd, "synt.cif.gz"), "wt") as gz:      # where anom.py looks for the entry "synt"
                gz.write(st.make_mmcif_document().as_string())
            for a, b in ((plus, minus), (minus, plus)):
                # the data with their axes in another order than the model's (k, l, h)
                write_mtz(os.path.join(wd, "p.mtz"), "P 21 21 21", [40, 50, 30, 90, 90, 90], hkl[:, [1, 2, 0]],
                          {"F": ("F", abs(f)), "SIGF": ("Q", one), "FreeR_flag": ("I", one), "F(+)": ("G", a), "F(-)": ("G", b)})
                result = anom.check(os.path.join(wd, "p.mtz"), "synt", None, wd)
                self.assertEqual(result["sites"], 2)
                peak.append(result["anomalous_peak"])
        self.assertGreater(peak[0], 10)              # the selenium atoms stand far out of the map
        self.assertEqual(peak[1], -peak[0])          # F(+) and F(-) exchanged: the same peak, negative


class RFree(unittest.TestCase):
    def test_amplitudes_of_the_model_itself(self):
        st = model(carbons=True)
        hkl = gemmi.make_miller_array(st.cell, st.find_spacegroup(), 2.5)
        f = abs(structure_factors(st, hkl)) * 3 * np.exp(-5 / (4 * st.cell.calculate_d_array(hkl) ** 2))      # some scale, and B = 5 A^2
        free = (np.arange(len(hkl)) % 10 != 0).astype(float)                    # 0 = free: every tenth
        with tempfile.TemporaryDirectory() as wd:
            rfree.write_model(st, wd)

            def check(amplitudes):
                write_mtz(os.path.join(wd, "ours.mtz"), "P 21 21 21", st.cell.parameters, hkl,
                          {"F": ("F", amplitudes), "SIGF": ("Q", 0.05 * amplitudes), "FreeR_flag": ("I", free)})
                return rfree.servalcat_rfree(wd, "ours", "ours.mtz", "model.cif", 2.5, False)

            r, fractions = check(f)
            self.assertLess(r, 0.001)
            self.assertIsNone(fractions)                                        # no twin fractions without the twin option
            self.assertGreater(check(np.roll(f, 1))[0], 0.3)                    # every amplitude at its neighbour's index


class Download(unittest.TestCase):
    def test_a_failed_download_is_not_a_result(self):
        with tempfile.TemporaryDirectory() as wd, unittest.mock.patch.object(rfree, "RCSB", "file:///nowhere/"):
            open(os.path.join(wd, "synt.cif.gz"), "w").close()      # the model is in the cache, the deposited data are not
            self.assertFalse(rfree.one(wd, "synt", None, wd))
            self.assertFalse(anom.one(wd, "none", None, wd))
            self.assertEqual(os.listdir(wd), ["synt.cif.gz"])        # no rfree.json, no anom.json: the next call tries again


class R1(unittest.TestCase):
    def test_intensities_of_the_structure_itself(self):
        path = os.path.join(HERE, "sets", "structures", "onitroaniline.cif")
        st = gemmi.make_small_structure_from_block(gemmi.cif.read(path).sole_block())
        st.setup_cell_images()
        st.change_occupancies_to_crystallographic()
        hkl = gemmi.make_miller_array(st.cell, gemmi.SpaceGroup(st.spacegroup_hm), 0.9)
        calc = gemmi.StructureFactorCalculatorX(st.cell)
        i = np.array([abs(calc.calculate_sf_from_small_structure(st, h)) ** 2 for h in hkl.tolist()])
        i *= 7 * np.exp(-1.5 / (2 * st.cell.calculate_d_array(hkl) ** 2))      # some scale, and B = 1.5 A^2
        one = np.ones(len(hkl))

        def check(intensities):      # the data with a and c exchanged: P 21/c for the structure's P 21/a
            a, b, c, _, beta, _ = st.cell.parameters
            with tempfile.TemporaryDirectory() as wd:
                write_mtz(os.path.join(wd, "p.mtz"), "P 1 21/c 1", [c, b, a, 90, beta, 90], hkl[:, [2, 1, 0]] * [1, -1, 1],
                          {"IMEAN": ("J", intensities), "SIGIMEAN": ("Q", one), "FreeR_flag": ("I", one)})
                return r1.check(os.path.join(wd, "p.mtz"), path)

        right = check(i)
        self.assertLess(right["r1"], 0.001)
        self.assertEqual(right["b"], 1.5)
        self.assertGreater(check(np.roll(i, 1))["r1"], 0.3)      # every intensity at its neighbour's index


if __name__ == "__main__":
    unittest.main()
