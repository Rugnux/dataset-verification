#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 2 for small molecules: R1 of the published structure against rugnux's intensities.

  r1.py RUN --cache DIR

For every set of the run whose row names an entry of the Crystallography Open Database (`cod`)
or a CIF of this repository (`structure`), and that has a p.mtz, it writes RUN/<id>/r1.json with

  r1    sum | |Fo| - |Fc| | / sum |Fo| over all merged reflections, Fo = sqrt(max(I, 0))

  b     the overall B fitted with it, A^2

The structure is taken as published and is not refined. Three numbers are fitted, all of them
properties of the crystal that was measured and not of the structure: the scale, which makes
sum |Fo| = sum |Fc| (a least-squares scale on intensities is set by the strongest reflection
alone where one stands out); the extinction
coefficient x of SHELXL, Fc^2 -> Fc^2 / sqrt(1 + 0.001 x Fc^2 lambda^3 / sin 2theta), without
which the strongest reflections decide the number; and one overall B, Fc^2 -> Fc^2 exp(-B / 2d^2),
without which the number measures how far the temperature of the published structure is from
ours (a difference of 0.5 A^2 moved R1 by 0.04). The data are brought into the structure's setting as in
rfree.py; of the possible reindexings the one with the lowest R1 counts.

There is no reference value. The number compares one rugnux version with another.
"""
import argparse
import json
import os
import subprocess

from servalcat import gemmi
import numpy as np

from rfree import basis_changes, fetch, reindexed

COD = "https://www.crystallography.net/cod/"


def r1(st, hkl, i, wavelength):
    calc = gemmi.StructureFactorCalculatorX(st.cell)
    fc2 = np.array([abs(calc.calculate_sf_from_small_structure(st, h)) ** 2 for h in hkl.tolist()])
    sin_theta = wavelength / (2 * st.cell.calculate_d_array(hkl))
    extinction = 0.001 * wavelength ** 3 / (2 * sin_theta * np.sqrt(1 - sin_theta ** 2))

    fall_off = 1 / (2 * st.cell.calculate_d_array(hkl) ** 2)

    def fitted(x, b):
        f2 = fc2 * np.exp(-b * fall_off)
        f2 = f2 / np.sqrt(1 + x * f2 * extinction)
        fo, fc = np.sqrt(np.clip(i, 0, None)), np.sqrt(f2)
        fo = fo * np.sum(fc) / np.sum(fo)           # the scale: the two sums of amplitudes are equal
        return float(np.sum(np.abs(fo - fc)) / np.sum(fo)), float(b)
    return min(fitted(x, b) for x in [0.0] + list(np.geomspace(1e-4, 100, 61)) for b in np.linspace(-3, 3, 61))


def check(mtz_path, path):
    st = gemmi.make_small_structure_from_block(gemmi.cif.read(path).sole_block())
    st.setup_cell_images()
    st.change_occupancies_to_crystallographic()        # an atom on a special position counts once
    sg = gemmi.find_spacegroup_by_name(st.spacegroup_hm)
    mtz = gemmi.read_mtz_file(mtz_path)
    best = None
    for t in basis_changes(mtz.cell, mtz.spacegroup, st.cell, sg):
        hkl, i, _, _ = reindexed(mtz, t, st.cell, sg, ("IMEAN", "SIGIMEAN"))
        r, b = r1(st, hkl, i, mtz.datasets[-1].wavelength)
        if best is None or r < best["r1"]:
            best = {"r1": round(r, 4), "b": round(b, 1), "reflections": len(hkl)}
    if best is None:
        raise RuntimeError("no change of basis carries the data's lattice onto the structure's")
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--cache", required=True, help="directory for the files of the COD")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    for e in json.load(open(os.path.join(a.run, "sets.json")))["sets"]:
        wd = os.path.join(a.run, e["id"])
        if not ("cod" in e or "structure" in e) or not os.path.exists(os.path.join(wd, "p.mtz")) or os.path.exists(os.path.join(wd, "r1.json")):
            continue
        try:
            if "structure" in e:                    # a file of this repository
                path = os.path.join(os.path.dirname(os.path.abspath(__file__)), e["structure"])
            else:
                path = fetch(e["cod"] + ".cif", a.cache, COD)
            result = check(os.path.join(wd, "p.mtz"), path)
        except subprocess.CalledProcessError:      # a download failed: no r1.json, so the next call tries again
            continue
        except Exception as ex:
            result = {"error": f"{type(ex).__name__}: {ex}"}
        print(e["id"], result, flush=True)
        with open(os.path.join(wd, "r1.json"), "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
