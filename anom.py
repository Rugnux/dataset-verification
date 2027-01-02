#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 2 for the anomalous signal: the anomalous difference map at the deposited model's heavy atoms.

  anom.py RUN --cache DIR [--jobs J]

For every set of the run whose row names a PDB entry (`pdb`) and that has a p.mtz, it writes
RUN/<id>/anom.json with

  anomalous_peak   mean height of the map at the model's atoms from phosphorus up, in units of
                   the map's rms
  sites            how many such atoms; the noise of the peak is about 1/sqrt(sites)
  reflections      how many Bijvoet differences the map was made of

The map is the plain anomalous difference Fourier: coefficients F(+) - F(-) of p.mtz with the
phases of the deposited model minus 90 degrees, no weights, down to the coarser of rugnux's
resolution limit and the reference `dmin` of the set list (so two versions that both reach the
reference are compared on the same reflections). The model is not
refined. The data are brought into the model's setting as in rfree.py.

There is no reference value. The number compares one rugnux version with another. (rugnux's
F(+) and F(-) depend on its sigmas, so a change of the error model moves this number too.)
"""
import argparse
import concurrent.futures
import json
import os
import resource
import subprocess

from servalcat import gemmi
import numpy as np

from rfree import MAX_ATOMS, MEMORY_GB, fcalc, fetch, hkl_key, in_model_setting, read_model

MIN_Z = 15           # phosphorus


def bijvoet_differences(mtz, t, sg_m):
    """F(+) - F(-) of mtz in the model's setting (hkl_model = hkl_data @ T), one value per acentric
    reflection of the model's asymmetric unit: the mean over the symmetry mates."""
    plus, minus = (np.array(mtz.column_with_label(c)).astype(float) for c in ("F(+)", "F(-)"))
    good = np.isfinite(plus) & np.isfinite(minus)
    hkl, diff = mtz.make_miller_array()[good], (plus - minus)[good]
    asu, ops = gemmi.ReciprocalAsu(sg_m), sg_m.operations()
    total, count = {}, {}
    for op in mtz.spacegroup.operations().sym_ops:
        move = np.array(op.rot) / op.DEN @ t
        moved = hkl @ move
        hand = np.sign(np.linalg.det(move))            # an improper operation exchanges (+) and (-)
        for h, d in zip(np.round(moved).astype(int).tolist(), diff):
            if ops.is_reflection_centric(h):
                continue
            h, isym = asu.to_asu(h, ops)               # odd isym: h itself; even: its Friedel mate
            key = tuple(h)
            total[key] = total.get(key, 0.0) + d * hand * (1 if isym % 2 else -1)
            count[key] = count.get(key, 0) + 1
        if not np.allclose(moved, np.round(moved), atol=1e-3):
            raise RuntimeError("the change of basis gives fractional indices")
    keys = list(total)
    return np.array(keys), np.array([total[k] / count[k] for k in keys])


def check(mtz_path, pdb, d_min_ref, cache):
    st = read_model(fetch(pdb + ".cif.gz", cache))
    if len(st) > 1 or st[0].count_atom_sites() > MAX_ATOMS:
        raise RuntimeError(f"the entry has several models or more than {MAX_ATOMS} atoms")
    sites = [atom.pos for chain in st[0] for res in chain for atom in res if atom.element.atomic_number >= MIN_Z]
    if not sites:
        raise RuntimeError("the model has no atom from phosphorus up")
    sg_m, cell_m = st.find_spacegroup(), st.cell
    mtz = gemmi.read_mtz_file(mtz_path)
    d_min = max(mtz.resolution_high(), d_min_ref or 0)      # as in rfree.py: the coarser of the two limits
    d_hi = max(3.0, d_min)                 # the shell on which the setting is chosen, as in rfree.py
    fc_hkl, fc = fcalc(st, d_min)
    t, _ = in_model_setting(mtz, fc_hkl, fc, cell_m, sg_m, max(8.0, 1.6 * d_hi), d_hi)
    hkl, diff = bijvoet_differences(mtz, t, sg_m)
    _, i, j = np.intersect1d(hkl_key(hkl), hkl_key(fc_hkl), return_indices=True)
    coefficients = diff[i] * np.exp(1j * (np.angle(fc[j]) - np.pi / 2))
    grid = gemmi.ComplexAsuData(cell_m, sg_m, hkl[i].astype(np.int32), coefficients.astype(np.complex64)) \
        .transform_f_phi_to_map(sample_rate=3.0)
    rms = np.sqrt(np.mean(np.square(grid.array, dtype=np.float64)))
    return {"anomalous_peak": round(float(np.mean([grid.tricubic_interpolation(p) for p in sites]) / rms), 2),
            "sites": len(sites), "reflections": len(i)}


def one(set_dir, pdb, d_min_ref, cache):
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_GB << 30, MEMORY_GB << 30))
    try:
        result = check(os.path.join(set_dir, "p.mtz"), pdb, d_min_ref, cache)
    except subprocess.CalledProcessError:      # a download failed: no anom.json, so the next call tries again
        return False
    except Exception as ex:
        result = {"error": f"{type(ex).__name__}: {ex}"}
    with open(os.path.join(set_dir, "anom.json"), "w") as f:
        json.dump(result, f, indent=1)
    return "error" not in result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--cache", required=True, help="directory for the files of the RCSB")
    ap.add_argument("--jobs", type=int, default=4, help="sets at once (default 4)")
    a = ap.parse_args()
    run, cache = os.path.abspath(a.run), os.path.abspath(a.cache)
    todo = [(os.path.join(run, e["id"]), e["pdb"], e.get("dmin"), cache)
            for e in json.load(open(os.path.join(run, "sets.json")))["sets"] if "pdb" in e
            and os.path.exists(os.path.join(run, e["id"], "p.mtz"))
            and not os.path.exists(os.path.join(run, e["id"], "anom.json"))]
    with concurrent.futures.ProcessPoolExecutor(a.jobs) as pool:
        ok = sum(pool.map(one, *zip(*todo))) if todo else 0
    print(f"{len(todo)} sets calculated, {ok} with numbers")


if __name__ == "__main__":
    main()
