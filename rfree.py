#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 2: R-free of the deposited model against rugnux's data and against the depositors' data.

  rfree.py RUN --cache DIR [--jobs J]

For every set of the run whose row names a PDB entry (`pdb`) and that has a p.mtz, it writes
RUN/<id>/rfree.json with

  rfree       R-free of the deposited model against rugnux's amplitudes
  rfree_ref   R-free of the same model against the depositors' structure factors

or with `error`, the reason why there are no numbers. Where the deposited data cannot be used
(`no_reference` says why), `rfree` alone is given: rugnux's data on rugnux's own free set. It has
no reference then, but it still compares one rugnux version with another: the reason lies in the
deposited files alone, so every version gets the same kind of number for a set.
Both numbers are made the same way:

  * the model is taken as deposited, with its anisotropic B and its hydrogen atoms, and is never
    refined: Servalcat (svr.py) gives the R-factors after a bulk-solvent and an overall
    anisotropic scaling, and reads no restraint dictionary;
  * both use the depositors' free set, and only the reflections that both data sets have, down
    to the coarser of rugnux's resolution limit and the reference `dmin` of the set list;
  * both data sets are brought into the model's setting first: of all changes of basis that carry
    the data's lattice onto the model's, the one that agrees best with the model is taken (this
    covers another setting, another cell choice and an indexing ambiguity), and the data are then
    reduced with the model's space group;
  * an entry that declares twinning is calculated with Servalcat's twin option, both data sets
    alike; `twin_fractions` and `twin_fractions_ref` are the fractions it found in each;
  * where only intensities were deposited, `servalcat fw` (French and Wilson) makes the amplitudes.

Needs Servalcat in the python that runs this (requirements.txt; it is started with that python,
not looked for on the PATH), and files.rcsb.org for entries not yet in the cache. No CCP4.
R-free values made with REFMAC (this script before Servalcat) cannot be compared with these.
A finished rfree.json is not calculated again. A set whose model or structure factors could not
be downloaded gets no rfree.json and is tried again by the next call. Adapted from
tools/battery/model_check.py of the rugnux repository.
"""
import argparse
import concurrent.futures
import itertools
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile

from servalcat import gemmi
import numpy as np

RCSB = "https://files.rcsb.org/download/"
MAX_ATOMS = 200000          # time and memory grow with the model: 120000 atoms take a minute and 4 GB
HERE = os.path.dirname(os.path.abspath(__file__))
CELL_TOL, ANGLE_TOL = 0.05, 3.0    # which lattices count as the model's; loose, the agreement with the model decides
MEMORY_GB = 32              # for one set: a damaged file must not take the machine


def fetch(name, cache, site=None):
    """A file of the RCSB (or of another site), downloaded into the cache if it is not there."""
    path = os.path.join(cache, name)
    if not os.path.exists(path):
        subprocess.run(["curl", "-sfL", "--retry", "3", "-o", path + f".{os.getpid()}", (site or RCSB) + name], check=True)
        os.replace(path + f".{os.getpid()}", path)
    return path


# ---------------------------------------------------------------- the model's setting

def metric(cell):
    a, b, c, al, be, ga = cell.parameters
    ca, cb, cg = np.cos(np.radians([al, be, ga]))
    return np.array([[a * a, a * b * cg, a * c * cb], [a * b * cg, b * b, b * c * ca], [a * c * cb, b * c * ca, c * c]])


def niggli(cell, sg):
    """Matrix M with (reduced primitive basis) = (conventional basis) @ M, and the reduced cell."""
    gv = gemmi.GruberVector(cell, sg.centring_type(), True)
    gv.niggli_reduce()
    op = gv.change_of_basis
    return np.array(op.rot, float) / op.DEN, gv.get_cell()


UNIMODULAR = np.array([u for u in itertools.product((-1, 0, 1), repeat=9)
                       if round(np.linalg.det(np.reshape(u, (3, 3)))) == 1], float).reshape(-1, 3, 3)


def basis_changes(cell_d, sg_d, cell_m, sg_m, cell_tol=CELL_TOL, angle_tol=ANGLE_TOL):
    """Every T (hkl_model = hkl_data @ T) that carries the data's lattice onto the model's, one per
    distinct reindexing modulo the model's point group."""
    md, red_d = niggli(cell_d, sg_d)
    mm, red_m = niggli(cell_m, sg_m)
    gd, gm = metric(red_d), metric(red_m)
    g = np.einsum("nji,jk,nkl->nil", UNIMODULAR, gd, UNIMODULAR)
    lengths, lm = np.sqrt(np.einsum("nii->ni", g)), np.sqrt(np.diag(gm))
    ok = np.all(np.abs(lengths / lm - 1) < cell_tol, axis=1)
    for i, j in ((1, 2), (0, 2), (0, 1)):
        angle = np.degrees(np.arccos(np.clip(g[:, i, j] / (lengths[:, i] * lengths[:, j]), -1, 1)))
        ok &= np.abs(angle - np.degrees(np.arccos(gm[i, j] / (lm[i] * lm[j])))) < angle_tol
    asu, ops = gemmi.ReciprocalAsu(sg_m), sg_m.operations()
    probe = np.array([[1, 2, 3], [3, 1, 7], [5, 11, 2]]) * 12
    found = {}
    for u in UNIMODULAR[ok]:
        t = md @ u @ np.linalg.inv(mm)
        key = tuple(sorted(tuple(asu.to_asu([int(round(x)) for x in h], ops)[0]) for h in probe @ t))
        if key not in found or np.abs(t - np.eye(3)).sum() < np.abs(found[key] - np.eye(3)).sum():
            found[key] = t
    return list(found.values())


def hkl_key(hkl):
    h = hkl.astype(np.int64) + 1024
    return (h[:, 0] * 2048 + h[:, 1]) * 2048 + h[:, 2]


def index_mtz(hkl, sg, cell):
    """An MTZ of h, k, l and the row number, to let gemmi move the indices."""
    mtz = gemmi.Mtz()
    mtz.spacegroup, mtz.cell = sg, cell
    mtz.add_dataset("d")
    for label, kind in (("H", "H"), ("K", "H"), ("L", "H"), ("S", "R")):
        mtz.add_column(label, kind)
    mtz.set_data(np.column_stack([hkl, np.arange(len(hkl))]).astype(np.float32))
    return mtz


def to_group(hkl, f, sigf, free, cell, sg, src):
    """Reflections reduced to the asymmetric unit of sg. Independent measurements of one reflection
    are averaged (weights 1/sigma^2); copies of the same measurement (same `src`) count once.
    A reflection is free (flag 0) if any of its measurements is."""
    mtz = index_mtz(hkl, sg, cell)
    mtz.ensure_asu()
    a = np.array(mtz, copy=False)
    order = a[:, 3].astype(np.int64)
    hkl, f, sigf, free, src = a[:, :3].astype(int), f[order], sigf[order], free[order], src[order]
    keep = ~sg.operations().systematic_absences(hkl)
    hkl, f, sigf, free, src = hkl[keep], f[keep], sigf[keep], free[keep], src[keep]
    _, first = np.unique(np.column_stack([hkl_key(hkl), src]), axis=0, return_index=True)
    hkl, f, sigf, free = hkl[first], f[first], sigf[first], free[first]
    _, idx, inv = np.unique(hkl_key(hkl), return_index=True, return_inverse=True)
    w = 1.0 / np.maximum(sigf, 1e-6) ** 2
    sw = np.bincount(inv, w)
    flag = np.minimum.reduceat(free[np.argsort(inv, kind="stable")], np.r_[0, np.cumsum(np.bincount(inv))[:-1]])
    return hkl[idx], np.bincount(inv, w * f) / sw, 1.0 / np.sqrt(sw), flag


def reindexed(mtz, t, cell_m, sg_m, labels=("F", "SIGF")):
    """The data of mtz (F, SIGF, FreeR_flag) in the model's setting: expanded to P1 with their own
    space group, reindexed with T, reduced with the model's space group."""
    f, s, free = (np.array(mtz.column_with_label(c)).astype(float) for c in labels + ("FreeR_flag",))
    good = np.isfinite(f) & np.isfinite(s) & (s > 0)
    p1 = index_mtz(mtz.make_miller_array(), mtz.spacegroup, mtz.cell)
    p1.expand_to_p1()
    a = np.array(p1, copy=False)
    hkl, src = a[:, :3].astype(int) @ t, a[:, 3].astype(int)
    integral = np.all(np.abs(hkl - np.round(hkl)) < 1e-3, axis=1) & good[src]
    hkl, src = np.round(hkl[integral]).astype(int), src[integral]
    return to_group(hkl, f[src], s[src], free[src].astype(int), cell_m, sg_m, src)


def fcalc(st, d_min):
    dc = gemmi.DensityCalculatorX()
    dc.d_min = d_min
    dc.grid.setup_from(st)
    dc.set_refmac_compatible_blur(st[0])
    dc.put_model_density_on_grid(st[0])
    asu = gemmi.transform_map_to_f_phi(dc.grid).prepare_asu_data(dmin=d_min, unblur=dc.blur)
    return asu.miller_array, asu.value_array


def shell_r(hkl, fo, fc_hkl, fc, cell, d_lo, d_hi):
    """R against the model after an overall scale and B, on a middle shell (at low resolution the
    solvent, which is not in fc, dominates). Used only to choose the setting."""
    _, i, j = np.intersect1d(hkl_key(hkl), hkl_key(fc_hkl), return_indices=True)
    fo, fc, d = fo[i], fc[j], cell.calculate_d_array(hkl[i])
    sel = (d <= d_lo) & (d >= d_hi) & (fo > 0) & (fc > 0)
    if sel.sum() < 50:
        return None
    fo, fc, s2 = fo[sel], fc[sel], 1.0 / d[sel] ** 2
    slope, lnk = np.polyfit(s2, np.log(fo / fc), 1)
    return float(np.sum(np.abs(fo - np.exp(lnk + slope * s2) * fc)) / np.sum(fo))


def in_model_setting(mtz, fc_hkl, fc, cell_m, sg_m, d_lo, d_hi):
    """The change of basis T that agrees best with the model's structure factors fc, and
    (hkl, F, SIGF, free) of mtz in that setting."""
    best, fc = None, np.abs(fc)
    for t in basis_changes(mtz.cell, mtz.spacegroup, cell_m, sg_m):
        data = reindexed(mtz, t, cell_m, sg_m)
        r = shell_r(data[0], data[1], fc_hkl, fc, cell_m, d_lo, d_hi)
        if r is not None and (best is None or r < best[0]):
            best = r, t, data
    if best is None:
        raise RuntimeError("no change of basis carries the data's lattice onto the model's")
    return best[1], best[2]


# ---------------------------------------------------------------- files for Servalcat

def make_mtz(hkl, f, sigf, free, cell, sg, labels=("F", "SIGF"), kinds=("F", "Q")):
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup, mtz.cell = sg, cell
    mtz.add_dataset("data")
    for label, kind in (labels[0], kinds[0]), (labels[1], kinds[1]), ("FreeR_flag", "I"):
        mtz.add_column(label, kind)
    mtz.set_data(np.column_stack([hkl.astype(float), f, sigf, free]).astype(np.float32))
    return mtz


def read_model(path):
    """The deposited model; where the entry holds part of the asymmetric unit and the operators
    that make the rest (a virus), the rest is generated."""
    st = gemmi.read_structure(path)
    if any(not op.given for op in st.ncs):
        st.expand_ncs(gemmi.HowToNameCopiedChain.Short)
    return st


def write_model(st, wd):
    """The model as deposited, but for atoms of unknown element."""
    st = st.clone()
    st.setup_entities()
    for chain in st[0]:              # an atom of unknown element (UNX) scatters nothing
        for res in chain:
            for k in reversed(range(len(res))):
                if res[k].element == gemmi.Element("X"):
                    del res[k]
    st.remove_empty_chains()
    # mmCIF, as the PDB distributes it
    st.make_mmcif_document().write_file(os.path.join(wd, "model.cif"))
    return "model.cif"


def depositors_data(path, cell_m, sg_m, wd):
    """The first reflection block of the entry's structure-factor file as an MTZ (F, SIGF,
    FreeR_flag with 0 = free) in the model's cell and space group.
    Amplitudes: F_meas, else the mean of F(+) and F(-); else intensities (I, else the mean of I(+)
    and I(-)) through `servalcat fw`. Free set: _refln.status "f" (then only "o" and "f" reflections
    are used), also where pdbx_r_free_flag holds classes; else _refln.pdbx_r_free_flag, where the
    free value is 0 if the flag takes more than two values (CCP4) and the rarer one if two."""
    block = gemmi.as_refln_blocks(gemmi.cif.read(path))[0]
    labels, hkl = block.column_labels(), block.make_miller_array()
    if not np.allclose(block.cell.parameters, cell_m.parameters, rtol=0.02, atol=0.5):
        raise RuntimeError("deposited structure factors in another cell than the model")

    def column(value, sigma, plus, minus):
        if value in labels and sigma in labels:
            return block.make_float_array(value), block.make_float_array(sigma)
        if not all(x in labels for x in (plus, plus + "_sigma", minus, minus + "_sigma")):
            return None
        vp, sp = block.make_float_array(plus), block.make_float_array(plus + "_sigma")
        vm, sm = block.make_float_array(minus), block.make_float_array(minus + "_sigma")
        both, only_p = np.isfinite(vp) & np.isfinite(vm), np.isfinite(vp) & ~np.isfinite(vm)
        return (np.where(both, (vp + vm) / 2, np.where(only_p, vp, vm)),
                np.where(both, np.sqrt(sp ** 2 + sm ** 2) / 2, np.where(only_p, sp, sm)))

    data = column("F_meas_au", "F_meas_sigma_au", "pdbx_F_plus", "pdbx_F_minus")
    amplitudes = data is not None
    if not amplitudes:
        data = column("intensity_meas", "intensity_sigma", "pdbx_I_plus", "pdbx_I_minus")
    if data is None:
        raise RuntimeError("deposited structure factors hold neither amplitudes nor intensities")
    f, s = data
    status = np.array([x.strip("'\"") for x in block.block.find_values("_refln.status")])
    flag = block.make_int_array("pdbx_r_free_flag", -1) if "pdbx_r_free_flag" in labels else np.full(len(hkl), -1)
    values, counts = np.unique(flag[flag >= 0], return_counts=True)
    if len(status) == len(hkl) and np.any(status == "f"):
        use, free = (status == "f") | (status == "o"), np.where(status == "f", 0, 1)
    elif len(values) >= 2:
        free_value = 0 if len(values) > 2 and 0 in values else values[np.argmin(counts)]
        use, free = flag >= 0, np.where(flag == free_value, 0, 1)
    else:
        raise RuntimeError("deposited structure factors mark no free set")
    use &= np.isfinite(f) & np.isfinite(s) & (s > 0)
    hkl, f, s, free = to_group(hkl[use], f[use], s[use], free[use], cell_m, sg_m, np.arange(use.sum()))
    if amplitudes:
        return make_mtz(hkl, f, s, free, cell_m, sg_m)
    make_mtz(hkl, f, s, free, cell_m, sg_m, ("I", "SIGI"), ("J", "Q")).write_to_file(os.path.join(wd, "deposited_i.mtz"))
    with open(os.path.join(wd, "fw.log"), "w") as log:
        subprocess.run([sys.executable, "-m", "servalcat", "fw", "--hklin", "deposited_i.mtz", "--labin", "I,SIGI,FreeR_flag",
                        "-o", "deposited_fw"], stdout=log, stderr=log, cwd=wd)
    mtz = gemmi.read_mtz_file(os.path.join(wd, "deposited_fw.mtz"))
    mtz.column_with_label("FREE").label = "FreeR_flag"
    return mtz


def servalcat_rfree(wd, name, mtz, model, d_min, twin):
    """R-free of the model as it is, and the twin fractions (None without `twin`): svr.py, in a
    process of its own, whose output is the log and which the time limit can end."""
    with open(os.path.join(wd, name + ".log"), "w") as log:
        subprocess.run([sys.executable, os.path.join(HERE, "svr.py"), mtz, model, f"{d_min:.3f}"] + ["twin"] * twin,
                       stdout=log, stderr=log, cwd=wd, timeout=3600)
    with open(os.path.join(wd, name + ".log"), errors="replace") as log:
        found = re.search(r"^RESULT (.*)", log.read(), re.M)
    if not found:
        raise RuntimeError(f"Servalcat gave no R-free: see rfree_{name}.log")
    result = json.loads(found.group(1))
    return result["rfree"], result.get("twin_fractions")


# ---------------------------------------------------------------- one set

def check(mtz_path, pdb, d_min_ref, cache, wd):
    model_path, deposited_path = fetch(pdb + ".cif.gz", cache), fetch(pdb + "-sf.cif.gz", cache)
    st = read_model(model_path)
    if len(st) > 1 or st[0].count_atom_sites() > MAX_ATOMS:
        raise RuntimeError(f"the entry has several models or more than {MAX_ATOMS} atoms")
    sg_m, cell_m = st.find_spacegroup(), st.cell
    ours = gemmi.read_mtz_file(mtz_path)
    d_min = max(ours.resolution_high(), d_min_ref or 0)

    d_hi = max(3.0, d_min)                 # the shell on which the setting is chosen
    d_lo = max(8.0, 1.6 * d_hi)
    fc_hkl, fc = fcalc(st, d_hi)
    _, (hkl, f, s, free) = in_model_setting(ours, fc_hkl, fc, cell_m, sg_m, d_lo, d_hi)
    model = write_model(st, wd)
    operators = gemmi.cif.read(model_path).sole_block().find_values("_pdbx_reflns_twin.operator")
    twin = any(gemmi.cif.as_string(op).replace(" ", "").lower() != "h,k,l" for op in operators)
    result = {"rfree": None, "rfree_ref": None, "d_min_used": round(d_min, 3), "twin": twin}
    fractions_ref = None
    try:
        theirs = depositors_data(deposited_path, cell_m, sg_m, wd)
        _, ref = in_model_setting(theirs, fc_hkl, fc, cell_m, sg_m, d_lo, d_hi)
    except Exception as ex:
        # No usable deposited data: R-free of rugnux's data alone, on rugnux's own free set. The
        # model was refined against most of those reflections, so the number reads lower; it has
        # no reference, but it compares one rugnux version with another.
        result["no_reference"] = f"{type(ex).__name__}: {ex}"
        make_mtz(hkl, f, s, free, cell_m, sg_m).write_to_file(os.path.join(wd, "ours.mtz"))
    else:
        _, i, j = np.intersect1d(hkl_key(hkl), hkl_key(ref[0]), return_indices=True)     # the common reflections
        make_mtz(hkl[i], f[i], s[i], ref[3][j], cell_m, sg_m).write_to_file(os.path.join(wd, "ours.mtz"))
        make_mtz(*(x[j] for x in ref), cell_m, sg_m).write_to_file(os.path.join(wd, "deposited.mtz"))
        result["rfree_ref"], fractions_ref = servalcat_rfree(wd, "deposited", "deposited.mtz", model, d_min, twin)
    result["rfree"], fractions = servalcat_rfree(wd, "ours", "ours.mtz", model, d_min, twin)
    if twin:
        result["twin_fractions"], result["twin_fractions_ref"] = fractions, fractions_ref
    return result


def one(set_dir, pdb, d_min_ref, cache):
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_GB << 30, MEMORY_GB << 30))
    with tempfile.TemporaryDirectory(dir=set_dir) as wd:
        try:
            result = check(os.path.join(set_dir, "p.mtz"), pdb, d_min_ref, cache, wd)
        except subprocess.CalledProcessError:      # a download failed: no rfree.json, so the next call tries again
            return False
        except Exception as ex:
            result = {"error": f"{type(ex).__name__}: {ex}"}
        for name in ("ours.log", "deposited.log"):       # Servalcat's logs are kept
            if os.path.exists(os.path.join(wd, name)):
                shutil.copy(os.path.join(wd, name), os.path.join(set_dir, "rfree_" + name))
    with open(os.path.join(set_dir, "rfree.json"), "w") as f:
        json.dump(result, f, indent=1)
    return "error" not in result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--cache", required=True, help="directory for the files of the RCSB")
    ap.add_argument("--jobs", type=int, default=4, help="sets at once (default 4)")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    run, cache = os.path.abspath(a.run), os.path.abspath(a.cache)
    todo = [(os.path.join(run, e["id"]), e["pdb"], e.get("dmin"), cache)
            for e in json.load(open(os.path.join(run, "sets.json")))["sets"] if "pdb" in e
            and os.path.exists(os.path.join(run, e["id"], "p.mtz"))
            and not os.path.exists(os.path.join(run, e["id"], "rfree.json"))]
    with concurrent.futures.ProcessPoolExecutor(a.jobs) as pool:
        ok = sum(pool.map(one, *zip(*todo))) if todo else 0
    print(f"{len(todo)} sets calculated, {ok} with numbers")


if __name__ == "__main__":
    main()
