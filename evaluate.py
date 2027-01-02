#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 3: one line per set in RUN/results.csv. It starts no program.

  evaluate.py RUN

Hard (right or wrong; all three wrong where rugnux did not end with exit code 0 and a p.mtz that
holds a space group and intensities):
  lattice       some change of axes carries the cell of p.mtz onto the reference's: as reduced
                primitive cells, each edge within 2 %, each angle within 2 degrees
  point_group   under one such change of axes the Laue symmetry of p.mtz is the reference's (so
                P 3 2 1 for P 3 1 2 is wrong, and so is a two-fold axis along another cell edge)
  space_group   under one such change also the systematic absences are the reference's: merged
                intensities cannot tell the two apart (so the two hands of a screw axis count as
                one; a screw axis or a glide plane along another cell edge does not).
                "undetermined": not so, but it is so for a group that rugnux's report names
                as an alternative. Empty where the reference gives the point group only.
  Where the cells cannot tell two axes apart (edges within 2 %, a lattice within 2 degrees of a
  more symmetric one), the change of axes that agrees with the reference counts.
  A row's "also" lists further references; the best answer counts.
  as_deposited  "right" when all three are right against the row's own reference alone, without
                "also"; else "wrong". A list nobody has looked through (the held-out one) has no
                "also", so this is the count to compare with it.
  A row without "sg" is a control with no crystal: lattice is right when no p.mtz was written.
Soft (numbers):
  d_min, d_min_ref          resolution of p.mtz and of the reference
  completeness              the part of the reflections of p.mtz's own cell and space group down
                            to d_min_ref that have an intensity; no reference. It is there to be
                            read beside R-free: data that leave reflections out can fit better.
  rfree, rfree_ref          from rfree.py, where it was run
  no_reference              why there is no rfree_ref; rfree is then on rugnux's own free set
  r1                        from r1.py (small molecules), where it was run; no reference
  anomalous_peak            from anom.py, where it was run; no reference
  hand                      "inverted" where that peak is negative beyond its noise (peak x
                            sqrt(sites) < -5): rugnux exchanged I(+) and I(-). Else empty.
Performance:
  seconds                   from start to end of rugnux
"""
import csv
import json
import os
import sys

from servalcat import gemmi
import numpy as np

from rfree import basis_changes

EDGE_TOL, ANGLE_TOL = 0.02, 2.0
HKL = [(h, k, l) for h in range(-7, 8) for k in range(-7, 8) for l in range(-7, 8)]


def shows(ops):
    """What merged intensities show of a group of operations: its Laue rotations and its absences."""
    rot = {tuple(map(tuple, np.array(op.rot) * s)) for op in ops for s in (1, -1)}
    return frozenset(rot), tuple(ops.is_systematically_absent(h) for h in HKL)


def shown(sg, changes):
    """What the group sg shows in the reference's axes, for every change of axes."""
    seen = []
    for t in changes:
        ops, to_ref = sg.operations(), gemmi.Op()
        to_ref.rot = np.round(np.linalg.inv(t) * gemmi.Op.DEN).astype(int).tolist()
        ops.change_basis_forward(to_ref)
        seen.append(shows(ops))
    return seen


def hard(sg, cell, ref_sg, ref_cell, alternatives):
    """(lattice, point_group, space_group) of the answer sg, cell against one reference."""
    changes = basis_changes(gemmi.UnitCell(*cell), sg, gemmi.UnitCell(*ref_cell), ref_sg, EDGE_TOL, ANGLE_TOL)
    if not changes:
        return "wrong", "wrong", "wrong"
    ref, seen = shows(ref_sg.operations()), shown(sg, changes)
    if ref in seen:
        return "right", "right", "right"
    if ref[0] not in {laue for laue, _ in seen}:
        return "right", "wrong", "wrong"
    return "right", "right", "undetermined" if any(ref in shown(x, changes) for x in alternatives) else "wrong"


def report_alternatives(path):
    """The space groups rugnux's report offers as alternatives, in the axes of p.mtz."""
    names = []
    if os.path.exists(path):
        for line in open(path, errors="replace"):
            if line.startswith("SPACE_GROUP_ALTERNATIVES="):
                names = line.split("=")[1].split("|")
    return [sg for sg in map(gemmi.find_spacegroup_by_name, map(str.strip, names)) if sg]


def evaluate(e, wd):
    done = json.load(open(os.path.join(wd, "done.json")))
    row = {"id": e["id"], "exit_code": done["exit_code"], "lattice": "wrong", "point_group": "wrong",
           "space_group": "wrong", "as_deposited": "wrong", "sg": None, "sg_ref": e.get("sg"), "d_min": None, "d_min_ref": e.get("dmin"), "completeness": None,
           "rfree": None, "rfree_ref": None, "no_reference": None, "r1": None, "anomalous_peak": None, "hand": None, "seconds": done["seconds"]}
    mtz = os.path.join(wd, "p.mtz")
    have = done["exit_code"] == 0 and os.path.exists(mtz)
    if "sg" not in e:                      # a control with no crystal
        ended = done["exit_code"] is not None and done["exit_code"] >= 0
        return dict(row, lattice="right" if ended and not os.path.exists(mtz) else "wrong",
                    point_group=None, space_group=None, as_deposited=None)
    if e.get("point_group_only"):          # not judged, whatever rugnux did
        row["space_group"] = None
    if not have:
        return row
    try:
        mtz = gemmi.read_mtz_file(mtz)
        i, sig = (np.array(mtz.column_with_label(c)) for c in ("IMEAN", "SIGIMEAN"))
        d = mtz.make_d_array()[np.isfinite(i) & (sig > 0)]
        row["sg"], row["d_min"] = mtz.spacegroup.hm, round(float(d.min()), 3)
        if e.get("dmin"):
            possible = len(gemmi.make_miller_array(mtz.cell, mtz.spacegroup, e["dmin"]))
            row["completeness"] = round(float(np.sum(d >= e["dmin"]) / possible), 3)
    except Exception as ex:                # a p.mtz without a space group or an intensity is no answer: wrong, as without a p.mtz
        print(f"{e['id']}: p.mtz cannot be used ({type(ex).__name__}: {ex})")
        return row
    alternatives = report_alternatives(os.path.join(wd, "p_report.txt"))
    order = ["wrong", "undetermined", "right"]
    best = max((hard(mtz.spacegroup, mtz.cell.parameters, gemmi.SpaceGroup(r.get("sg", e["sg"])),
                     r.get("cell", e["cell"]), alternatives) for r in [e] + e.get("also", [])),
               key=lambda levels: [order.index(x) for x in levels])
    row["lattice"], row["point_group"], row["space_group"] = best
    own = hard(mtz.spacegroup, mtz.cell.parameters, gemmi.SpaceGroup(e["sg"]), e["cell"], alternatives)
    if e.get("point_group_only"):
        row["space_group"], own = None, own[:2]
    row["as_deposited"] = "right" if set(own) == {"right"} else "wrong"
    for name in ("rfree.json", "r1.json", "anom.json"):       # the numbers of the steps that were run
        if os.path.exists(os.path.join(wd, name)):
            result = json.load(open(os.path.join(wd, name)))
            row.update({k: result[k] for k in row if k in result})
            if result.get("anomalous_peak", 0) * result.get("sites", 0) ** 0.5 < -5:
                row["hand"] = "inverted"
    return row


def main():
    run = sys.argv[1]
    sets = json.load(open(os.path.join(run, "sets.json")))["sets"]
    rows = [evaluate(e, os.path.join(run, e["id"])) for e in sets
            if os.path.exists(os.path.join(run, e["id"], "done.json"))]
    with open(os.path.join(run, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} of {len(sets)} sets: {os.path.join(run, 'results.csv')}")


if __name__ == "__main__":
    main()
