#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Step 3: one line per set in RUN/results.csv. It starts no program.

  evaluate.py RUN

Hard (right or wrong; all three wrong where rugnux did not end with exit code 0 and a p.mtz):
  lattice       the reduced primitive cell of p.mtz is the reference's:
                volume within 5 %, each edge within 2 %
  point_group   the lattice is right and the Laue symmetry of p.mtz, in its orientation, is the
                reference's (so P 3 2 1 for P 3 1 2 is wrong)
  space_group   the point group is right and merged intensities cannot tell the space group of
                p.mtz from the reference's: the same Laue symmetry and the same systematic
                absences (so the two hands of a screw axis count as one). For an orthorhombic
                reference the screw axes must also lie along the same cell edges.
                "undetermined": not so, but rugnux's report names the reference's group as an
                alternative. Empty where the reference gives the point group only.
  A row's "also" lists further references; the best answer counts.
  as_deposited  "right" when all three are right against the row's own reference alone, without
                "also"; else "wrong". A list nobody has looked through (the held-out one) has no
                "also", so this is the count to compare with it.
  A row without "sg" is a control with no crystal: lattice is right when no p.mtz was written.
Soft (numbers):
  d_min, d_min_ref          resolution of p.mtz and of the reference
  rfree, rfree_ref          from rfree.py, where it was run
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

import gemmi
import numpy as np

HKL = [(h, k, l) for h in range(-7, 8) for k in range(-7, 8) for l in range(-7, 8)]


def shows(ops):
    """What merged intensities show of a group of operations: its Laue rotations and its absences."""
    rot = {tuple(map(tuple, np.array(op.rot) * s)) for op in ops for s in (1, -1)}
    return frozenset(rot), tuple(ops.is_systematically_absent(h) for h in HKL)


SHOWN_BY = {}      # space-group number -> what each of its settings shows
for _sg in gemmi.spacegroup_table():
    SHOWN_BY.setdefault(_sg.number, set()).add(shows(_sg.operations()))


def reduced(cell, sg):
    gv = gemmi.GruberVector(gemmi.UnitCell(*cell), sg)
    gv.niggli_reduce()
    return gemmi.UnitCell(*gv.cell_parameters())


AXES = [gemmi.Op(x) for x in ("x,y,z", "y,z,x", "z,x,y", "y,x,-z", "x,z,-y", "z,y,-x")]


def same_axes(sg, cell, ref_sg, ref_cell):
    """Orthorhombic: the answer, with its axes in some order, is the reference edge by edge."""
    for op in AXES:
        ops = sg.operations()
        ops.change_basis_forward(op)
        edges = gemmi.UnitCell(*cell).changed_basis_forward(op, False).parameters[:3]
        if shows(ops) == shows(ref_sg.operations()) and all(abs(x / y - 1) < 0.02 for x, y in zip(edges, ref_cell)):
            return True
    return False


def hard(sg, cell, ref_sg, ref_cell, alternatives):
    """(lattice, point_group, space_group) of the answer sg, cell against one reference."""
    a, b = reduced(cell, sg), reduced(ref_cell, ref_sg)
    edges = zip(sorted(a.parameters[:3]), sorted(b.parameters[:3]))
    if not (0.95 < a.volume / b.volume < 1.05 and all(abs(x / y - 1) < 0.02 for x, y in edges)):
        return "wrong", "wrong", "wrong"
    mine, orthorhombic = shows(sg.operations()), ref_sg.crystal_system() == gemmi.CrystalSystem.Orthorhombic
    if mine in SHOWN_BY[ref_sg.number] and (not orthorhombic or same_axes(sg, cell, ref_sg, ref_cell)):
        return "right", "right", "right"
    if mine[0] not in {laue for laue, _ in SHOWN_BY[ref_sg.number]}:
        return "right", "wrong", "wrong"
    return "right", "right", "undetermined" if ref_sg.number in alternatives else "wrong"


def report_alternatives(path):
    """The numbers of the space groups rugnux's report offers as alternatives."""
    names = []
    if os.path.exists(path):
        for line in open(path, errors="replace"):
            if line.startswith("SPACE_GROUP_ALTERNATIVES="):
                names = line.split("=")[1].split("|")
    found = [gemmi.find_spacegroup_by_name(n.strip()) for n in names]
    return {sg.number for sg in found if sg}


def evaluate(e, wd):
    done = json.load(open(os.path.join(wd, "done.json")))
    row = {"id": e["id"], "exit_code": done["exit_code"], "lattice": "wrong", "point_group": "wrong",
           "space_group": "wrong", "as_deposited": "wrong", "sg": None, "sg_ref": e.get("sg"), "d_min": None, "d_min_ref": e.get("dmin"),
           "rfree": None, "rfree_ref": None, "r1": None, "anomalous_peak": None, "hand": None, "seconds": done["seconds"]}
    mtz = os.path.join(wd, "p.mtz")
    have = done["exit_code"] == 0 and os.path.exists(mtz)
    if "sg" not in e:                      # a control with no crystal
        ended = done["exit_code"] is not None and done["exit_code"] >= 0
        return dict(row, lattice="right" if ended and not os.path.exists(mtz) else "wrong",
                    point_group=None, space_group=None, as_deposited=None)
    if not have:
        return row
    mtz = gemmi.read_mtz_file(mtz)
    i, sig = (np.array(mtz.column_with_label(c)) for c in ("IMEAN", "SIGIMEAN"))
    row["sg"], row["d_min"] = mtz.spacegroup.hm, round(float(mtz.make_d_array()[np.isfinite(i) & (sig > 0)].min()), 3)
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
