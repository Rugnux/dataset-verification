# SPDX-License-Identifier: Apache-2.0
"""A merged MTZ as rugnux writes it, with made-up content."""
from servalcat import gemmi
import numpy as np


def write_mtz(path, sg, cell, hkl, columns):
    """columns: label -> (MTZ column type, values)"""
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup, mtz.cell = gemmi.SpaceGroup(sg), gemmi.UnitCell(*cell)
    mtz.add_dataset("synthetic").wavelength = 1.0
    for label, (kind, _) in columns.items():
        mtz.add_column(label, kind)
    mtz.set_data(np.column_stack([hkl] + [values for _, values in columns.values()]).astype(np.float32))
    mtz.write_to_file(path)
