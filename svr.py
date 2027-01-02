#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""R-work and R-free of a model as it is, with Servalcat. rfree.py runs this in a process of its own.

  svr.py HKLIN MODEL D_MIN [twin]

HKLIN holds F, SIGF and FreeR_flag (0 = free). The last line printed is "RESULT " and a JSON object
with rwork, rfree and, with `twin`, the twin fractions Servalcat found.

Nothing is refined, and no restraint dictionary or monomer library is read: the model's structure
factors (anisotropic B and hydrogen atoms as they are in the file), a bulk solvent from a mask, and
an overall scale with an anisotropic B. With `twin` the twin laws come from the cell and the space
group, the fractions from the agreement with the model, and the amplitudes are handled as
intensities, as `servalcat sigmaa --twin` does.

This is `servalcat sigmaa` without its sigma-A estimation and maps, which the R-factors do not
use, and with one difference: Servalcat's functions keep the overall B from going below the value
at which the smallest B of the model reaches 0.1. Data that fall off more slowly than the model
are then scaled wrongly, and not alike for two data sets, so the bound is taken off here. That
needs Servalcat's internal functions; its version is therefore held at one in requirements.txt.

Servalcat brings a gemmi of its own that cannot share a process with the gemmi of the harness,
hence the separate process: servalcat is imported first here, and nothing else imports gemmi.
"""
import json
import sys

import servalcat                       # first: it brings its own gemmi
from servalcat import utils
from servalcat.xtal import french_wilson, sigmaa
from servalcat.xtal.twin import estimate_twin_fractions_from_model, find_twin_domains_from_data

bounded_scale = sigmaa.LsqScale.scale
sigmaa.LsqScale.scale = lambda self, b_min: bounded_scale(self, -1000.0)      # no lower bound of the overall B


def main():
    hklin, model, d_min, twin = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:] == ["twin"]
    hkldata, st, fc_labs, _, _ = sigmaa.process_input(hklin=hklin, labin=["F", "SIGF", "FreeR_flag"], n_bins_ml=None, free=0,
                                                      xyzin=model, d_min=d_min, max_mlbins=30, ignore_multi_models=False)
    hkldata.wavelength = None          # no f' and f"
    addends, addends2 = utils.model.check_atomsf(st, "xray")
    utils.model.find_special_positions(st, fix_occ=True, fix_pos=False, fix_adp=False)
    twin_data = find_twin_domains_from_data(hkldata)[0] if twin else None
    if twin_data:
        twin_data.setup_f_calc(2)
    sigmaa.subtract_common_aniso_from_model(st)
    sigmaa.update_fc(st, fc_labs, d_min=hkldata.d_min_max()[0], monlib=None, source="xray", mott_bethe=False,
                     hkldata=hkldata, twin_data=twin_data, addends=addends, addends2=addends2)
    fc_labs.append("Fbulk")
    intensities = "I" in hkldata.df    # so with twin laws: Servalcat has squared the amplitudes
    scaling = sigmaa.bulk_solvent_and_lsq_scales(hkldata, st, fc_labs, use_int=intensities, twin_data=twin_data)
    if twin_data:
        estimate_twin_fractions_from_model(twin_data, hkldata)
        scaling = sigmaa.bulk_solvent_and_lsq_scales(hkldata, st, fc_labs, use_int=intensities, twin_data=twin_data)
    if intensities:
        french_wilson.determine_initial_Sigma(hkldata, scaling.b_aniso)
        french_wilson.optimize_Sigma(hkldata, scaling.b_aniso)
        french_wilson.french_wilson(hkldata, scaling.b_aniso, labout=["FP", "SIGFP"])
    r = sigmaa.calc_r_and_cc(hkldata, twin_data)[1]
    result = {"rwork": round(float(r["Rwork"]), 4), "rfree": round(float(r["Rfree"]), 4)}
    if twin_data:
        result["twin_fractions"] = [round(float(x), 4) for x in twin_data.alphas]
    print("RESULT", json.dumps(result))


if __name__ == "__main__":
    main()
