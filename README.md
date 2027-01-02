# dataset-verification

Tests of [rugnux](https://github.com/rugnux) on whole datasets. A rugnux binary is run on every
dataset of a list, and its answer is compared with a reference: the PDB deposition, or XDS.

This repository is separate from rugnux on purpose: the program and the rules that judge it do
not change in the same commit, and every rugnux version is judged by the same rules.

## What is measured, per dataset

| | Column of `results.csv` | Meaning |
|---|---|---|
| Hard | `lattice`, `point_group`, `space_group` | `right` or `wrong`; the space group can also be `undetermined` |
| Soft | `d_min` against `d_min_ref` | resolution of the merged data against the reference |
| Soft | `completeness` | the part of the reflections down to `d_min_ref` that rugnux's data hold; no reference. To be read beside R-free |
| Soft | `rfree` against `rfree_ref` | R-free of the deposited model against rugnux's data and against the deposited data. `no_reference`: why a row has no `rfree_ref`; its `rfree` is then on rugnux's own free set |
| Soft | `anomalous_peak` | height of the anomalous difference map at the model's heavy atoms; no reference |
| Soft | `r1` | small molecules: R1 of the published structure against rugnux's data; no reference |
| Performance | `seconds` | time of the rugnux run |

There is no single verdict. The exact rules are the first lines of each script. A soft number
without a reference compares one rugnux version with another (`summarize.py`: the sets better /
the same / worse than in the first run given).

## The steps

Each step is one script. They hand over plain files in the run directory. The three scripts of
step 2 are independent of each other; each gives numbers and no verdict.

| Step | Script | Does | Writes |
|---|---|---|---|
| 1 | `run.py` | runs rugnux on every set, the same command for all | `<id>/p.mtz`, logs, `done.json` |
| 2 | `rfree.py` | R-free of the deposited model, not refined, with Servalcat (`svr.py`), the depositors' free set | `<id>/rfree.json` |
| 2 | `anom.py` | anomalous difference map at the deposited model's heavy atoms | `<id>/anom.json` |
| 2 | `r1.py` | small molecules: R1 of the published structure, not refined | `<id>/r1.json` |
| 3 | `evaluate.py` | compares with the reference, collects the numbers | `results.csv` |
| 4 | `summarize.py` | one line per run; the sets on which runs differ | a table |

```
pip install -r requirements.txt          # numpy and servalcat, which brings gemmi; the scripts also need curl. No CCP4
./run.py sets/open.json --rugnux /path/to/rugnux --data /data/open --out RUN
./rfree.py RUN --cache cache
./anom.py RUN --cache cache
./r1.py RUN --cache cache
./evaluate.py RUN
./summarize.py RUN [OTHER_RUN ...]
```

`verify.sh RELEASE SETS DATA OUT` does all of them for a rugnux release. `ci/gitea.yml` (a job
started by hand on gitea.psi.ch) and `ci/ra.sbatch` (Slurm) both call it.

The scripts take gemmi from Servalcat (`from servalcat import gemmi`), so there is one gemmi and
`requirements.txt` holds one version: that of Servalcat. Its gemmi is part of the rules (the table
of space groups, the cell reduction), and `svr.py` uses Servalcat's internal functions. Servalcat
0.5.0 carries a development snapshot of gemmi, commit `edac9cd3` ("0.7.6-dev"). Before moving to
another Servalcat version, run `evaluate.py` and `summarize.py` with both versions on a finished
open and a finished inhouse run: `results.csv` and the summary must be identical (as they were
between gemmi 0.7.5 and this one), and so must `rfree.json` of the open run.

R-free values of runs made with REFMAC (this repository before Servalcat) are not comparable with
runs made with Servalcat: over the open sets the values are lower by 0.006 in the median, mostly
because the anisotropic B of the model are now used. What is judged is the difference to the
reference, which the change moved by 0.000 in the median.

The rugnux command is `rugnux -o p --no-export-unmerged <inputs>`: no cell, no space group, no
resolution limit, no model. rugnux has to find everything itself.

For times that can be compared, run one set at a time on a machine that does nothing else, and
one rugnux version after the other.

## The set lists

| List | Sets | Reference |
|---|---|---|
| `sets/open.json` | 213 | public PDB depositions and a few small-molecule sets |
| `sets/inhouse.json` | 58 | standard crystals measured at PSI, against XDS; two controls with no crystal |
| `sets/heldout.json` | 1426 | public PDB depositions, as `open` |

All lists have one format and one set of rules. The held-out sets differ in one thing: they are
not used while rugnux is developed. Nobody tunes rugnux on them, and they are run rarely.
The held-out list shares no PDB entry and no image file with the other two. It is not independent
of `open` by protein or by crystal form: about a tenth of its sets have the space group and the
cell (edges to 2 Å) of a set of `open`, and some are further structures of a protein `open` has.

One row per set:

| Key | Meaning |
|---|---|
| `id` | name of the set |
| `inputs` | the image files given to rugnux, relative to the data directory |
| `sg`, `cell`, `dmin` | the reference. A row without `sg` is a control with no crystal |
| `pdb` | the PDB entry for R-free and the anomalous map |
| `cod` | small molecules: the entry of the Crystallography Open Database for R1 |
| `structure` | small molecules without a COD entry: a CIF in `sets/structures/` for R1 |
| `also` | further references that count as right, each with `sg`, `cell` or both; `note` says why |
| `point_group_only` | the reference (XDS) did not test screw axes: the space group is not judged |

To add a set: put the data in place, add one row, run that set (`run.py --only <id>`; into an
existing run too, with the rugnux binary of that run), and open a pull request with the row alone.

## Not done yet

- Sets of several sweeps (wedges) beyond the three `_all` rows of `open`, stills, and runs with
  a model (molecular replacement, refinement). Each will be a set list of its own.
- `ci/gitea.yml` and `ci/ra.sbatch` have not run yet.

## Tests of the harness itself

`python3 -m unittest discover tests` needs no data and no rugnux, and takes half a minute.
GitHub runs it on every push and pull request (`.github/workflows/test.yml`).

| Test | Checks |
|---|---|
| `test_evaluate.py` | the hard rules, on answers whose verdict is known |
| `test_sets.py` | every row of the three lists: known keys, unique ids, a cell that fits its space group, and its own reference judged right |
| `test_pipeline.py` | `run.py`, `evaluate.py` and `summarize.py` in a row, with a script in place of rugnux that writes an answer whose verdict is known; a run is not continued with another binary |
| `test_numbers.py` | `anom.py`: a positive peak at selenium atoms put into made-up data, the same peak negative with F(+) and F(-) exchanged. `r1.py`: R1 = 0 and the right B on intensities calculated from the structure. `rfree.py`: R-free = 0 with Servalcat on amplitudes calculated from the model, and a high one with the amplitudes displaced. A failed download leaves no result file |

Not tested there: the downloads, `verify.sh` beyond its syntax, and rugnux itself.

Licence: Apache-2.0 (`LICENSE`), so that anyone can use it. `rfree.py` was adapted from
`tools/battery/model_check.py` of the rugnux repository by its authors, who give it under this licence here.
[Servalcat](https://github.com/keitaroyam/servalcat) (MPL-2.0) and the gemmi in it (MPL-2.0) are
imported, and Servalcat is also run as a program; no code of them is here.

`sets/structures/onitroaniline.cif` is the supplementary CIF of M. Lutz and L. Kroon-Batenburg,
"Accurate intensity integration in the twinned γ-form of o-nitroaniline" (2022), IUCrData 7,
x221059, [doi:10.1107/S2414314622010598](https://doi.org/10.1107/S2414314622010598), published under
a CC BY 4.0 licence. Its raw images are at [doi:10.5281/zenodo.7193538](https://doi.org/10.5281/zenodo.7193538).
