#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Step 4: one line per run, and the sets on which the runs differ.

  summarize.py RUN [RUN ...]

Hard: how many sets are right, of those the reference can judge. "as deposited": how many are
right in all three against the row's own reference alone, without the alternatives someone added. A set that crashed or timed out
is wrong, so a version cannot look better by not finishing.
Soft: the resolution and R-free, as the median of (ours - reference) with the number of sets in
brackets; and these two, the completeness, R1 and the anomalous peak against the first run
given, which needs no reference, as the number of sets on which this run is better / the same /
worse. Any difference counts, however small: the three numbers say which way the sets moved,
not how far. Both are over the sets that have the numbers in every run given, so all runs are
compared on the same sets.
"hand" is the number of sets written with I(+) and I(-) exchanged.
Performance: the time of the sets every run has, together.
"""
import csv
import os
import statistics
import sys


def number(x):
    return float(x) if x else None


def main():
    runs = sys.argv[1:]
    names = runs                     # the directories as given: a version string need not tell two builds apart
    rows = [{x["id"]: x for x in csv.DictReader(open(os.path.join(r, "results.csv")))} for r in runs]

    def count(run, column, value="right"):
        judged = [x for x in run.values() if x[column]]
        return f"{sum(x[column] == value for x in judged)} / {len(judged)}"

    def median(differences):
        return f"{statistics.median(differences):+.3f} ({len(differences)})" if differences else "-"

    common = set.intersection(*map(set, rows))      # the sets every run has

    def to_reference(run, a, b):
        return median([number(run[i][a]) - number(run[i][b]) for i in common if all(r[i][a] and r[i][b] for r in rows)])

    def to_first(run, a, better=-1):             # better: -1 where lower is better, +1 where higher is
        d = [better * (number(run[i][a]) - number(rows[0][i][a])) for i in common if all(r[i][a] for r in rows)]
        return f"{sum(x > 0 for x in d)} / {sum(x == 0 for x in d)} / {sum(x < 0 for x in d)}"

    print("| run | sets | lattice | point group | space group | undetermined | as deposited | hand inverted | d_min - reference "
          "| R-free - reference | d_min | completeness | R-free | R1 | anomalous peak | hours |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, run in zip(names, rows):
        print(f"| {name} | {len(run)} | {count(run, 'lattice')} | {count(run, 'point_group')} | {count(run, 'space_group')} "
              f"| {count(run, 'space_group', 'undetermined').split()[0]} | {count(run, 'as_deposited')} | {sum(x['hand'] == 'inverted' for x in run.values())} "
              f"| {to_reference(run, 'd_min', 'd_min_ref')} | {to_reference(run, 'rfree', 'rfree_ref')} "
              f"| {to_first(run, 'd_min')} | {to_first(run, 'completeness', +1)} | {to_first(run, 'rfree')} | {to_first(run, 'r1')} | {to_first(run, 'anomalous_peak', +1)} "
              f"| {sum(number(run[i]['seconds']) for i in common) / 3600:.2f} |")

    print("\nd_min, completeness, R-free, R1, anomalous peak: sets better / the same / worse than in the first run.")

    def hard(run, i):
        if i not in run:
            return "not run"
        return " ".join(run[i][c] or "-" for c in ("lattice", "point_group", "space_group")) + (" (hand inverted)" if run[i]["hand"] else "")

    differ = [i for i in dict.fromkeys(i for run in rows for i in run) if len({hard(run, i) for run in rows}) > 1]
    if differ:
        print("\nSets on which the runs differ (lattice, point group, space group):\n")
        print("| set | " + " | ".join(names) + " |")
        print("|---|" + "---|" * len(runs))
        for i in differ:
            print(f"| {i} | " + " | ".join(hard(run, i) for run in rows) + " |")


if __name__ == "__main__":
    main()
