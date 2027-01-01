#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Step 1: run rugnux on every set of a set list, one after the other.

  run.py SETS.json --rugnux BIN --data DIR --out RUN [--only id,id] [--timeout S]

Every set gets the same command, whatever the rugnux version:

  rugnux -o p --no-export-unmerged <inputs>

RUN/sets.json       a copy of the set list, as given to the last call
RUN/run.json        which rugnux, which machine, which commit of this repository (of the first call)
RUN/<id>/           p.mtz, p_report.txt, p_log.txt (rugnux's files), run.log (its terminal output),
                    done.json (exit code, time)

This script opens no result. A set that has a done.json is not run again, so the same command
continues an interrupted run, and sets added to the list since are run then. It continues with
the same rugnux binary only (its SHA-256 is in run.json). A set whose inputs are not on the
machine is skipped and gets no done.json: the later steps leave it out, and the number of sets
in the summary shows it.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time

OPTIONS = ["-o", "p", "--no-export-unmerged"]
KEEP = ("p.mtz", "p_report.txt", "p_log.txt", "run.log")


def output_of(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
        return (r.stdout + r.stderr).strip()
    except OSError:
        return ""


def run_set(binary, inputs, wd, timeout):
    """Run rugnux in the empty directory wd; keep the files of KEEP and write done.json."""
    shutil.rmtree(wd, ignore_errors=True)
    os.makedirs(wd)
    cmd = [binary] + OPTIONS + inputs
    done = {"cmd": " ".join(cmd), "exit_code": None, "timed_out": False}
    start = time.monotonic()
    with open(os.path.join(wd, "run.log"), "w") as log:
        try:
            done["exit_code"] = subprocess.run(cmd, cwd=wd, stdout=log, stderr=log, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            done["timed_out"] = True
    done["seconds"] = round(time.monotonic() - start, 1)
    for name in os.listdir(wd):
        if name not in KEEP:
            path = os.path.join(wd, name)
            shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
    with open(os.path.join(wd, "done.json"), "w") as f:
        json.dump(done, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", help="a set list of sets/")
    ap.add_argument("--rugnux", required=True, help="the rugnux binary")
    ap.add_argument("--data", required=True, help="the directory the inputs of the set list are relative to")
    ap.add_argument("--out", required=True, help="the run directory")
    ap.add_argument("--only", help="run only these sets (ids, separated by commas)")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds for one set (default 3600)")
    a = ap.parse_args()

    binary, here = os.path.realpath(a.rugnux), os.path.dirname(os.path.abspath(__file__))
    sets_json = open(a.sets).read()
    sets = json.loads(sets_json)["sets"]
    os.makedirs(a.out, exist_ok=True)
    sha256, run_json = hashlib.sha256(open(binary, "rb").read()).hexdigest(), os.path.join(a.out, "run.json")
    if os.path.exists(run_json):
        if json.load(open(run_json))["rugnux_sha256"] != sha256:
            sys.exit(f"{a.out} was begun with another rugnux binary than {binary}: one run, one binary")
    else:
        run = {"rugnux": re.search(r"Version.*|$", output_of([binary])).group(), "rugnux_sha256": sha256,
               "options": OPTIONS, "timeout": a.timeout, "sets": os.path.basename(a.sets),
               "harness": output_of(["git", "-C", here, "describe", "--always", "--dirty"]),
               "host": socket.gethostname(),
               "gpus": output_of(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]).splitlines(),
               "start": time.strftime("%F %T")}
        with open(run_json, "w") as f:
            json.dump(run, f, indent=1)
    with open(os.path.join(a.out, "sets.json"), "w") as f:
        f.write(sets_json)

    only = a.only.split(",") if a.only else None
    for n, e in enumerate(sets, 1):
        wd = os.path.join(a.out, e["id"])
        if (only and e["id"] not in only) or os.path.exists(os.path.join(wd, "done.json")):
            continue
        inputs = [os.path.join(os.path.abspath(a.data), p) for p in e["inputs"]]
        if not all(os.path.exists(p) for p in inputs):      # not run: it must not look like a failure of rugnux
            print(f"[{n}/{len(sets)}] {e['id']} SKIPPED: its inputs are not in {a.data}", flush=True)
            continue
        print(f"[{n}/{len(sets)}] {e['id']}", flush=True)
        run_set(binary, inputs, os.path.abspath(wd), a.timeout)


if __name__ == "__main__":
    main()
