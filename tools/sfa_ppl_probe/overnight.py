#!/usr/bin/env python3
"""Foreground, resumable priority queue for one assigned A3 node. No device management."""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import analyze
import prepare
from layerlab.joint import ARMS
from layerlab.policy import D_EXTEND, D_LEAVE, D_PAIRS, D_REVERSE, D_SINGLE, LAYER_GROUPS, MIXED_V1, REVERSE_MORE
from layerlab.runtime import KIT, write_json

# stage, results subdirectory, suite, chunk cap, repetitions, profiles
STAGES = (
    ("reference", "wiki", "wiki", 1024, 2, ("bf16", "fake", "real")),
    ("controls", "wiki", "wiki", 1024, 2, ("fake-rot", "c8", "stock")),
    ("context", "context", "windows", 1024, 1, ("bf16", "real", "c8", "fake")),
    ("layers", "wiki", "wiki", 1024, 2, ("restore-random", *LAYER_GROUPS)),
    ("chunk", "chunk2048", "wiki", 2048, 2, ("bf16", "fake", "real")),
)

# Opt in explicitly. Check the highest-priority candidate before spending time on more masks.
MIXED_STAGES = (
    ("mix-first", "mixed-wiki", "wiki", 1024, 2, ("mix-g", "real", "c8", "mix-tq4")),
    ("mix-scan", "mixed-wiki", "wiki", 1024, 2, tuple(p for p in MIXED_V1 if p not in ("mix-g", "mix-tq4"))),
    ("mix-context", "mixed-context", "windows", 1024, 1, ("mix-g", "real", "c8")),
)

# New protocol: all comparisons (including the two endpoints) are measured in this run.
D_STAGES = (
    ("d-context", "d-context", "windows", 1024, 1, ("mix-d", "c8", "real", "mix-h", "mix-g")),
    ("d-base", "d-wiki", "wiki", 1024, 2, ("mix-d", "c8", "real", "mix-tq4")),
    ("d-single", "d-wiki", "wiki", 1024, 2, tuple(D_SINGLE)),
    ("d-reverse", "d-wiki", "wiki", 1024, 2, tuple(D_REVERSE)),
    ("d-leave", "d-wiki", "wiki", 1024, 2, tuple(D_LEAVE)),
    ("d-extend", "d-wiki", "wiki", 1024, 2, ("mix-h", *D_EXTEND)),
    ("d-pairs", "d-wiki", "wiki", 1024, 2, tuple(D_PAIRS)),
    ("d-probe", "d-probe", "probe", 1024, 1, ("probe",)),
)


MECH_STAGES = (
    ("m-reverse", "m-wiki", "wiki", 1024, 2, ("c8", "real", "mix-rev-9-12", *REVERSE_MORE)),
    (
        "m-matched",
        "m-matched",
        "windows",
        1024,
        2,
        (
            "c8",
            "real",
            "mix-rev-10",
            "mix-rev-11",
            "mix-rev-13",
            "mix-rev-9-12",
            "mix-drop-9",
            "mix-high-9-25",
        ),
    ),
    ("m-split", "m-split", "split", 1024, 1, ("split",)),
)
# The joint probe changes the policy per request, never the physical cache layout.
JOINT_STAGES = tuple((name, name, name, 1024, 2 if name == "joint-wiki" else 1, (name,)) for name in ARMS)
NIGHTS = {
    "d-night": D_STAGES,
    "mech-night": MECH_STAGES,
    "joint-night": tuple(s for s in JOINT_STAGES if s[0] != "joint-smoke"),
}


def make_windows(args, *, matched=False):
    path = args.out / ("matched.jsonl" if matched else "context-only.jsonl" if args.no_punct else "controls.jsonl")
    if matched:
        # Interleave corpora so even a budget-limited split has paired observations on both.
        count = 24
        windows = list(prepare.frozen(args.data, count, [1024 - prepare.TARGET]))
        pairs = zip(windows[:count], windows[count:], strict=True)
        samples = [row for pair in pairs for row in pair]
        if path.exists() and [json.loads(line) for line in path.read_text().splitlines()] != samples:
            raise ValueError("Matched input changed; use a fresh output directory")
    if not path.exists():
        if not matched:
            samples = list(prepare.frozen(args.data, 24, prepare.HISTORY))
        if not matched and not args.no_punct:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
            samples.extend(prepare.frozen(args.data, 24, [1792], tok))
        temp = path.with_suffix(".partial")
        with temp.open("w") as f:
            for row in samples:
                f.write(json.dumps(row) + "\n")
        temp.replace(path)
    return path


def queue(args):
    start = time.monotonic()
    night = next((stage for stage in args.stages if stage in NIGHTS), None)
    if night and len(args.stages) != 1:
        raise ValueError(f"{night} already selects a complete queue; use it alone")
    if not math.isfinite(args.hours) or args.hours <= 0 or not 0 <= args.reserve_minutes < math.inf:
        raise ValueError("Use a positive finite budget and a non-negative reserve")
    stages = STAGES + MIXED_STAGES + D_STAGES + MECH_STAGES + JOINT_STAGES
    selected = NIGHTS[night] if night else [s for s in stages if s[0] in args.stages]
    total = sum(len(s[-1]) for s in selected)
    print(f"Queue: {total} launches, {args.hours:g} h soft budget, {args.reserve_minutes:g} min reserve", flush=True)
    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)
        if night:
            # A restart must not silently buy another nine hours on a shared node.
            stamp = args.out / f"{night}.json"
            if not stamp.exists():
                write_json(stamp, {"started": time.time()})
            start -= max(0, time.time() - json.loads(stamp.read_text())["started"])
        if args.previous:
            if args.previous.resolve() in (args.out.resolve(), (args.out / "wiki").resolve()):
                raise ValueError("Use a fresh output root, not the previous wiki folder")
            analyze.analyze(args.previous, args.out / "previous-analysis")
    index = 0
    for stage, folder, suite, chunk, repeats, profiles in selected:
        root = args.out / folder
        print(f"{stage}: {suite}, chunk={chunk}, repeats={repeats}", flush=True)
        for profile in profiles:
            index += 1
            if args.dry_run:
                print(f"  [{index}/{total}] {profile}")
                if suite in ARMS:
                    print(f"  {len(ARMS[suite])} arms:", " ".join(a.name for a in ARMS[suite]))
                continue
            if (root / profile / "done.json").exists():
                print("Completed:", profile)
                continue
            # This is a soft budget: never interrupt a running service on a timer.
            elapsed = (time.monotonic() - start) / 60
            if elapsed + args.reserve_minutes >= args.hours * 60:
                print(f"Soft stop before [{index}/{total}] {stage}/{profile} at {elapsed:.1f} min.")
                return
            data = args.data
            if suite in ("windows", "split"):
                data = make_windows(args, matched=stage in ("m-matched", "m-split"))
            before = time.monotonic()
            extra = []
            if suite == "split" or suite in ARMS:
                until = time.time() + (args.hours * 60 - args.reserve_minutes) * 60 - (before - start)
                extra = ["--split-until", str(until)]
            print(f"Starting [{index}/{total}] {stage}/{profile} at {elapsed:.1f} min", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(KIT / "lab.py"),
                    "run",
                    "--data",
                    str(data),
                    "--model",
                    str(args.model),
                    "--out",
                    str(root),
                    "--suite",
                    suite,
                    "--profiles",
                    profile,
                    "--chunk",
                    str(chunk),
                    "--repeats",
                    str(repeats),
                    "--resume",
                    *extra,
                ],
                check=True,
            )
            if extra and not (root / profile / "done.json").exists():
                print(f"{stage} partially complete; restart with more time to finish the remaining samples.")
                return
            print(f"Completed {stage}/{profile} in {(time.monotonic() - before) / 60:.1f} min", flush=True)
        if not args.dry_run and stage in ("reference", "context", "chunk"):
            analyze.analyze(root, root / "analysis")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--previous", type=Path, help="Previous completed wiki folder (bf16, fake, real); read only")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--hours", type=float, help="Soft budget (default 9 for *-night, otherwise 8)")
    p.add_argument("--reserve-minutes", type=float, default=30)
    p.add_argument("--no-punct", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    stages = [s[0] for s in STAGES]
    choices = stages + [s[0] for s in MIXED_STAGES + D_STAGES + MECH_STAGES + JOINT_STAGES] + list(NIGHTS)
    p.add_argument("--stages", nargs="+", choices=choices, default=stages)
    options = p.parse_args()
    if options.hours is None:
        options.hours = 9 if any(s in NIGHTS for s in options.stages) else 8
    queue(options)
