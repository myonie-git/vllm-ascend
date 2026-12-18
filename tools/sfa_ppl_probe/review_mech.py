"""Prepare a local, CSV-only review folder. Never transmit files or walk result trees."""

import argparse
import csv
import math
import os
import shutil
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import fmean, median

from layerlab import ppl, split
from layerlab.policy import JOINT

COMMON = ("summary", "by_doc", "mixed", "pairs")
PREVIOUS = (("d-wiki", (*COMMON, "d_effects")), ("d-context", COMMON), ("d-probe", ("layer_stats",)))
CURRENT = (("m-wiki", COMMON), ("m-matched", COMMON), ("m-split", ("scores", "local", "drift")))
JOINT_CSV = tuple((stage, ("summary", "by_doc", "contrasts")) for stage in JOINT if stage != "joint-smoke")


def contrast(stage, corpus, metric, values, name, positive, negative):
    """One difference per prompt, averaged over matched repeats before resampling."""
    groups = positive + negative
    if not all(group in values for group in groups):
        return None
    reference = values[groups[0]]
    if any(values[group].keys() != reference.keys() for group in groups):
        raise ValueError(f"Unpaired inputs or repeats in {stage}: {name}")
    by_sample = defaultdict(list)
    for key in sorted(reference):
        diff = sum(values[g][key] for g in positive) - sum(values[g][key] for g in negative)
        by_sample[key[0]].append(diff)
    data = [fmean(v) for v in by_sample.values()]
    rng = Random(17)
    boot = sorted(fmean(rng.choices(data, k=len(data))) for _ in range(1000)) if len(data) > 1 else []
    return dict(
        stage=stage,
        corpus=corpus,
        metric=metric,
        contrast=name,
        docs=len(data),
        mean=fmean(data),
        median=median(data),
        positive=sum(x > 0 for x in data),
        lo95=boot[24] if boot else None,
        hi95=boot[974] if boot else None,
    )


def comparisons(stage, values):
    if stage == "m-split":
        for phase in split.PHASES[1:]:
            yield phase + " minus clean", (phase,), ("clean",)
        for i in split.FOCUS:
            yield f"K minus V at {i}", (f"k-{i}",), (f"v-{i}",)
            yield f"interaction at {i}", (f"kv-{i}", "clean"), (f"k-{i}", f"v-{i}")
        for name in split.PROTECT:
            yield f"gain from {name}", ("full-10",), (f"{name}-10",)
        yield "prefix gain over random", ("random-10",), ("prefix-10",)
    elif stage == "d-wiki":
        yield "protect 9 alone", ("mix-tq4",), ("mix-only-9",)
        yield "add 9 to 10", ("mix-only-10",), ("mix-pair-9-10",)
        yield "add 9 to 10-12", ("mix-drop-9",), ("mix-d",)
    else:
        for name in sorted(values):
            if name != "c8":
                yield name + " minus c8", (name,), ("c8",)
        for i, j in ((9, 10), (10, 11)):
            yield f"reverse interaction {i}+{j}", (f"mix-rev-{i}-{j}", "c8"), (f"mix-rev-{i}", f"mix-rev-{j}")


def paired(stage, path):
    scores = stage == "m-split"
    metrics = ("nll_sampled", "nll_window") if scores else ("nll", "nll_sampled") if stage == "m-matched" else ("nll",)
    cells = defaultdict(lambda: defaultdict(dict))
    with path.open() as f:
        for row in csv.DictReader(f):
            for metric in metrics:
                group = row["phase" if scores else "profile"]
                key = row["id"], row.get("rep", "1")
                table = cells[row["corpus"], metric][group]
                if key in table or not math.isfinite(float(row[metric])):
                    raise ValueError(f"Duplicate or invalid observation in {stage}/{group}")
                table[key] = float(row[metric])
    for (corpus, metric), values in cells.items():
        for name, positive, negative in comparisons(stage, values):
            result = contrast(stage, corpus, metric, values, name, positive, negative)
            if result:
                yield result


def review_dawn(run, out, *, day=False, dynamic=False, factor=False):
    """Do not transfer per-session CSVs, logs, manifests, prompts or working files."""
    out.mkdir(parents=True, exist_ok=False)
    if factor:
        paths = []
        if (run / "prior").is_dir():
            paths.extend(Path("prior") / name for name in ("paired.csv", "nonzero.csv", "transfer.csv"))
        for stage in ("factor2", "confirm", "core"):
            if not (run / stage / "done.json").is_file():
                if (run / stage).exists() or (stage != "core" and (run / "prior").is_dir()):
                    print(f"Incomplete stage: {stage}. No partial pairs exported.")
                continue
            paths.extend(Path(stage) / name for name in ("summary.csv", "contrasts.csv", "tails.csv"))
            if stage == "factor2":
                paths.append(Path(stage) / "recheck.csv")
    elif dynamic:
        from layerlab.dynamic import STAGES

        paths = [Path(stage) / name for stage in STAGES for name in ("summary.csv", "contrasts.csv", "tails.csv")]
        paths.extend(Path(s) / n for s in ("main2", "main8", "holdout") for n in ("selection.csv", "timing.csv"))
        paths.extend(Path("paired3") / n for n in ("contrasts.csv", "tails.csv"))
        for stage in STAGES:
            if not (run / stage / "done.json").is_file():
                print(f"Incomplete stage: {stage}. Check the number of completed passes.")
    elif day:
        from layerlab.day import STAGES

        paths = [Path(stage) / name for stage in STAGES for name in ("summary.csv", "contrasts.csv", "effects.csv")]
        paths.append(Path("matched.csv"))
        for stage in STAGES:
            if not (run / stage / "done.json").is_file():
                print(f"Incomplete stage: {stage}. Only completed passes, if any, are available.")
    else:
        names = ("long2", "agent2", "long8", "prefix", "agent8", "agent16", "repeat", "long16", "long32")
        paths = [Path("matched.csv"), *(Path(s) / n for s in names for n in ("summary.csv", "contrasts.csv"))]
    count = 0
    for path in paths:
        src = run / path
        if src.is_file() and src.resolve().is_relative_to(run.resolve()):
            dst = out / path
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, dst)
            count += 1
    if not count:
        raise ValueError("No aggregate results")
    print(f"Aggregate CSVs: {count}/{len(paths)}; verify complete arms before export.")


def review(run, previous, out, *, joint=False):
    if joint and previous:
        raise ValueError("Use --joint for the new run alone, without --previous")
    out.mkdir(parents=True, exist_ok=False)
    results = []
    copied = 0
    for root, files in ((run, JOINT_CSV if joint else CURRENT), (previous, PREVIOUS)):
        if root is None:
            continue
        for stage, names in files:
            if joint and not (root / stage / stage / "done.json").is_file():
                print(f"Incomplete stage: {stage}; check the number of complete arms and repeats.")
            for name in names:
                source = root / stage / f"{name}.csv"
                if not source.is_file():
                    print(f"Missing: {stage}/{name}.csv")
                    continue
                if not source.resolve().is_relative_to(root.resolve()):
                    raise ValueError("CSV points outside the result directory")
                target = out / stage / source.name
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, target)
                copied += 1
                if not joint and (name == "scores" or (name == "by_doc" and stage != "d-context")):
                    results.extend(paired(stage, target))
    if joint:
        if not copied:
            raise ValueError("No joint CSVs found; check the result root")
        print(f"Joint CSVs: {copied}/{sum(len(names) for _, names in JOINT_CSV)}")
    elif not results:
        raise ValueError("No paired comparisons found; check the selected result roots")
    else:
        ppl.export(out / "contrasts.csv", results)
    print(f"Local review only: {out}. Check sample counts, file contents and export permissions.")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--previous", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--joint", action="store_true", help="Collect only layer x token aggregate and paired CSVs")
    mode.add_argument("--dawn", action="store_true", help="Collect only aggregate dawn CSVs")
    mode.add_argument("--day", action="store_true", help="Collect aggregate position-zero CSVs only")
    mode.add_argument("--dynamic", action="store_true", help="Collect aggregate ranking and policy CSVs only")
    mode.add_argument(
        "--factor", action="store_true", help="Collect completed factor stages and prior aggregate checks"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.dawn or args.day or args.dynamic or args.factor:
        review_dawn(args.run, args.out, day=args.day, dynamic=args.dynamic, factor=args.factor)
    else:
        review(args.run, args.previous, args.out, joint=args.joint)
