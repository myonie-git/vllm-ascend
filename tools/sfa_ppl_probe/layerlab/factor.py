"""Four-fold position templates and per-request controls on frozen dynamic inputs."""

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest

from . import dynamic, factor_stats, joint, ppl
from .policy import ALL, DYNAMIC, FACTOR, N
from .runtime import fingerprint, write_json

FOLDS = 4
WIDTH = 8
CORE_SOURCES = 12
MAIN = ("clean", "static8", "template-global", "template-layer", "request-shared", "hybrid8")
CORE = ("template-layer", "core-only", "except-core", "hybrid8")


def source(row):
    # Strip length and window suffix, not the corpus: d000 can occur in several corpora.
    return row.key.replace(f"_h{row.start}-", "-", 1).partition("-w")[0]


def make_folds(rows):
    groups = defaultdict(set)
    for row in rows:
        if not row.key.endswith("-wX"):
            groups[row.cohort.partition("_h")[0]].add(source(row))
    folds = {}
    for keys in groups.values():
        order = sorted(keys, key=lambda k: sha256(("factor-v1:" + k).encode()).digest())
        folds.update({key: i % FOLDS for i, key in enumerate(order)})
    return folds


def interleave(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.cohort].append(row)
    return [row for block in zip_longest(*groups.values()) for row in block if row is not None]


def stages(rows, profile):
    batches = {name: group for name, group, *_ in dynamic.batches(rows, DYNAMIC[0])}
    short = interleave(batches["main2"])
    if profile == FACTOR[1]:
        smoke = [r for r in short if r.cohort in ("c4_h1792", "agent_h2048")][:4]
        yield "smoke", smoke, MAIN, 1
    elif profile == FACTOR[2]:
        # A later standalone service repeats both endpoints on the same fixed subset.
        unique = {}
        for row in short:
            unique.setdefault(source(row), row)
        yield "core", interleave(unique.values())[: 5 * CORE_SOURCES], CORE, 2
    else:
        yield "factor2", short, MAIN, 2
        yield "confirm", interleave(batches["holdout"]), MAIN, 2


def top(votes):
    return [0, *sorted(sorted(votes, key=lambda p: (-votes[p], p))[: WIDTH - 1])]


def template(training, hits):
    """Integer weights give each source one vote per layer even with uneven window counts."""
    counts = Counter(source(r) for r in training)
    if not counts:
        raise ValueError("Empty calibration fold")
    scale = math.lcm(*counts.values())
    layers = [Counter() for _ in ALL]
    for row in training:
        weight = scale // counts[source(row)]
        for layer, positions in zip(layers, hits[row.key], strict=True):
            layer.update(dict.fromkeys(positions, weight))
    pooled = Counter()
    for layer in layers:
        pooled.update(layer)
    return top(pooled), [top(layer) for layer in layers]


def masks_for(rows, targets, bank):
    folds = make_folds(rows)
    hits = {k: [dynamic.anchored(r, WIDTH)[1:] for r in item["top"]] for k, item in bank.items()}
    templates = {}
    masks = {}
    for row in targets:
        fold = folds.get(source(row))  # Unseen C4 windows may use all C4 main2 sources.
        key = row.cohort, fold
        if key not in templates:
            training = [
                x for x in rows if x.cohort == row.cohort and not x.key.endswith("-wX") and folds[source(x)] != fold
            ]
            templates[key] = template(training, hits)
        shared, layers = templates[key]
        own = hits[row.key]
        request = top(Counter(p for positions in own for p in positions))
        hybrid = [[0, *sorted(positions)] for positions in own]
        masks[row.key] = {
            "static8": list(joint.FIRST),
            "template-global": shared,
            "template-layer": layers,
            "request-shared": request,
            "hybrid8": hybrid,
            "core-only": [hybrid[i] if i in joint.CORE else layers[i] for i in ALL],
            "except-core": [layers[i] if i in joint.CORE else hybrid[i] for i in ALL],
        }
    return masks


def plan_for(name, row, rep, masks):
    if name == "clean":
        return joint.plan_for(joint.BASE[0], row, rep)
    plan = joint.plan_for(joint.Arm(name, mode="c8"), row, rep)
    slots = masks[row.key][name]
    if isinstance(slots[0], list):
        plan.update(slots=[], layer_slots=slots)
    else:
        plan.update(slots=slots)
    return plan


def prior_scores(root, rows, bank):
    """A shutdown warning can leave the service marker absent; require complete stage data."""
    old = {}
    for stage, group, arms, repeats, _ in dynamic.batches(rows, DYNAMIC[0]):
        first = 3 if stage == "third" else 1
        expected = {
            (row.key, arm.name, rep): row for row in group for arm in arms for rep in range(first, first + repeats)
        }
        path = root / stage
        if json.loads((path / "done.json").read_text())["requests"] != len(expected):
            raise ValueError(f"Wrong dynamic request count: {stage}")
        with (path / "by_doc.csv").open() as f:
            for record in csv.DictReader(f):
                name, rep = record["arm"], int(record["rep"])
                key = record["id"], name, rep
                row = expected.pop(key, None)
                value = float(record["nll"])
                if (
                    row is None
                    or record["corpus"] != row.cohort
                    or int(record["n"]) != len(row.ids)
                    or int(record["scored"]) != len(row.ids) - row.start
                    or not math.isfinite(value)
                ):
                    raise ValueError(f"Bad or duplicate dynamic score in {stage}: {key}")
                if name == "hybrid8" and row.key in bank:
                    positions = [sorted(dynamic.anchored(r, WIDTH)) for r in bank[row.key]["top"]]
                    plan = plan_for(name, row, rep, {row.key: {name: positions}})
                    item = json.loads((path / "scores" / name / f"rep-{rep}" / f"{row.key}.json").read_text())
                    if item["identity"] != fingerprint((row.manifest(), plan)) or item["score"]["nll"] != value:
                        raise ValueError(f"Dynamic hybrid8 checkpoint mismatch: {stage}/{row.key}")
                old[key] = value
        if expected:
            raise ValueError(f"Missing dynamic observations: {stage}")
    return old


@dataclass
class Prior:
    protocol: dict
    bank: dict
    scores: dict
    missing: list

    def signature(self):
        return fingerprint(
            (
                self.protocol,
                sorted((key, item["top_sha"]) for key, item in self.bank.items()),
                sorted(self.scores.items()),
                [r.key for r in self.missing],
            )
        )


def prepare(rows, args, *, full=False):
    root = args.dynamic_run.resolve()
    if args.cmd == "run" and (args.out.resolve().is_relative_to(root) or root.is_relative_to(args.out.resolve())):
        raise ValueError("Use a separate factor directory outside the existing dynamic run")
    prior = json.loads((root / "protocol.json").read_text())
    tp = 16
    if (
        prior["suite"] != DYNAMIC[0]
        or prior["samples"] != ppl.manifest(rows)
        or prior["tp"] != tp
        or prior["chunk"] != 1024
        or prior["graph"]
    ):
        raise ValueError("Need the matching full joint-dynamic run, original windows, TP16 and eager chunk 1024")
    bank = {}
    for row in rows:
        path = root / DYNAMIC[0] / "rankings" / f"{row.key}.json"
        if path.is_file():
            identity = fingerprint((row.ids[: row.start], dynamic.QUERIES, tp))
            bank[row.key] = dynamic.read_ranking(path, row.start, identity)
    scores = prior_scores(root, rows, bank)
    if full:
        if len(bank) != len(rows):
            raise ValueError("Weekend needs the complete original ranking bank")
        return Prior(prior, bank, scores, [])
    targets = []
    for stage, group, arms, repeats in stages(rows, args.suite):
        targets.extend(group)
        print(
            f"{stage}: {len(group)} windows x {len(arms)} arms x {repeats} = {len(group) * len(arms) * repeats} scores"
        )
    cohorts = {r.cohort for r in targets}
    needed = {r.key for r in targets}
    needed.update(r.key for r in rows if r.cohort in cohorts and not r.key.endswith("-wX"))
    missing = [r for r in rows if r.key in needed and r.key not in bank]
    print(f"Verified {len(scores)} scores and {len(bank)}/{len(rows)} rankings. Missing for this queue: {len(missing)}")
    if missing and not args.reprobe_missing:
        raise ValueError("Missing rankings: restore originals or explicitly allow --reprobe-missing in the new run")
    return Prior(prior, bank, scores, missing)


def freeze(path, value):
    if not path.exists():
        write_json(path, value)
    if json.loads(path.read_text()) != value:
        raise ValueError(f"Changed fold, ranking or mask: {path}")


def schedule(group, arms, repeats):
    for i, row in enumerate(group):
        offset = i % len(arms)
        order = arms[offset:] + arms[:offset]
        for rep in range(1, repeats + 1):
            for arm in order if rep == 1 else reversed(order):
                yield row, arm, rep


def score_rounds(root, group, arms, repeats, masks, model, args, run):
    """Checkpoint after each arm, but never summarize an unpaired window."""
    records = []
    expected = len(group) * len(arms) * repeats
    for index, (row, arm, rep) in enumerate(schedule(group, arms, repeats), 1):
        plan = plan_for(arm, row, rep, masks)
        dest = root / "scores" / arm / f"rep-{rep}"
        dest.mkdir(parents=True, exist_ok=True)
        rec = joint.score_once(dest / (row.key + ".json"), row, plan, model, args, run)
        if rec is None:
            print(f"Soft stop: {root.name} {index - 1}/{expected} saved; resume to finish pairs.", flush=True)
            return False
        if (
            (rec["id"], rec["arm"], rec["rep"], rec["corpus"]) != (row.key, arm, rep, row.cohort)
            or rec["scored"] != len(row.ids) - row.start
            or not math.isfinite(rec["nll"])
            or rec["selected_cells"] != N * (len(row.ids) if arm == "clean" else WIDTH)
        ):
            raise ValueError("Incomplete or invalid factor result")
        records.append(rec)
        if index % (len(arms) * repeats * 10) == 0 or index in (len(arms), expected):
            factor_stats.progress(root.name, records, group, expected, args.split_until)
    return records


def run_stage(root, group, arms, repeats, masks, model, args, run):
    records = score_rounds(root, group, arms, repeats, masks, model, args, run)
    if not records:
        return False
    expected = len(records)
    joint.report(root, records)
    factor_stats.summarize(root, group, arms, records, masks, args.prior.scores)
    write_json(root / "done.json", dict(requests=expected, windows=len(group), repeats=repeats))
    return True


def measure(profile, folder, model, rows, args, run):
    prior = args.prior
    bank = prior.bank.copy()
    if not dynamic.collect_bank(
        prior.missing, folder / "rankings", model, args, run, bank, allow_probe=args.reprobe_missing
    ):
        return False
    freeze(
        folder / "frozen.json",
        dict(
            folds=make_folds(rows),
            recovered=[r.key for r in prior.missing],
            rankings={k: v["top_sha"] for k, v in bank.items()},
        ),
    )
    if profile == FACTOR[0]:
        factor_stats.audit(folder.parent / "prior", rows, prior)
    for name, group, arms, repeats in stages(rows, profile):
        root = folder.parent / name
        root.mkdir(exist_ok=True)
        masks = masks_for(rows, group, bank)
        freeze(root / "masks.json", {k: fingerprint(v) for k, v in masks.items()})
        if not run_stage(root, group, arms, repeats, masks, model, args, run):
            return False
    return True
