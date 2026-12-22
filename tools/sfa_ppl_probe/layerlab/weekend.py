"""A finite single-service queue with frozen inputs and per-stage completion gates."""

import csv
import json
import math
import shutil
import time
from statistics import fmean

from . import dynamic, factor, factor_stats, joint, ppl, weekend_stats
from . import weekend_plan as wp
from .policy import FACTOR, N
from .runtime import fingerprint


def previous(root, rows, prior):
    """Audit stage data, even when shutdown prevented a service-level marker."""
    protocol = json.loads((root / "protocol.json").read_text())
    if (
        protocol["suite"] != FACTOR[0]
        or protocol["samples"] != ppl.manifest(rows)
        or protocol["dynamic_signature"] != prior.signature()
    ):
        raise ValueError("Joint-factor did not use the same inputs and dynamic bank")
    audit = {"factor_protocol": fingerprint(protocol)}
    for name, group, arms, repeats in factor.stages(rows, FACTOR[0]):
        path = root / name
        expected = {(r.key, a, i): r for r in group for a in arms for i in range(1, repeats + 1)}
        marker = json.loads((path / "done.json").read_text())
        if marker != dict(requests=len(expected), windows=len(group), repeats=repeats):
            raise ValueError(f"Wrong prior stage marker: {name}")
        scores = {}
        with (path / "by_doc.csv").open() as f:
            for record in csv.DictReader(f):
                arm = record["arm"]
                key = record["id"], arm, int(record["rep"])
                row = expected.pop(key, None)
                value = float(record["nll"])
                if (
                    row is None
                    or row.cohort != record["corpus"]
                    or int(record["n"]) != len(row.ids)
                    or int(record["scored"]) != len(row.ids) - row.start
                    or not math.isfinite(value)
                    or int(record["selected_cells"]) != N * (len(row.ids) if arm == "clean" else factor.WIDTH)
                ):
                    raise ValueError(f"Bad or duplicate prior factor score: {key}")
                scores[key] = value
        if expected:
            raise ValueError(f"Missing factor scores: {name}")
        audit[name] = fingerprint(sorted(scores.items()))
        if name == "factor2":
            means = {(r.key, a): fmean(scores[r.key, a, i] for i in (1, 2)) for r in group for a in arms}
            check = factor_stats.recheck(group, arms, prior.scores, means)
            with (path / "recheck.csv").open() as f:
                if list(csv.DictReader(f)) != [{k: str(v) for k, v in item.items()} for item in check]:
                    raise ValueError("Factor recheck does not match the two source tables")
            audit["recheck"] = [r for r in check if r["arm"] == wp.S]
    return audit


def prepare(args):
    if args.cmd == "run":
        old, new = args.factor_run.resolve(), args.out.resolve()
        if old.is_relative_to(new) or new.is_relative_to(old):
            raise ValueError("Keep the original factor run read-only")
    original = dynamic.population(args)
    prior = factor.prepare(original, args, full=True)
    audit = previous(args.factor_run, original, prior)
    for r in audit["recheck"]:
        print(r["corpus"], "prior static bad:", r["prior_static_bad"], "reproduced:", r["reproduced"])
    fresh = wp.fresh_rows(args.data, original)
    rows = original + fresh
    print(f"Verified {len(prior.bank)} rankings, {len(prior.scores)} dynamic scores, both factor stages.")
    print(f"Fresh targets {len(fresh)}/{2 * wp.FRESH_PER_DOMAIN}; no backfill from old targets")
    audit["queue"] = queue_plan(wp.stages(rows))
    return rows, prior, audit


def queue_plan(stages):
    queue = {}
    for s in stages:
        if len({r.key for r in s.rows}) != len(s.rows):
            raise ValueError(f"Repeated target in {s.name}")
        print(f"{s.name}: {s.probes} probes + {len(s.rows)} x {len(s.arms)} x {s.repeats} = {s.count}")
        queue[s.name] = dict(
            count=s.count, probes=s.probes, plan=fingerprint(([r.key for r in s.rows], s.arms, s.repeats))
        )
    print("Finite queue:", sum(s["count"] for s in queue.values()), "requests")
    return queue


def make_masks(stage, root, rows, args, model, run, folds, learned, *, planner=wp.masks):
    bank = args.prior.bank
    if stage.name == "core":
        return factor.masks_for([r for r in rows if r.key in bank], stage.rows, bank)
    new = {}
    if stage.probes and not dynamic.collect_bank(
        stage.rows, root / "rankings", model, args, run, new, allow_probe=True, controls=stage.name == "control"
    ):
        return None
    if stage.name == "fresh":
        bank = new
    result = {}
    for r in stage.rows:
        stats = learned[str(folds[r.key])] if learned else None
        slots = planner(r, bank[r.key]["top"], stage.arms, stats, new.get(r.key) if stage.name == "control" else None)
        for mask in slots.values():
            layers = mask if isinstance(mask[0], list) else [mask] * N
            if len(layers) != N or any(
                len(cell) != 8 or cell[0] != 0 or cell != sorted(set(cell)) or cell[-1] >= r.start for cell in layers
            ):
                raise ValueError("Expected anchor plus seven unique history positions at every layer")
        result[r.key] = slots
    return result


def measure(profile, folder, model, rows, args, run):
    return run_queue(folder, model, rows, args, run, wp.stages(rows))


def run_queue(folder, model, rows, args, run, stages, *, learned=None, planner=wp.masks, preflight=0):
    """Never fit on a partial stage; on resume revalidate the identity of every checkpoint."""
    folds = wp.held_out(rows)
    factor.freeze(folder / "folds.json", folds)
    if learned is not None:
        factor.freeze(folder / "groups.json", learned)
    pairs = []
    public, agent = 2.05, 3.0
    for stage in stages:
        root = folder.parent / stage.name
        if stage.name.startswith("pairs-") and not root.exists():
            estimate = 1.12 * (4 * public + agent) * len(stage.arms) * stage.repeats
            if time.time() + estimate >= args.split_until:
                print(f"Soft stop before {stage.name}: insufficient budget for a balanced batch", flush=True)
                return False
        root.mkdir(exist_ok=True)
        if shutil.disk_usage(root).free < 2 * 1024**3:
            raise OSError("Less than 2 GiB free; check disk before resuming")
        if preflight and stage.name == "fresh":
            # Commit the first complete paired windows as part of the real stage. The
            # normal path below revalidates and skips the exact same plan identities.
            first = wp.Stage(stage.name, stage.rows[:preflight], stage.arms, stage.repeats)
            early = make_masks(first, root, rows, args, model, run, folds, learned, planner=planner)
            if early is None or not factor.score_rounds(
                root, first.rows, first.arms, first.repeats, early, model, args, run
            ):
                return False
            print(f"Preflight passed: {first.count} requests credited to {stage.name}", flush=True)
        masks = make_masks(stage, root, rows, args, model, run, folds, learned, planner=planner)
        if masks is None:
            return False
        factor.freeze(root / "masks.json", {k: fingerprint(v) for k, v in masks.items()})
        records = factor.score_rounds(root, stage.rows, stage.arms, stage.repeats, masks, model, args, run)
        if not records:
            return False
        if stage.name in ("smoke", "allocate") or stage.name.startswith("pairs-"):
            for history in (1792, 2048):
                times = [r["request_s"] for r in records if r["n"] - r["scored"] == history and r["arm"] != "clean"]
                if times:
                    if history == 1792:
                        public = max(2.05, factor_stats.percentile(times, 90))
                    else:
                        agent = max(3.0, factor_stats.percentile(times, 90))
        values = weekend_stats.means(records)
        if stage.name == "scan":
            learned = wp.learn(stage.rows, values, folds)
            factor.freeze(folder / "groups.json", learned)
        if stage.name.startswith("pairs-"):
            pairs.append((stage.rows, values))
        marker = dict(
            requests=len(records),
            probes=stage.probes,
            windows=len(stage.rows),
            repeats=stage.repeats,
            digest=fingerprint(records),
        )
        if not (root / "done.json").exists():
            joint.report(root, records)
            if stage.name == "core":
                factor_stats.summarize(root, stage.rows, stage.arms, records, masks, args.prior.scores)
            elif stage.name == "scan":
                weekend_stats.discovery(root, stage.rows, values, folds, learned)
            elif stage.name.startswith("pairs-"):
                weekend_stats.interactions(root, pairs)
            elif stage.name != "smoke":
                weekend_stats.summarize(root, stage, values, masks)
        factor.freeze(root / "done.json", marker)
        print(f"Complete: {stage.name}, {stage.count} requests incl. {stage.probes} probes", flush=True)
    return True
