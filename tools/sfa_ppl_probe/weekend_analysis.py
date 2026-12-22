"""CPU-only Joint-Weekend snapshot and paired estimators. No changes to the running kit."""

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import fmean

from layerlab import factor, ppl, weekend_stats
from layerlab import factor_stats as fs
from layerlab import weekend_plan as wp
from layerlab.policy import WEEKEND, N
from layerlab.runtime import fingerprint
from weekend_photo import table

SHORT = {
    "wikitext2_h1792": "Wiki",
    "c4_h1792": "C4",
    "pg19_h1792": "PG19",
    "code_h1792": "Code",
    "agent_h2048": "Agent",
}
LONG = {"pg19_h7936": "PG19-8K", "code_h7936": "Code-8K", "agent_h8192": "Agent-8K"}
LABELS = SHORT | LONG


@dataclass
class Results:
    stage: wp.Stage
    values: dict
    domains: dict
    seconds: list
    drift: list


@dataclass
class Snapshot:
    root: Path
    plans: list
    done: dict
    pending: str
    stopped: bool
    simulated: bool
    folds: dict


def read_stage(path, stage):
    """Restore the exact numeric types committed by joint.score; validate all cells in scheduled order."""
    marker = json.loads((path / "done.json").read_text())
    records = table(path / "by_doc.csv")
    name = stage.name
    if (
        marker["requests"] != len(records)
        or len(records) + stage.probes != stage.count
        or marker["windows"] != len(stage.rows)
        or marker["probes"] != stage.probes
        or marker["repeats"] != stage.repeats
    ):
        raise ValueError(f"{name}: inconsistent counts")
    schedule = factor.schedule(stage.rows, stage.arms, stage.repeats)
    for rec, (row, arm, rep) in zip(records, schedule, strict=True):
        for field in ("n", "scored", "rep", "selected_cells"):
            rec[field] = int(rec[field])
        for field in ("nll", "tail256", "request_s"):
            rec[field] = float(rec[field])
            if not math.isfinite(rec[field]):
                raise ValueError(f"{name}: non-finite {field}")
        rec["replay_max_rel_l2"] = None if not rec["replay_max_rel_l2"] else float(rec["replay_max_rel_l2"])
        if (
            rec["id"] != row.key
            or rec["corpus"] != row.cohort
            or rec["rep"] != rep
            or rec["arm"] != arm
            or rec["n"] != row.start + 256
            or rec["scored"] != 256
            or rec["request_s"] < 0
            or rec["selected_cells"] != N * (rec["n"] if arm == "clean" else factor.WIDTH)
        ):
            raise ValueError(f"{name}: wrong sample, arm or budget")
    if fingerprint(records) != marker["digest"]:
        raise ValueError(f"{name}: by_doc digest mismatch")
    values = weekend_stats.means(records)
    drift = [2 * abs(r["nll"] - values[r["id"]][r["arm"]]) for r in records if r["rep"] == 2]
    return Results(stage, values, fs.groups(stage.rows), [r["request_s"] for r in records], drift)


def snapshot(root, *, suite=WEEKEND, planner=None, audit="weekend_audit"):
    protocol = json.loads((root / "protocol.json").read_text())
    if protocol["suite"] != suite:
        raise ValueError(f"Expected a {suite} run root")
    # Rebuild the queue from metadata only, never load prompts or device checkpoints.
    rows = [ppl.Sample(s["id"], [], s["score_from"], s["cohort"]) for s in protocol["samples"]]
    if any(r.cohort not in LABELS for r in rows) or len(rows) != len({r.key for r in rows}):
        raise ValueError("Invalid weekend cohort or duplicate window")
    plans = list((planner or wp.stages)(rows))
    queue = protocol[audit]["queue"]
    if set(queue) != {s.name for s in plans}:
        raise ValueError("Queue changed; use report code matching the run")
    service = root / suite / "done.json"
    stopped = service.exists()
    if stopped and json.loads(service.read_text())["protocol"] != fingerprint(protocol):
        raise ValueError("Service completion marker does not match protocol")
    done = {}
    pending = ""
    for stage in plans:
        path = root / stage.name
        plan = fingerprint(([r.key for r in stage.rows], stage.arms, stage.repeats))
        if queue[stage.name] != dict(count=stage.count, probes=stage.probes, plan=plan):
            raise ValueError(f"{stage.name}: incompatible stage plan")
        if (path / "done.json").is_file():
            if pending:
                raise ValueError("Gap in completed stages, check run directory")
            done[stage.name] = read_stage(path, stage)
        elif not pending:
            saved = sum(1 for _ in path.glob("scores/*/*/*.json")) + sum(1 for _ in path.glob("rankings/*.json"))
            pending = f"{stage.name}  {saved}/{stage.count}"
    if stopped and pending:
        raise ValueError("Incomplete stages despite service marker")
    folds = wp.held_out(rows)
    if done and json.loads((root / suite / "folds.json").read_text()) != folds:
        raise ValueError("Frozen source split changed")
    return Snapshot(root, plans, done, pending, stopped, protocol["runtime"]["model"] == "sim", folds)


def sources(deltas):
    grouped = defaultdict(list)
    for key, delta in deltas.items():
        grouped[key.partition("-w")[0]].append(delta)
    return [fmean(v) for v in grouped.values()]


def contrast(data, a, b, corpus=None, *, draws=fs.BOOTSTRAPS):
    """Direct paired contrast or factorial (a1+a2)-(b1+b2). Equal weights across domains."""

    def total(row, arms):
        return row[arms] if isinstance(arms, str) else sum(row[arm] for arm in arms)

    domains = [
        {k: total(data.values[k], a) - total(data.values[k], b) for k in keys}
        for c, keys in data.domains.items()
        if corpus is None or c == corpus
    ]
    result = fs.estimate(data.stage.name, corpus or "macro", "paired", domains, draws=draws)
    result["win"] = fmean(fmean(x < 0 for x in sources(d)) for d in domains)
    return result


def tails(data, arm, corpus=None):
    keys = data.domains[corpus] if corpus else data.values

    def excess(a):
        return {k: data.values[k][a] - data.values[k]["clean"] for k in keys}

    delta = excess(arm)
    bad = {k for k, v in delta.items() if v > fs.LIMIT}
    baseline = {k for k, v in excess(wp.H).items() if v > fs.LIMIT}
    return dict(
        p95=fs.percentile(list(delta.values()), 95),
        worst=max(delta.values()),
        bad=len(bad),
        new=len(bad - baseline),
        fixed=len(baseline - bad),
        h=len(baseline),
        n=len(keys),
    )


def order(values):
    """Same stable index tie-break as wp.selected; average ties for correlations only."""
    return sorted(range(len(values)), key=lambda i: -values[i])


def correlations(a, b):
    def sign(x):
        return (x > 0) - (x < 0)

    def ranks(v):
        return [sum(sign(x - y) for y in v) for x in v]  # twice the centered midrank

    def cosine(x, y):
        denom = math.sqrt(sum(i * i for i in x) * sum(j * j for j in y))
        return sum(i * j for i, j in zip(x, y, strict=True)) / denom if denom else None

    def signs(v):
        return [sign(x - y) for x, y in combinations(v, 2)]

    return cosine(ranks(a), ranks(b)), cosine(signs(a), signs(b))


def overlap(x, y, k):
    return len(set(order(x)[:k]) & set(order(y)[:k]))


def scores(stats):
    a, b = stats["gain"], stats["cost"]
    return a, b, [x + y for x, y in zip(a, b, strict=True)]


def discovery(snap):
    scan = snap.done["scan"]
    mapping = snap.folds
    learned = wp.learn(scan.stage.rows, scan.values, mapping)
    if learned != json.loads((snap.root / WEEKEND / "groups.json").read_text()):
        raise ValueError("The group scores disagree with the frozen scan")
    by_domain = {}
    for c in SHORT:
        rows = [row for row in scan.stage.rows if row.cohort == c]
        by_domain[c] = scores(wp.learn(rows, scan.values, mapping)["-1"])
    return {fold: scores(stats) for fold, stats in learned.items()}, by_domain


def pairs(root, batches):
    """Use the original sign test only at its fixed horizon. Recompute the means from verified scores."""
    rows = table(root / batches[-1].stage.name / "interactions.csv")
    results = {}
    for (i, j), row in zip(wp.PAIRS, rows, strict=True):
        diffs = [weekend_stats.pair_effect(v, i, j) for data in batches for v in data.values.values()]
        if (
            int(row["i"]) != i
            or int(row["j"]) != j
            or int(row["sources"]) != len(diffs)
            or float(row["interaction"]) != fmean(diffs)
        ):
            raise ValueError("Mismatched pair summary")
        if len(batches) == 8:
            if not 0 <= float(row["p"]) <= float(row["q"]) <= 1:
                raise ValueError("Invalid pair significance")
        elif row["p"] or row["q"]:
            raise ValueError("Premature significance results")
        results[i, j] = row
    return results
