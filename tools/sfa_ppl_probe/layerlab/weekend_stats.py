"""Paired, source-clustered estimates; never treat repeat passes as separate observations."""

from collections import defaultdict
from random import Random
from statistics import fmean

from . import factor_stats as fs
from . import ppl
from . import weekend_plan as wp
from .weekend_plan import GROUPS, PAIRS, H, S


def means(records):
    collected = defaultdict(lambda: defaultdict(list))
    for r in records:
        collected[r["id"]][r["arm"]].append(r["nll"])
    return {k: {arm: fmean(v) for arm, v in row.items()} for k, row in collected.items()}


def discovery(root, rows, values, folds, learned):
    report = []
    for holdout, stats in learned.items():
        # Half the calibration sources, stratified by corpus, as an approximate equal-cost check.
        train = [r for r in rows if folds[r.key] != int(holdout)]
        groups = fs.groups(sorted(train, key=lambda r: wp.stable(r.key)))
        subset = {k for keys in groups.values() for k in keys[: len(keys) // 2]}
        half = wp.learn([r for r in train if r.key in subset], values, folds)["-1"]
        for i in GROUPS:
            report.append(
                dict(
                    held_out=holdout,
                    group=i,
                    gain=stats["gain"][i],
                    cost=stats["cost"][i],
                    single6=i in wp.selected("single", 6, stats),
                    both6=i in wp.selected("both", 6, stats),
                    half_both6_unscored=i in wp.selected("both", 6, half),
                    single_calibration=len(train) * 15,
                    half_calibration=len(subset) * 28,
                )
            )
    ppl.export(root / "discovery.csv", report)


def vectors(stage, keys, values):
    for a in stage.arms:
        if a not in ("clean", H):
            yield f"{a} minus {H}", {k: values[k][a] - values[k][H] for k in keys}
    comparisons = []
    if stage.name == "swap":
        yield (
            "interaction",
            {k: values[k][H] - values[k]["keep-end"] - values[k]["keep-far"] + values[k]["match-count"] for k in keys},
        )
    if "both-6" in stage.arms:
        comparisons.append(("both-6", "single-6"))
    if "lead-6" in stage.arms:
        comparisons.extend((f"lead-{n}", f"vote-{n}") for n in wp.WIDTHS if f"vote-{n}" in stage.arms)
    if "far-2" in stage.arms:
        comparisons.extend([("lead-2", "far-2"), ("lead-2", "half-S"), ("lead-2", "lead-6")])
    if "swap-6" in stage.arms:
        comparisons.extend(
            [
                ("swap-6", "both-6"),
                ("swap-share", "global-share"),
                ("wiki-6", "c4-6"),
                ("global-share", "both-6"),
                ("swap-share", "swap-6"),
            ]
        )
        yield (
            "share x swap",
            {
                k: values[k]["swap-share"] - values[k]["global-share"] - values[k]["swap-6"] + values[k]["both-6"]
                for k in keys
            },
        )
    if stage.name == "control":
        comparisons.extend((a, "rerank") for a in wp.SCORE_CONTROLS)
    for a, b in comparisons:
        yield f"{a} minus {b}", {k: values[k][a] - values[k][b] for k in keys}


def summarize(root, stage, values, masks, *, draws=fs.BOOTSTRAPS):
    effects = defaultdict(list)
    contrasts, tails = [], []
    for corpus, keys in fs.groups(stage.rows).items():
        bounds = {}
        for label, diffs in vectors(stage, keys, values):
            result = fs.estimate(stage.name, corpus, label, [diffs], draws=draws)
            contrasts.append(result)
            effects[label].append(diffs)
            bounds[label] = result["hi95"]
        bad_h = {k for k in keys if values[k][H] - values[k]["clean"] > fs.LIMIT}
        for a in stage.arms:
            if a == "clean":
                continue
            delta = {k: values[k][a] - values[k]["clean"] for k in keys}
            bad = {k for k, x in delta.items() if x > fs.LIMIT}
            upper = bounds.get(f"{a} minus {H}")
            tails.append(
                dict(
                    corpus=corpus,
                    arm=a,
                    windows=len(keys),
                    mean_delta=fmean(delta.values()),
                    p95=fs.percentile(list(delta.values()), 95),
                    worst=max(delta.values()),
                    bad=len(bad),
                    new_vs_H=len(bad - bad_h),
                    fixed_vs_H=len(bad_h - bad),
                    upper_vs_H=upper,
                    screen=upper < fs.MARGIN and bad.issubset(bad_h) if upper is not None else None,
                )
            )
    # Do not pool long validation windows with the new short C4 cohort.
    if stage.name != "validate":
        for label, domains in effects.items():
            contrasts.append(fs.estimate(stage.name, "macro", label, domains, draws=draws))
    ppl.export(root / "contrasts.csv", contrasts)
    ppl.export(root / "tails.csv", tails)
    if stage.name in ("swap", "control"):
        ppl.export(root / "edits.csv", list(edits(stage, masks)))


def edits(stage, masks):
    data = defaultdict(list)
    for row in stage.rows:
        policies = masks[row.key]
        for arm, mask in policies.items():
            for ref, cell in zip(fs.slot_sets(policies[H]), fs.slot_sets(mask), strict=True):
                near = sum(i >= row.start - 7 for i in ref)
                bucket = ("none" if near == 0 else "all" if near == 7 else "partial") if stage.name == "swap" else "all"
                data[row.cohort, arm, bucket].append(
                    (len(ref - cell), ref == cell, sum(i >= row.start - 7 for i in cell) / 7)
                )
    for (corpus, arm, bucket), items in data.items():
        changed, same, near = map(fmean, zip(*items, strict=True))
        yield dict(
            corpus=corpus, arm=arm, H_end_bucket=bucket, layers=len(items), changed=changed, unchanged=same, last7=near
        )


def pair_effect(v, i, j):
    return v[f"pair-{i}-{j}"] - v[f"add-{i}"] - v[f"add-{j}"] + v[S]


def adjust(table):
    """Benjamini-Hochberg adjusted p-values for the fixed family of 78 pairs."""
    ordered = sorted(table, key=lambda x: x["p"])
    bound = 1.0
    for rank in range(len(table), 0, -1):
        item = ordered[rank - 1]
        bound = min(bound, item["p"] * len(table) / rank)
        item["q"] = bound


def interactions(root, batches, *, draws=10000):
    """Only the predeclared final batch tests significance; earlier looks are descriptive."""
    table = []
    rng = Random(18)
    for i, j in PAIRS:
        diffs = [pair_effect(values[r.key], i, j) for rows, values in batches for r in rows]
        first = [v for t, v in enumerate(diffs) if not (t // 5) % 2]
        second = [v for t, v in enumerate(diffs) if (t // 5) % 2]
        p = None
        if len(batches) == 8:
            observed = abs(sum(diffs))
            hits = sum(abs(sum(x if rng.getrandbits(1) else -x for x in diffs)) >= observed for _ in range(draws))
            p = (hits + 1) / (draws + 1)
        table.append(
            dict(
                i=i,
                j=j,
                sources=len(diffs),
                interaction=fmean(diffs),
                odd=fmean(first),
                even=fmean(second) if second else None,
                p=p,
                q=None,
            )
        )
    if len(batches) == 8:
        adjust(table)
    ppl.export(root / "interactions.csv", table)
    if len(batches) >= 2:
        ppl.export(root / "regret.csv", list(regret(batches)))


def regret(batches):
    # Alternate balanced five-source batches between train and test. Never score a predicted outcome.
    ring = {(i, i + 1) for i in GROUPS[:-1]} | {(0, GROUPS[-1])}
    budgets = {"single": set(), "ring": ring, "random": set(Random(19).sample(PAIRS, len(ring))), "full": set(PAIRS)}
    for fold in (0, 1):
        train = [v for _, scores in batches[1 - fold :: 2] for v in scores.values()]
        test = [v for _, scores in batches[fold::2] for v in scores.values()]
        additive = {(i, j): fmean(v[f"add-{i}"] + v[f"add-{j}"] - v[S] for v in train) for i, j in PAIRS}
        joint = {(i, j): fmean(v[f"pair-{i}-{j}"] for v in train) for i, j in PAIRS}
        oracle = [min(v[f"pair-{i}-{j}"] for i, j in PAIRS) for v in test]
        for method, measured in budgets.items():
            predictions = {p: joint[p] if p in measured else additive[p] for p in PAIRS}
            i, j = min(PAIRS, key=predictions.get)
            actual = [v[f"pair-{i}-{j}"] for v in test]
            yield dict(
                test_fold=fold,
                method=method,
                calibration=14 + len(measured),
                i=i,
                j=j,
                sources=len(test),
                nll=fmean(actual),
                oracle=fmean(oracle),
                regret=fmean(actual) - fmean(oracle),
            )
