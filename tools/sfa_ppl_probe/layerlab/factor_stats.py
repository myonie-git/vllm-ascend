"""Paired numerical diagnostics; only aggregate tables leave the evaluation directory."""

import time
from collections import defaultdict
from itertools import combinations
from random import Random
from statistics import fmean, median, quantiles

from . import dynamic, ppl
from .policy import N

BOOTSTRAPS = 10_000
LIMIT = 0.05
MARGIN = 0.003
G, L, Q, H = "template-global", "template-layer", "request-shared", "hybrid8"


def groups(rows):
    result = defaultdict(list)
    for row in rows:
        result[row.cohort].append(row.key)
    return result


def percentile(values, p):
    return quantiles(values, n=100, method="inclusive")[p - 1] if len(values) > 1 else values[0]


def progress(stage, records, rows, expected, until):
    times = defaultdict(list)
    for record in records:
        times[record["corpus"]].append(record["request_s"])
    sizes = groups(rows)
    estimates = []
    for corpus, keys in sizes.items():
        obs = times[corpus]
        if obs:
            remaining = len(keys) * (expected // len(rows)) - len(obs)
            estimates.append((remaining * median(obs), remaining * percentile(obs, 90)))
    eta = "warming up"
    if len(estimates) == len(sizes):
        p50, p90 = map(sum, zip(*estimates, strict=True))
        eta = f"score-only projection {p50 / 60:.1f}/{p90 / 60:.1f} min (median/P90)"
    stop = "" if until == float("inf") else f", {(until - time.time()) / 60:.1f} min until soft stop"
    print(f"{stage}: {len(records)}/{expected}, {eta}{stop}", flush=True)


def estimate(stage, corpus, label, domains, *, draws=BOOTSTRAPS):
    """Cluster first, then independently resample each corpus for an equal-domain mean."""
    samples = []
    for differences in domains:
        clusters = defaultdict(list)
        for key, value in differences.items():
            clusters[key.partition("-w")[0]].append(value)
        samples.append([fmean(v) for v in clusters.values()])
    rng = Random(17)
    boot = [0.0] * draws
    for values in samples:
        n = len(values)
        for i in range(draws):
            boot[i] += sum(rng.choices(values, k=n)) / (n * len(samples))
    boot.sort()
    return dict(
        stage=stage,
        corpus=corpus,
        contrast=label,
        units=sum(map(len, samples)),
        mean=fmean(map(fmean, samples)),
        lo95=boot[draws // 40 - 1],
        hi95=boot[-draws // 40 - 1],
    )


def slot_sets(slots):
    return [set(s) for s in slots] if isinstance(slots[0], list) else [set(slots)] * N


def overlap(left, right):
    # Exclude the guaranteed anchor from agreement.
    return fmean((len(a & b) - 1) / (len(a) - 1) for a, b in zip(slot_sets(left), slot_sets(right), strict=True))


def summarize(root, rows, arms, records, masks, old):
    """Report policy interactions in NLL, never a claim about native cache storage."""
    values = defaultdict(list)
    seconds = defaultdict(list)
    for r in records:
        values[r["id"], r["arm"]].append(r["nll"])
        seconds[r["corpus"], r["arm"]].append(r["request_s"])
    means = {k: fmean(v) for k, v in values.items()}
    main = "clean" in arms
    reference = "clean" if main else L
    effects = defaultdict(list)
    summary, contrasts = [], []
    for corpus, keys in groups(rows).items():

        def delta(a, b, keys=keys):
            return {k: means[k, a] - means[k, b] for k in keys}

        comparisons = [(H, L)] if main else [(H, L), ("core-only", L), ("except-core", L)]
        if main:
            comparisons.extend(((H, Q), (G, "static8"), (H, "static8"), (H, G), (L, G), (Q, G)))
        vectors = {f"{a} minus {b}": delta(a, b) for a, b in comparisons}
        x, y, z = (L, Q, G) if main else ("core-only", "except-core", L)
        vectors["interaction"] = {k: means[k, H] - means[k, x] - means[k, y] + means[k, z] for k in keys}
        for label, diffs in vectors.items():
            contrasts.append(estimate(root.name, corpus, label, [diffs]))
            effects[label].append(diffs)
        for arm in arms:
            if arm == reference:
                continue
            diff = delta(arm, reference)
            times = seconds[corpus, arm]
            row = dict(
                corpus=corpus,
                arm=arm,
                ref=reference,
                windows=len(keys),
                mean_delta=fmean(diff.values()),
                p95=percentile(list(diff.values()), 95),
                worst=max(diff.values()),
                overlap_H=fmean(overlap(masks[k][arm], masks[k][H]) for k in keys),
                p50_s=median(times),
                p90_s=percentile(times, 90),
            )
            if main:
                new = {k for k, v in diff.items() if v > LIMIT}
                bad_h = {k for k, v in delta(H, reference).items() if v > LIMIT}
                bad_s = {k for k, v in delta("static8", reference).items() if v > LIMIT}
                bounds = next(
                    (c for c in contrasts if c["corpus"] == corpus and c["contrast"] == f"{H} minus {arm}"), None
                )
                upper = -bounds["lo95"] if bounds else None
                row.update(
                    bad=len(new),
                    new_vs_H=len(new - bad_h),
                    fixed_vs_H=len(bad_h - new),
                    new_vs_static=len(new - bad_s),
                    fixed_vs_static=len(bad_s - new),
                    upper_vs_H=upper,
                    screen=upper < MARGIN and new.issubset(bad_h) if upper is not None else None,
                )
            summary.append(row)
    if root.name == "factor2":
        for label, domains in effects.items():
            contrasts.append(estimate(root.name, "macro", label, domains))
    ppl.export(root / "contrasts.csv", contrasts)
    ppl.export(root / "tails.csv", summary)
    if root.name == "factor2":
        ppl.export(root / "recheck.csv", recheck(rows, arms, old, means))


def recheck(rows, arms, old, means):
    previous = []
    for corpus, keys in groups(rows).items():
        failed = [k for k in keys if fmean(old[k, "static8", i] - old[k, "clean", i] for i in (1, 2)) > LIMIT]
        for arm in arms[1:]:
            previous.append(
                dict(
                    corpus=corpus,
                    arm=arm,
                    prior_static_bad=len(failed),
                    reproduced=sum(means[k, arm] - means[k, "clean"] > LIMIT for k in failed),
                )
            )
    return previous


def audit(folder, rows, prior):
    """Offline contrasts computed from the original queue, without treating repeats as new windows."""
    out = []
    scores = prior.scores
    for stage in ("main2", "main8", "holdout"):
        subset = (
            [r for r in rows if r.key.endswith("-wX")]
            if stage == "holdout"
            else [r for r in rows if not r.key.endswith("-wX") and (r.start > 2048) == (stage == "main8")]
        )
        for corpus, keys in groups(subset).items():
            reps = (1, 2) if stage == "holdout" else (1, 3) if stage == "main8" else (1, 2, 3)
            tests = [("shuffle8", H, reps), (H, "static8", reps)]
            if stage != "holdout":
                tests.extend((a, b, (1,)) for a, b in (("static32", H), ("hybrid32", H), ("static32", "static8")))
            for a, b, passes in tests:
                differences = {k: fmean(scores[k, a, p] - scores[k, b, p] for p in passes) for k in keys}
                row = estimate(stage, corpus, f"{a} minus {b}", [differences])
                out.append(dict(row, rounds=len(passes)))
    folder.mkdir(exist_ok=True)
    ppl.export(folder / "paired.csv", out)
    positions = []
    for corpus, keys in groups([r for r in rows if not r.key.endswith("-wX") and r.key in prior.bank]).items():
        history = int(corpus.rsplit("_h", 1)[1])
        pairs = [(a, b) for a, b in combinations(keys, 2) if a.partition("-w")[0] != b.partition("-w")[0]]
        prev = {}
        for i in range(N):
            current = {k: set(dynamic.anchored(prior.bank[k]["top"][i], 8)[1:]) for k in keys}
            all_pos = [p for s in current.values() for p in s]
            positions.append(
                dict(
                    corpus=corpus,
                    layer=i,
                    windows=len(keys),
                    front7=fmean(p <= 7 for p in all_pos),
                    last7=fmean(p >= history - 7 for p in all_pos),
                    front32=fmean(p < 32 for p in all_pos),
                    last32=fmean(p >= history - 32 for p in all_pos),
                    inter_jaccard=fmean(len(current[a] & current[b]) / len(current[a] | current[b]) for a, b in pairs)
                    if pairs
                    else None,
                    adjacent_jaccard=fmean(len(prev[k] & v) / len(prev[k] | v) for k, v in current.items())
                    if prev
                    else None,
                )
            )
            prev = current
    if positions:
        ppl.export(folder / "nonzero.csv", positions)
    ppl.export(folder / "transfer.csv", transfer(rows, scores))


def transfer(rows, scores, *, splits=2000, budget=8):
    """Select the rule, never a donor's actual positions. Use the same group split across lengths."""
    from .factor import source

    arms = ("static8", H, "dynamic8")
    docs = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.key.endswith("-wX"):
            continue
        passes = (1, 2, 3) if row.start <= 2048 else (1, 3)
        docs[row.cohort][source(row)].append(
            [fmean(scores[row.key, a, i] - scores[row.key, arms[0], i] for i in passes) for a in arms]
        )
    means = {c: {k: tuple(map(fmean, zip(*v, strict=True))) for k, v in data.items()} for c, data in docs.items()}
    rng = Random(20261218)
    results = defaultdict(list)
    for _ in range(splits):
        # Reserve enough calibration sources common to all lengths of each domain.
        chosen = {}
        for c, data in means.items():
            domain = c.partition("_h")[0]
            if domain not in chosen:
                common = set.intersection(*(set(d) for name, d in means.items() if name.partition("_h")[0] == domain))
                chosen[domain] = set(rng.sample(sorted(common), budget))
        train, test = {}, {}
        for c, data in means.items():
            ids = chosen[c.partition("_h")[0]]
            train[c] = [v for k, v in data.items() if k in ids]
            test[c] = tuple(map(fmean, zip(*(v for k, v in data.items() if k not in ids), strict=True)))
        for length in ("2K", "8K"):
            sources = [c for c in train if (int(c.split("_h")[1]) <= 2048) == (length == "2K")]
            if not sources:
                continue
            for target, loss in test.items():
                if length == "8K" and target not in sources:
                    continue
                candidates = {c: train[c] for c in sources}
                for label, pool in (
                    ("mix", sources),
                    ("leave-out", [c for c in sources if c.split("_h")[0] != target.split("_h")[0]]),
                ):
                    if pool:
                        order = rng.sample(pool, len(pool))
                        # Randomize members too; mixed calibration must not favor early IDs.
                        members = {c: rng.sample(train[c], budget) for c in order}
                        candidates[label] = [members[order[j % len(order)]][j // len(order)] for j in range(budget)]
                reference = select(train[target])
                for name, vectors in candidates.items():
                    index = select(vectors)
                    results[length, name, target].append((index, loss[index], loss[index] - loss[reference]))
    out = []
    for (length, name, target), items in results.items():
        choices, delta, regret = zip(*items, strict=True)
        out.append(
            dict(
                history=length,
                source=name,
                target=target,
                calibration=budget,
                splits=splits,
                **{a: choices.count(i) / splits for i, a in enumerate(arms)},
                vs_static8=fmean(delta),
                vs_target_calibration=fmean(regret),
            )
        )
    return out


def select(vectors):
    losses = list(map(sum, zip(*vectors, strict=True)))
    return min(range(len(losses)), key=losses.__getitem__)
