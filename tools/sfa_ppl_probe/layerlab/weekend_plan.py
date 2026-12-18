"""Frozen equal-row policy comparisons, without worker dependencies."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from random import Random
from statistics import fmean

import prepare

from . import day, dynamic, factor, joint, ppl
from .policy import ALL, SCORE_CONTROLS, N

S, H, Q = "static8", "hybrid8", "request-shared"
BLOCK = 6
GROUPS = tuple(range(N // BLOCK))
PAIRS = tuple(combinations(GROUPS, 2))
BUDGETS = (3, 6, 9)
METHODS = ("single", "both", "even", "random")
WIDTHS = (2, 6, 13)
FRESH_PER_DOMAIN = 80
BASE = ("clean", S, H)
SWAP = (*BASE, "recent8", "keep-end", "keep-far", "match-count")
SCAN = (S, H, *(f"{op}-{i}" for op in ("add", "drop") for i in GROUPS))
ALLOCATE = (*BASE, *(f"{op}-{n}" for n in BUDGETS for op in METHODS))
SHARE = (*BASE, Q, *(f"{op}-{n}" for n in WIDTHS for op in ("lead", "vote")))
VALIDATE = (*BASE, Q, *(f"{op}-6" for op in METHODS), "lead-6", "vote-6")
CONTROL = ("clean", H, "rerank", *SCORE_CONTROLS)
PAIR_ARMS = (S, H, *(f"add-{i}" for i in GROUPS), *(f"pair-{i}-{j}" for i, j in PAIRS))


@dataclass(frozen=True)
class Stage:
    name: str
    rows: list
    arms: tuple
    repeats: int = 2

    @property
    def probes(self):
        return len(self.rows) if self.name in ("fresh", "control") else 0

    @property
    def count(self):
        return len(self.rows) * len(self.arms) * self.repeats + self.probes


def stable(key):
    return sha256(("weekend-v1:" + key).encode()).digest()


def fresh_rows(path, old):
    taken = {tuple(r.ids[r.start :]) for r in old}
    used = {r.key.removesuffix("-wX") for r in old}
    counts = Counter()
    result = []
    for item in sorted(prepare.frozen(path, 256, [1792]), key=lambda r: stable(r["id"])):
        corpus = item["meta"]["cohort"]
        tokens = item["prompt_token_ids"]
        target = tuple(tokens[-prepare.TARGET :])
        if item["id"] in used or target in taken or counts[corpus] >= FRESH_PER_DOMAIN:
            continue
        result.append(ppl.Sample(item["id"] + "-fresh", tokens, len(tokens) - prepare.TARGET, corpus))
        counts[corpus] += 1
        taken.add(target)
    return factor.interleave(result)


def stages(rows):
    original = [r for r in rows if not r.key.endswith("-fresh")]
    fresh = [r for r in rows if r.key.endswith("-fresh")]
    main, holdout = factor.stages(original, "joint-factor")
    short, confirm = main[1], holdout[1]
    long = [r for r in original if r.cohort in day.LONG and not r.key.endswith("-wX")]
    # Each source contributes only its first short window to discovery.
    unique = {}
    for row in short:
        unique.setdefault(factor.source(row), row)
    scan = factor.interleave(unique.values())
    smoke = [r for r in scan if not r.cohort.startswith("agent")][:3]
    smoke.append(next(r for r in short if r.cohort.startswith("agent")))
    smoke.extend(factor.interleave(long)[:2])
    yield Stage("smoke", smoke, (*BASE, "recent8", "lead-6", "add-1"), 1)
    _, core, arms, _ = next(factor.stages(original, "joint-factor-core"))
    yield Stage("core", core, arms)
    yield Stage("swap", short, SWAP)
    yield Stage("scan", scan, SCAN)
    yield Stage("allocate", short, ALLOCATE)
    yield Stage("share", short, SHARE)
    yield Stage("validate", factor.interleave(long + confirm), VALIDATE)
    if fresh:
        yield Stage("fresh", fresh, VALIDATE)
    yield Stage("control", short, CONTROL)
    # Interleaving after deterministic shuffling makes every full batch domain-balanced.
    subset = factor.interleave(sorted(scan, key=lambda r: stable(r.key)))
    for i in range(8):
        yield Stage(f"pairs-{i + 1}", subset[i * 5 : i * 5 + 5], PAIR_ARMS)


def held_out(rows):
    folds = factor.make_folds([r for r in rows if not r.key.endswith("-fresh")])
    return {r.key: folds.get(factor.source(r), -1) for r in rows}


def learn(scan, values, folds):
    """Per-domain means, then equal weight across domains; -1 is for genuinely new sources."""
    result = {}
    for fold in (-1, *range(factor.FOLDS)):
        training = defaultdict(list)
        for row in scan:
            if folds[row.key] != fold:
                training[row.cohort].append(values[row.key])
        if not training:
            raise ValueError("Empty group discovery fold")

        def mean(arm, training=training):
            return fmean(fmean(x[arm] for x in domain) for domain in training.values())

        gains = [mean(S) - mean(f"add-{i}") for i in GROUPS]
        costs = [mean(f"drop-{i}") - mean(H) for i in GROUPS]
        result[str(fold)] = dict(gain=gains, cost=costs)
    return result


def selected(op, n, stats):
    if op == "add":
        return {n}
    if op == "drop":
        return set(GROUPS) - {n}
    if op == "even":
        return {int((i + 0.5) * len(GROUPS) / n) for i in range(n)}
    if op == "random":
        return set(Random("weekend-v1").sample(GROUPS, len(GROUPS))[:n])
    scores = stats["gain"]
    if op == "both":
        scores = [a + b for a, b in zip(scores, stats["cost"], strict=True)]
    elif op != "single":
        raise ValueError(op)
    return set(sorted(GROUPS, key=lambda i: -scores[i])[:n])


def swap(row, hits):
    """Reuse the same random replacement per side across all four combinations and repeats."""
    out = {a: [] for a in ("keep-end", "keep-far", "match-count")}
    edge = row.start - 7
    for i, cell in enumerate(hits):
        end = [x for x in cell if x >= edge]
        far = [x for x in cell if 0 < x < edge]
        rng = Random(f"weekend-v1:{row.key}:{i}")
        rand_end = rng.sample(range(edge, row.start), len(end))
        rand_far = rng.sample(range(1, edge), len(far))
        out["keep-end"].append([0, *sorted(end + rand_far)])
        out["keep-far"].append([0, *sorted(far + rand_end)])
        out["match-count"].append([0, *sorted(rand_end + rand_far)])
    return out


def hybrid(top):
    return [sorted(dynamic.anchored(r, 8)) for r in top]


def masks(row, top, arms, stats=None, controls=None):
    own = hybrid(top)
    out = {S: list(joint.FIRST), H: own}
    if "recent8" in arms:
        out["recent8"] = [0, *range(row.start - 7, row.start)]
    if "keep-end" in arms:
        out.update(swap(row, own))
    if controls:
        out["rerank"] = hybrid(controls["top"])
        out.update({a: hybrid(r) for a, r in controls["controls"].items()})
    if Q in arms:
        out[Q] = factor.top(Counter(p for cell in own for p in cell[1:]))
    for name in arms:
        if name == "clean" or name in out:
            continue
        op, _, number = name.partition("-")
        if op in ("lead", "vote"):
            width = int(number)
            positions = []
            for lo in range(0, N, width):
                chosen = (
                    own[lo]
                    if op == "lead"
                    else factor.top(Counter(p for cell in own[lo : lo + width] for p in cell[1:]))
                )
                positions.extend([chosen] * width)
        else:
            active = set(map(int, number.split("-"))) if op == "pair" else selected(op, int(number), stats)
            positions = [own[i] if i // BLOCK in active else out[S] for i in ALL]
        out[name] = positions
    return {a: out[a] for a in arms if a != "clean"}
