#!/usr/bin/env python3
"""Offline, paired token diagnostics. Read original runs; export aggregates only."""

import argparse
import math
import os
from array import array
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import correlation, fmean

from layerlab import ppl

BINS = (0.1, 0.5, 0.9, 0.99)
FRACTIONS = (1, 5, 10)
BLOCK = 128


@dataclass
class Stats:
    count: int = 0
    delta: float = 0.0
    positive: float = 0.0
    ranked: int = 0
    correct: int = 0
    lost: int = 0
    gained: int = 0
    disagree: int = 0

    def add(self, delta, a, b, different):
        self.count += 1
        self.delta += delta
        self.positive += max(0, delta)
        self.disagree += different
        if a and b:
            self.ranked += 1
            self.correct += a == 1
            self.lost += a == 1 and b != 1
            self.gained += b == 1 and a != 1

    def summary(self):
        return dict(
            tokens=self.count,
            mean_delta_nll=self.delta / self.count,
            sum_delta_nll=self.delta,
            positive_sum=self.positive,
            ranked=self.ranked,
            baseline_correct=self.correct,
            correct_to_wrong=self.lost,
            wrong_to_correct=self.gained,
            lost_given_correct_pct=100 * self.lost / self.correct if self.correct else None,
            top1_agreement_pct=100 * (1 - self.disagree / self.count),
        )


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    out = array("d", [0]) * len(order)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[i]] == values[order[j]]:
            j += 1
        for k in range(i, j):
            out[order[k]] = (i + j - 1) / 2
        i = j
    return out


def correlations(x, y):
    if len(x) < 2 or min(x) == max(x) or min(y) == max(y):
        return dict(pearson=None, spearman=None)
    return dict(pearson=correlation(x, y), spearman=correlation(ranks(x), ranks(y)))


def overlap(x, y):
    # Rank the most damaged positions by signed increase, not absolute change.
    orders = [sorted(range(len(a)), key=a.__getitem__, reverse=True) for a in (x, y)]
    for p in FRACTIONS:
        k = math.ceil(len(x) * p / 100)
        # A massive tie at the cutoff would measure ordering by position.
        tied = k < len(x) and any(a[ix[k - 1]] == a[ix[k]] for a, ix in zip((x, y), orders))
        shared = len(set(orders[0][:k]).intersection(orders[1][:k]))
        yield f"top{p}_overlap_pct", 100 * shared / k if not tied else None


def chunks(row, original, other, bands, positions, deltas):
    first = row.get("score_from", 1)
    streak = longest = 0
    start = len(deltas)
    for offset, (before, after) in enumerate(zip(original["lp"], other["lp"])):
        delta = before - after
        deltas.append(delta)
        args = (
            delta,
            original["rank"][offset],
            other["rank"][offset],
            original["top1"][offset] != other["top1"][offset],
        )
        bands[bisect_right(BINS, math.exp(before))].add(*args)
        positions[(first + offset) // BLOCK].add(*args)
        streak = streak + 1 if delta > 0 else 0
        longest = max(longest, streak)
    return fmean(deltas[start:]), longest


def concentration(delta):
    pos = sorted((v for v in delta if v > 0), reverse=True)
    total = math.fsum(pos)
    return {
        f"top{p}_share_pct": 100 * math.fsum(pos[: math.ceil(len(delta) * p / 100)]) / total if total else None
        for p in FRACTIONS
    }


def analyze(root, dest, base="bf16", left="fake", right="real"):
    protocol, profiles = ppl.completed(root)
    if len({base, left, right}) != 3 or not {base, left, right}.issubset(profiles):
        raise ValueError(f"Need three distinct completed profiles: {base}, {left}, {right}. Found {profiles}")
    groups = defaultdict(list)
    for row in protocol["samples"]:
        groups[ppl.cohort(row)].append(row)
    output = defaultdict(list)
    for group, rows in groups.items():
        for rep in range(1, protocol["repeats"] + 1):
            meta = dict(corpus=group, rep=rep, base=base)
            delta = {p: array("d") for p in (left, right)}
            docs = defaultdict(list)
            runs = defaultdict(list)
            bands = {p: defaultdict(Stats) for p in delta}
            positions = {p: defaultdict(Stats) for p in delta}
            for row in rows:
                original = ppl.read_sample(root, row, base, rep)
                for p in delta:
                    other = ppl.read_sample(root, row, p, rep)
                    mean, longest = chunks(row, original, other, bands[p], positions[p], delta[p])
                    docs[p].append(mean)
                    runs[p].append(longest)
            for p, values in delta.items():
                output["concentration"].append(
                    dict(
                        **meta,
                        profile=p,
                        tokens=len(values),
                        mean_delta_nll=fmean(values),
                        positive_tokens=sum(v > 0 for v in values),
                        max_positive_run=max(runs[p]),
                        mean_doc_max_run=fmean(runs[p]),
                        **concentration(values),
                    )
                )
                for i, stat in sorted(bands[p].items()):
                    output["confidence"].append(
                        dict(**meta, profile=p, lower=(0, *BINS)[i], upper=(*BINS, 1)[i], **stat.summary())
                    )
                for i, stat in sorted(positions[p].items()):
                    output["position"].append(
                        dict(**meta, profile=p, first=i * BLOCK, last=(i + 1) * BLOCK - 1, **stat.summary())
                    )
            for unit, data in (("token", delta), ("sample", docs)):
                x, y = data[left], data[right]
                rec = dict(
                    **meta, left=left, right=right, unit=unit, n=len(x), **correlations(x, y), **dict(overlap(x, y))
                )
                output["agreement"].append(rec)
                print(group, rep, unit, "Spearman", rec["spearman"], "top5 overlap %", rec["top5_overlap_pct"])
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in output.items():
        ppl.export(dest / (name + ".csv"), rows)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Existing results root, containing protocol.json")
    parser.add_argument("--dest", type=Path, required=True, help="Aggregate CSV directory")
    parser.add_argument("--profiles", nargs=3, default=("bf16", "fake", "real"), metavar=("BASE", "LEFT", "RIGHT"))
    args = parser.parse_args()
    analyze(args.out, args.dest, *args.profiles)
