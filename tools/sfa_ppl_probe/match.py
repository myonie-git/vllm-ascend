#!/usr/bin/env python3
"""Compare two corpora at matched difficulty. Print only aggregate results."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def scores(root):
    # The old review export already includes the c8-r1 baseline for every row.
    result = defaultdict(dict)
    if root.is_file():
        with root.open() as stream:
            for row in csv.DictReader(stream):
                if row["corpus"] in ("wikitext2", "c4"):
                    sample = result[row["corpus"], row["id"]]
                    sample["c8"] = float(row["c8_nll"])
                    if row["tag"] in ("c8-r2", "c4li8"):
                        sample[row["tag"]] = float(row["target_nll"])
    elif (root / "by_doc.csv").exists():
        with (root / "by_doc.csv").open() as stream:
            for row in csv.DictReader(stream):
                name = {("c8", "1"): "c8", ("c8", "2"): "c8-r2", ("real", "1"): "c4li8"}.get(
                    (row["profile"], row["rep"])
                )
                if name and row["corpus"] in ("wikitext2", "c4"):
                    result[row["corpus"], row["id"]][name] = float(row["nll"])
    else:
        for name in ("c8", "c8-r2", "c4li8"):
            with (root / name / "ppl/results.jsonl").open() as stream:
                for line in stream:
                    row = json.loads(line)
                    key = row["id"]
                    if row["status"] == "ok" and key.startswith(("ppl-wikitext2-", "ppl-c4-")):
                        if row["scored"] != 2047:
                            raise ValueError("Need 2047 scored targets per sample")
                        result[key.split("-")[1], key][name] = float(row["mean_nll"])
    if not result or any(set(x) != {"c8", "c8-r2", "c4li8"} for x in result.values()):
        raise ValueError("Need matched c8, c8-r2 and c4li8 results")
    return result


def compare(data, radius):
    wiki = sorted(k for k in data if k[0] == "wikitext2")
    web = sorted(k for k in data if k[0] == "c4")
    edges = sorted((abs(data[i]["c8-r2"] - data[j]["c8-r2"]), i, j) for i in wiki for j in web)
    used = set()
    pairs = []
    for distance, i, j in edges:
        if distance > radius:
            break
        if i not in used and j not in used:
            used.update((i, j))
            pairs.append((data[i], data[j]))
    if not pairs:
        raise ValueError("No eligible pairs")

    def delta(row):
        return row["c4li8"] - row["c8"]

    worse = sum(delta(i) > delta(j) for i, j in pairs)
    print(f"caliper={radius}, wiki has larger delta NLL in {worse}/{len(pairs)} pairs")
    for group, rows in zip(("wikitext2", "c4-web"), zip(*pairs)):
        start, end = (math.exp(fmean(row[t] for row in rows)) for t in ("c8", "c4li8"))
        print(f"{group}: PPL {start:.4f} -> {end:.4f}, ratio={end / start:.4f}, delta={fmean(map(delta, rows)):.4f}")
    return worse, len(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Legacy runs directory, ppl_by_doc.csv or a paired probe root")
    data = scores(parser.parse_args().results)
    for radius in (0.005, 0.01, 0.02):
        compare(data, radius)
