"""Read-only, terminal-width aggregate views. No inputs, IDs, masks or paths."""

import argparse
import csv
import json
from pathlib import Path

from layerlab.policy import WEEKEND
from layerlab.weekend_plan import H, S


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def status(root):
    protocol = json.loads((root / "protocol.json").read_text())
    if protocol["suite"] != WEEKEND:
        raise ValueError("Expected joint-weekend root")
    stages = protocol["weekend_audit"]["queue"]
    complete = []
    total = 0
    partial = []
    for name, plan in stages.items():
        run = root / name
        marker = run / "done.json"
        if marker.exists():
            data = json.loads(marker.read_text())
            if data["requests"] + data["probes"] != plan["count"]:
                raise ValueError(f"Invalid stage marker: {name}")
            total += plan["count"]
            complete.append(name)
        elif run.exists():
            saved = sum(1 for _ in run.glob("scores/*/*/*.json")) + sum(1 for _ in run.glob("rankings/*.json"))
            total += saved
            partial.append(f"{name} {saved}/{plan['count']}")
    print(
        f"Joint-Weekend | saved {total}/{sum(s['count'] for s in stages.values())} | "
        f"stages {len(complete)}/{len(stages)} | clean exit: {(root / WEEKEND / 'done.json').is_file()}"
    )
    print(
        "Done:",
        ", ".join(s for s in complete if not s.startswith("pairs-")),
        "| pair batches:",
        sum(s.startswith("pairs-") for s in complete),
    )
    pending = [s for s in stages if not (root / s).exists()]
    print("Incomplete:", ", ".join(partial) or "-", "| next:", pending[0] if pending else "-")
    return complete


def comparisons(root, name, labels, macro):
    items = table(root / name / "contrasts.csv")
    tails = {(r["corpus"], r["arm"]): r for r in table(root / name / "tails.csv")}
    for item in items:
        c, label = item["corpus"], item["contrast"]
        if (c == "macro") != macro or label not in labels:
            continue
        arm, _, ref = label.partition(" minus ")
        extra = ""
        if not macro and ref == H:
            row = tails[c, arm]
            extra = (
                f" bad={row['bad']}/{row['windows']} H={tails[c, H]['bad']} new={row['new_vs_H']} pass={row['screen']}"
            )
        label = label.replace(" minus ", "-").replace(H, "H").replace("template-layer", "L")
        mean, lo, hi = (float(item[k]) for k in ("mean", "lo95", "hi95"))
        print(f"{name:8} {c:16} {label:22} {mean:+.5f} [{lo:+.5f},{hi:+.5f}]{extra}")


def show(root, page):
    done = status(root)
    print("Prefill NLL (nats/token) | H=78 layers | paired difference [95% CI] | negative favors left")
    if page == "layers":
        if "scan" in done:
            rows = table(root / "scan" / "discovery.csv")
            for fold in ("-1", "0", "1", "2", "3"):
                selected = {
                    k: [int(r["group"]) for r in rows if r["held_out"] == fold and r[k] == "True"]
                    for k in ("single6", "both6")
                }
                print(f"held out {fold:>2} | single {selected['single6']} | both {selected['both6']}")
        if "allocate" in done:
            comparisons(
                root,
                "allocate",
                [f"{a}-{n} minus {H}" for n in (3, 6, 9) for a in ("both", "single", "random", "even")],
                True,
            )
        if "share" in done:
            comparisons(root, "share", [f"{a}-{n} minus {H}" for n in (2, 6, 13) for a in ("lead", "vote")], True)
        return
    if page == "mechanism":
        if "core" in done:
            comparisons(root, "core", ["interaction"], False)
        if "swap" in done:
            comparisons(
                root,
                "swap",
                ["interaction", *[f"{a} minus {H}" for a in ("keep-end", "keep-far", "recent8", "match-count")]],
                True,
            )
        if "control" in done:
            comparisons(
                root,
                "control",
                [f"rerank minus {H}", "cap8 minus rerank", "sum64 minus rerank", "no-self minus rerank"],
                True,
            )
        batches = [s for s in done if s.startswith("pairs-")]
        if batches:
            last = root / batches[-1]
            pairs = table(last / "interactions.csv")
            print("78 pairs | BH q<0.05:", sum(float(r["q"]) < 0.05 for r in pairs) if len(batches) == 8 else "pending")
            for r in sorted(pairs, key=lambda x: float(x["interaction"]))[:4]:
                even = f"{float(r['even']):+.5f}" if r["even"] else "-"
                q = f"{float(r['q']):.5g}" if r["q"] else "-"
                print(
                    f"groups {r['i']},{r['j']} | I={float(r['interaction']):+.5f} | "
                    f"odd={float(r['odd']):+.5f} even={even} q={q}"
                )
            if len(batches) >= 2:
                for r in table(last / "regret.csv"):
                    print(
                        f"test {r['test_fold']} {r['method']:7} groups {r['i']},{r['j']} "
                        f"regret={float(r['regret']):.5f}"
                    )
        return
    for name in ("allocate", "validate", "fresh"):
        if name in done:
            comparisons(root, name, [f"both-6 minus {H}", "both-6 minus single-6"], False)
    if "allocate" in done:
        comparisons(root, "allocate", [f"{S} minus {H}", f"both-6 minus {H}", "both-6 minus single-6"], True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--page", choices=("main", "layers", "mechanism"), default="main")
    args = parser.parse_args()
    show(args.out, args.page)
