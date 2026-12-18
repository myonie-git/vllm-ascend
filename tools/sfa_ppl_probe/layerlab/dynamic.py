"""History-only attention ranking followed by frozen-mask SFA experiments."""

import json
import math
import time
from collections import defaultdict
from copy import copy
from itertools import combinations
from random import Random
from statistics import fmean, quantiles

import prepare

from . import dawn, day, joint, ppl
from .policy import DYNAMIC, SCORE_CONTROLS, N
from .runtime import fingerprint, write_json

QUERIES = 64
MAIN = (
    *joint.BASE,
    *(
        joint.Arm(name, mode="c8")
        for name in ("static1", "static8", "hybrid8", "dynamic8", "shuffle8", "random8", "recent8", "dynamic1")
    ),
)
KEY = tuple(a for a in MAIN if a.name in ("static8", "hybrid8", "dynamic8", "shuffle8"))
WIDE = tuple(joint.Arm(name, mode="c8") for name in ("static32", "hybrid32", "random32"))
STAGES = ("main2", "main8", "third", "holdout", "wide")


def population(args):
    main = day.primary(args)
    if args.suite == DYNAMIC[1]:
        rows = []
        for cohort in ("wikitext2_h1792", "agent_h2048", "code_h7936", "pg19_h7936"):
            rows.extend([x for x in main if x.cohort == cohort][:2])
    else:
        seen = {r.key for r in main}
        web = [
            w
            for w in prepare.frozen(args.data, 256, [1792])
            if w["meta"]["cohort"] == "c4_h1792" and w["id"] not in seen
        ]
        extra = []
        for i in range(48):
            record = web[i * len(web) // 48]
            extra.append(ppl.Sample(record["id"] + "-wX", record["prompt_token_ids"], 1792, "c4_h1792"))
        extra.extend(dawn.books(args.data, holdout=True))
        rows = main + extra
    targets = {tuple(r.ids[r.start :]) for r in main}
    if len({r.key for r in rows}) != len(rows) or any(
        tuple(r.ids[r.start :]) in targets for r in rows if r.key.endswith("-wX")
    ):
        raise ValueError("Duplicate ID or repeated held-out target")
    return rows


def samples(args):
    rows = population(args)
    total = 0
    for name, group, arms, repeats, observe in batches(rows, args.suite):
        donors(group)
        n = len(group) * (len(arms) * repeats + int(observe))
        total += n
        print(f"{name}: {len(group)} windows x ({int(observe)} probe + {len(arms)} x {repeats}) = {n}")
    expected = 88 if args.suite == DYNAMIC[1] else 8561
    if total != expected:
        raise ValueError(f"Incomplete dynamic suite: {total} vs {expected}")
    print(f"{args.suite}: {total} requests; only the final {prepare.TARGET} tokens scored")
    return rows


def batches(rows, profile):
    if profile == DYNAMIC[1]:
        yield "smoke", rows, MAIN, 1, True
        return
    main = [r for r in rows if not r.key.endswith("-wX")]
    yield "main2", [r for r in main if r.cohort in day.SHORT], MAIN, 2, True
    yield "main8", [r for r in main if r.cohort in day.LONG], MAIN, 2, True
    yield "third", main, KEY, 1, False
    yield "holdout", [r for r in rows if r.key.endswith("-wX")], KEY, 2, True
    yield "wide", main, WIDE, 1, False


def donors(rows):
    """A deterministic permutation preserving layer, corpus, length and mask frequencies."""
    groups = defaultdict(list)
    for row in rows:
        groups[row.cohort, row.start].append(row.key)
    result = {}
    for keys in groups.values():
        keys.sort()
        offset = len(keys) // 2
        for key, other in zip(keys, keys[offset:] + keys[:offset], strict=True):
            if key.partition("-w")[0] == other.partition("-w")[0]:
                raise ValueError("Shuffle needs distinct source documents")
            result[key] = other
    return result


def anchored(ranking, width):
    return [0, *[p for p in ranking if p != 0][: width - 1]]


def planner_for(rows, bank):
    exchange = donors(rows)

    def plan_for(arm, row, rep):
        plan = joint.plan_for(arm, row, rep)
        if arm.mode != "c8":
            return plan
        name = arm.name
        k = 32 if name.endswith("32") else 8 if name.endswith("8") else 1
        if name.startswith("static"):
            plan["slots"] = list(range(k))
        elif name == "recent8":
            plan["slots"] = [0, *range(row.start - k + 1, row.start)]
        else:
            source = exchange[row.key] if name == "shuffle8" else row.key
            slots = []
            for i, ranking in enumerate(bank[source]["top"]):
                if name.startswith("dynamic"):
                    chosen = ranking[:k]
                elif name.startswith("random"):
                    chosen = [0, *Random(f"diff:{row.key}:{i}").sample(range(1, row.start), k - 1)]
                elif name.startswith(("hybrid", "shuffle")):
                    chosen = anchored(ranking, k)
                else:
                    raise ValueError(f"Unexpected dynamic arm {name}")
                slots.append(sorted(chosen))
            plan.update(slots=[], layer_slots=slots)
        return plan

    return plan_for


def validate(item, history):
    ranks = item["top"]
    if len(ranks) != N or any(len(r) != 32 or len(set(r)) != 32 or min(r) < 0 or max(r) >= history for r in ranks):
        raise ValueError("Expected 32 distinct history positions per layer")
    if item["top_sha"] != fingerprint(ranks):
        raise ValueError("Observation fingerprint mismatch")
    if len(item["mass8"]) != N or not all(0 <= m <= 1.0001 for m in item["mass8"]):
        raise ValueError("Invalid top-eight attention mass")
    if not 0 <= item["replay_max_rel_l2"] <= 0.05:
        raise ValueError("Attention replay differs from native output by more than 5%; check LI and chunk positions")
    if not all(math.isfinite(item[k]) and item[k] >= 0 for k in ("elapsed", "seconds")):
        raise ValueError("Missing or invalid observation timing")


def observe(row, model, args, run, *, controls=False):
    """A history-only request: not even the first label is sent to the scorer."""
    plan = joint.plan_for(joint.Arm("rank-history", positions=None, mode="observe"), row, 1)
    plan.update(n=row.start, queries=QUERIES, tp=args.tp, observation_id=time.time_ns())
    if controls:
        plan["controls"] = True
    write_json(run / "active.json", plan)
    request = dict(model=model, prompt=row.ids[: row.start], max_tokens=1, temperature=0, stream=False)
    start = time.monotonic()
    result = ppl.fetch(args.port, "completions", request, args.timeout)
    if result["usage"]["prompt_tokens"] != row.start:
        raise ValueError("History changed during importance scoring")
    ranks = []
    joint.check_receipts(run, plan, args.tp, observations=ranks)
    if len({r["top_sha"] for r in ranks}) != 1:
        raise ValueError("TP ranks disagree on frozen positions")
    if controls and len({r["controls_sha"] for r in ranks}) != 1:
        raise ValueError("TP ranks disagree on scoring controls")
    item = ranks[0]
    item.update(
        seconds=max(r["seconds"] for r in ranks),
        elapsed=time.monotonic() - start,
        replay_max_rel_l2=max(r["replay_max_rel_l2"] for r in ranks),
    )
    return item


def read_ranking(path, history, identity):
    item = json.loads(path.read_text())
    if item["identity"] != identity:
        raise ValueError(f"Changed history: {path.stem}")
    validate(item, history)
    return item


def collect_bank(rows, folder, model, args, run, bank, *, allow_probe, controls=False):
    folder.mkdir(exist_ok=True)
    for i, row in enumerate(rows, 1):
        if row.key in bank:
            continue
        path = folder / (row.key + ".json")
        signature = (row.ids[: row.start], QUERIES, args.tp)
        identity = fingerprint((*signature, SCORE_CONTROLS) if controls else signature)
        if path.exists():
            item = read_ranking(path, row.start, identity)
        else:
            if not allow_probe:
                raise ValueError(f"Missing frozen mask for {row.key}")
            if time.time() >= args.split_until:
                print(f"Soft stop before observation {i}/{len(rows)}", flush=True)
                return False
            item = observe(row, model, args, run, controls=True) if controls else observe(row, model, args, run)
            item["identity"] = identity
            validate(item, row.start)
        if controls:
            if set(item["controls"]) != set(SCORE_CONTROLS) or item["controls_sha"] != fingerprint(item["controls"]):
                raise ValueError("Incomplete or changed control rankings")
            for ranks in item["controls"].values():
                validate(dict(item, top=ranks, top_sha=fingerprint(ranks)), row.start)
        if not path.exists():
            write_json(path, item)
            if i == 1 or i % 10 == 0:
                print(
                    f"Ranked {i}/{len(rows)}: {item['elapsed']:.2f}s, max replay error {item['replay_max_rel_l2']:.4g}",
                    flush=True,
                )
        bank[row.key] = item
    return True


def selection_stats(rows, bank):
    """Summaries only. Exclude within-book / within-repository pairs from inter-request overlap."""

    def jaccard(a, b):
        return len(a & b) / len(a | b)

    cohorts = defaultdict(list)
    for row in rows:
        cohorts[row.cohort].append(row.key)
    for cohort, keys in cohorts.items():
        pairs = [(a, b) for a, b in combinations(keys, 2) if a.partition("-w")[0] != b.partition("-w")[0]]
        prev = {}
        for layer in range(N):
            heads = {k: set(bank[k]["top"][layer][:8]) for k in keys}
            yield dict(
                corpus=cohort,
                layer=layer,
                windows=len(keys),
                pos0_top1=fmean(bank[k]["top"][layer][0] == 0 for k in keys),
                pos0_top8=fmean(0 in s for s in heads.values()),
                static8_overlap=fmean(len(s.intersection(joint.FIRST)) / 8 for s in heads.values()),
                mass8=fmean(bank[k]["mass8"][layer] for k in keys),
                inter_jaccard=fmean(jaccard(heads[a], heads[b]) for a, b in pairs) if pairs else None,
                adjacent_jaccard=fmean(jaccard(heads[k], prev[k]) for k in keys) if prev else None,
            )
            prev = heads


def timings(rows, bank):
    groups = defaultdict(list)
    for row in rows:
        groups[row.cohort].append(bank[row.key])
    for corpus, items in groups.items():
        yield dict(
            corpus=corpus,
            windows=len(items),
            mean_probe_s=fmean(x["elapsed"] for x in items),
            mean_max_worker_s=fmean(x["seconds"] for x in items),
            max_replay_rel_l2=max(x["replay_max_rel_l2"] for x in items),
        )


def tails(records):
    """Average repeats for each window before comparing upper quantiles."""
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for rec in records:
        scores[rec["corpus"]][rec["arm"]][rec["id"]].append(float(rec["nll"]))
    for corpus, arms in scores.items():
        for ref in ("clean", "static8", "static32"):
            if ref not in arms:
                continue
            for name, values in arms.items():
                if name == ref:
                    continue
                d = [fmean(values[k]) - fmean(arms[ref][k]) for k in values]
                cuts = quantiles(d, n=100, method="inclusive")
                yield dict(
                    corpus=corpus,
                    arm=name,
                    reference=ref,
                    windows=len(d),
                    mean_delta=fmean(d),
                    p95=cuts[94],
                    p99=cuts[98],
                    worst=max(d),
                    wins=sum(v < 0 for v in d),
                    over_005=sum(v > 0.05 for v in d),
                )


def forecast(rows, bank, records):
    """Rough estimates by length class. Extra-wide masks use the measured 8-slot cost."""
    main = full = 0.0
    for long, count, extra in ((False, 236, 48), (True, 45, 29)):
        gather = fmean(bank[r.key]["elapsed"] for r in rows if (r.start > 2048) == long)
        samples = [r for r in records if (int(r["n"]) > 2304) == long]
        score = fmean(float(r["request_s"]) for r in samples)
        key = fmean(float(r["request_s"]) for r in samples if r["arm"] in {a.name for a in KEY})
        main += count * (gather + 20 * score)
        full += count * (gather + 20 * score + 4 * key + 3 * score) + extra * (gather + 8 * key)
    print(
        f"Smoke projection: P0 {main / 3600:.2f} h, full {full / 3600:.2f} h excluding model launch and reports.",
        flush=True,
    )


def measure(profile, folder, model, rows, args, run):
    bank, repeated = {}, []
    for name, group, arms, repeats, gather in batches(rows, profile):
        root = folder.parent / name
        root.mkdir(exist_ok=True)
        if not collect_bank(group, folder / "rankings", model, args, run, bank, allow_probe=gather):
            return False
        if gather:
            ppl.export(root / "selection.csv", list(selection_stats(group, bank)))
            ppl.export(root / "timing.csv", list(timings(group, bank)))
        stage_args = copy(args)
        stage_args.repeats = repeats
        records = joint.run_stage(
            root,
            name,
            model,
            group,
            stage_args,
            run,
            arms,
            planner=planner_for(group, bank),
            first_rep=3 if name == "third" else 1,
        )
        if records is None:
            return False
        ppl.export(root / "tails.csv", list(tails(records)))
        if name == "smoke":
            forecast(group, bank, records)
        if name in ("main2", "main8", "third"):
            repeated.extend(r for r in records if r["arm"] in {a.name for a in KEY})
        if name == "third":
            combined = folder.parent / "paired3"
            combined.mkdir(exist_ok=True)
            joint.paired(combined, repeated, "paired3", cluster=True)
            ppl.export(combined / "tails.csv", list(tails(repeated)))
        print(f"Stage {name} complete. Soft stop in {(args.split_until - time.time()) / 60:.1f} minutes.", flush=True)
    return True
