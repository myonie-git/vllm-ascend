"""Layer × position experiments: one eager service, request-scoped interventions."""

import csv
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from random import Random
from statistics import fmean
from types import MappingProxyType

from . import ppl, probe
from .policy import ALL, D_LAYERS, N
from .runtime import fingerprint, write_json

CORE = ALL[10:13]
FIRST = tuple(range(8))
BUDGETS = (1, 2, 4, 16, 32)


@dataclass(frozen=True)
class Arm:
    name: str
    layers: tuple = ALL
    positions: tuple | slice | None = FIRST  # None = all positions
    mode: str = "bf16"  # reverse: quantize only the indicated cells


BASE = (Arm("clean", positions=None), Arm("fake", layers=()))
KEY = (Arm("all-first8"), Arm("core-first8", CORE), Arm("band-first8", ALL[9:26]))
CONTROLS = (Arm("core-random8", CORE, (), "random"), Arm("core-next8", CORE, tuple(range(8, 16))))
C8 = (Arm("core-c8-first8", CORE, FIRST, "c8"), Arm("all-c8-first8", mode="c8"))
WIKI = (
    *BASE,
    *KEY,
    Arm("d-first8", D_LAYERS),
    Arm("l10-first8", (10,)),
    Arm("core-full", CORE, None),
    *CONTROLS,
    Arm("all-random8", ALL, (), "random"),
    Arm("only-core-first8", CORE, FIRST, "reverse"),
    Arm("only-all-first8", mode="reverse"),
    *C8,
    Arm("band-c8-first8", ALL[9:26], FIRST, "c8"),
)
SCAN = (
    *BASE,
    *KEY[:2],
    *(
        Arm(f"{tag}-first{k}", layers, tuple(range(k)))
        for k in BUDGETS
        for tag, layers in (("core", CORE), ("all", ALL))
    ),
    *(Arm(f"{tag}-pos{i}", layers, (i,)) for i in FIRST for tag, layers in (("all", ALL), ("core", CORE))),
)
CROSS = (*BASE, *KEY, *C8, CONTROLS[0])
PATHS = (
    *BASE[:1],
    Arm("repeat", positions=None),
    *(Arm(f"l{i}-{mode}", (i,), FIRST, mode) for i in (10, 11) for mode in ("reverse", "k", "v", "kv")),
)
SMOKE = (*BASE, *KEY[:2], CONTROLS[0], C8[0], Arm("only-core-first8", CORE, FIRST, "reverse"))
ARMS = MappingProxyType(
    {"joint-wiki": WIKI, "joint-scan": SCAN, "joint-cross": CROSS, "joint-kv": PATHS, "joint-smoke": SMOKE}
)


def samples(path, suite):
    if suite in ("joint-wiki", "joint-scan", "joint-smoke"):
        return ppl.select(path, "quick" if suite == "joint-smoke" else "wiki")
    import prepare

    count, lengths = (24, (768,)) if suite == "joint-kv" else (48, (768, 128, 1792))
    windows = list(prepare.frozen(path, count, lengths))
    half = len(windows) // 2
    return [
        ppl.Sample(x["id"], x["prompt_token_ids"], x["meta"]["score_from"], x["meta"]["cohort"])
        for pair in zip(windows[:half], windows[half:], strict=True)
        for x in pair
    ]


def plan_for(arm, sample, rep):
    n = len(sample.ids)
    slots = range(n)[arm.positions] if isinstance(arm.positions, slice) else arm.positions
    if arm.mode == "random":
        # Match budgets within the history for fixed targets, or the full 2048 positions for Wiki.
        pool = sample.start if sample.cohort else n
        slots = sorted(Random(f"joint:{rep}:{sample.key}").sample(range(pool), len(FIRST)))
    elif arm.mode in ("turn", "user", "assistant", "recent"):
        slots = history_slots(sample, arm.mode)
    return dict(
        id=sample.key,
        rep=rep,
        arm=arm.name,
        n=n,
        mode=arm.mode,
        layers=list(arm.layers),
        slots=list(slots) if slots is not None else None,
    )


def history_slots(sample, kind):
    """Budget of eight, never selecting target tokens. No implicit fallback to random."""
    k = len(FIRST)
    if kind == "recent":
        return list(range(sample.start - k, sample.start))
    spans = sample.spans or ()
    if kind == "turn":
        # One head per visible message, newest first; fill short histories round-robin.
        slots = []
        for offset in range(k):
            slots.extend(lo + offset for _, lo, hi in reversed(spans) if lo + offset < hi)
            if len(slots) >= k:
                break
    else:
        slots = [p for role, lo, hi in reversed(spans) if role == kind for p in range(hi - 1, lo - 1, -1)]
    if len(slots) < k:
        raise ValueError(f"Too few {kind} positions: {sample.key}")
    return sorted(slots[:k])


def cells(plan):
    if "layer_slots" in plan:
        return sum(map(len, plan["layer_slots"]))
    return len(plan["layers"]) * (plan["n"] if plan["slots"] is None else len(plan["slots"]))


def check_receipts(root, plan, tp, *, observations=None):
    errors = []
    expected_cuts = {}
    for rank, receipt in probe.receipts(root, plan, tp):
        start = touched = 0
        slots = plan["slots"]
        for chunk in receipt["chunks"]:
            end = start + chunk["count"]
            if "layer_slots" in plan:
                if (start, end) not in expected_cuts:
                    hits = [[p for p in row if start <= p < end] for row in plan["layer_slots"]]
                    expected_cuts[start, end] = (
                        fingerprint(hits),
                        sum(map(len, hits)),
                        [i for i, h in enumerate(hits) if h],
                    )
                if (
                    end <= start
                    or (chunk["hits_sha"], chunk["selected"], chunk["touched"]) != expected_cuts[start, end]
                ):
                    raise RuntimeError(f"Incorrect layer-specific mask on rank {rank} at {start}")
                touched += chunk["selected"]
                start = end
                continue
            expected = chunk["count"] if slots is None else sum(start <= x < end for x in slots)
            if (
                end <= start
                or chunk["selected"] != expected
                or chunk["touched"] != (plan["layers"] if expected else [])
            ):
                raise RuntimeError(f"Wrong joint mask at rank {rank}, chunk starting at {start}")
            touched += expected * len(chunk["touched"])
            start = end
        if start != plan["n"] or touched != cells(plan):
            raise RuntimeError(f"Incomplete joint coverage on rank {rank}")
        if observations is not None:
            observations.append(receipt["observation"])
        if plan["mode"] in ("k", "v", "kv"):
            error = float(receipt["replay_error"])
            if not math.isfinite(error):
                raise RuntimeError(f"Non-finite attention replay on rank {rank}")
            errors.append(error)
    return max(errors) if errors else None


def score(sample, plan, model, args, session):
    start = time.monotonic()
    write_json(session / "active.json", plan)
    payload = dict(model=model, prompt=sample.ids, max_tokens=1, temperature=0, prompt_logprobs=1, stream=False)
    answer = ppl.fetch(args.port, "completions", payload, args.timeout)
    lp = ppl.parse(sample.ids, answer, sample.start)["lp"]
    error = check_receipts(session, plan, args.tp)
    return dict(
        corpus=sample.cohort or "wikitext2",
        id=sample.key,
        arm=plan["arm"],
        rep=plan["rep"],
        n=plan["n"],
        mode=plan["mode"],
        scored=len(lp),
        nll=-fmean(lp),
        tail256=-fmean(lp[-256:]),
        selected_cells=cells(plan),
        replay_max_rel_l2=error,
        request_s=time.monotonic() - start,
    )


def report(root, records, references=()):
    """Only publish complete passes; compare paired arms with the same background and target."""
    if not records:
        return
    groups = defaultdict(list)
    for row in records:
        groups[row["corpus"], row["rep"], row["arm"]].append(row)
    # Borrowed baselines only set the denominator; never count them as new requests.
    baselines = defaultdict(list)
    for row in references:
        baselines[row["corpus"], row["rep"], row["arm"]].append(row)
    means = {key: fmean(r["nll"] for r in rows) for key, rows in (baselines | groups).items()}
    summary = []
    for (corpus, rep, name), group in groups.items():
        ref = means.get((corpus, rep, "clean"))
        fake = means.get((corpus, rep, "fake"))
        gap = fake is not None and ref is not None and fake > ref
        nll = means[corpus, rep, name]
        mode = group[0]["mode"]
        n, count = group[0]["n"], group[0]["selected_cells"]
        reverse = mode in ("reverse", "k", "v", "kv")
        summary.append(
            dict(
                corpus=corpus,
                arm=name,
                rep=rep,
                docs=len(group),
                scored=sum(r["scored"] for r in group),
                nll=nll,
                ppl=math.exp(nll),
                tail256=fmean(r["tail256"] for r in group),
                excess_vs_clean=nll - ref if ref is not None else None,
                gain_vs_fake=fake - nll if fake is not None and not reverse else None,
                gap_closed_pct=100 * (fake - nll) / (fake - ref) if gap and not reverse else None,
                gap_lost_pct=100 * (nll - ref) / (fake - ref) if gap and reverse else None,
                mode=mode,
                selected_cells=count,
                selected_pct=100 * count / (N * n),
            )
        )
    ppl.export(root / "by_doc.csv", records)
    ppl.export(root / "summary.csv", summary)


def paired(root, records, suite, *, cluster=False):
    from review_mech import contrast

    data = defaultdict(lambda: defaultdict(dict))
    for row in records:
        for metric in ("nll", "tail256"):
            # Repeated windows from the same book/repository form one bootstrap unit.
            key = row["id"], row["rep"]
            if cluster:
                key = row["id"].partition("-w")[0], key
            data[row["corpus"], metric][row["arm"]][key] = float(row[metric])
    comparisons = []
    for (corpus, metric), values in data.items():
        for arm in values:
            refs = ["clean", "fake"]
            if arm.startswith(("core-", "all-", "band-")):
                refs.append(arm.partition("-")[0] + "-first8")
            if suite == "joint-kv":
                refs.extend(["repeat", arm.partition("-")[0] + "-reverse"])
            if "static8" in values or "static32" in values:
                refs.extend(["static8", "hybrid8", "static32", "hybrid32", "static1"])
            for ref in refs:
                if ref == arm or ref not in values or values[arm].keys() != values[ref].keys():
                    continue
                comparisons.append(contrast(suite, corpus, metric, values, f"{arm} minus {ref}", (arm,), (ref,)))
    if comparisons:
        ppl.export(root / "contrasts.csv", comparisons)


def score_once(path, sample, plan, model, args, run):
    """Only skip a request if both the frozen input and the actual precision mask agree."""
    identity = fingerprint((sample.manifest(), plan))
    if path.exists():
        item = json.loads(path.read_text())
        if item["identity"] != identity:
            raise ValueError(f"Joint plan or input changed: {path}")
        return item["score"]
    if args.split_until is not None and time.time() >= args.split_until:
        return None
    row = score(sample, plan, model, args, run)
    write_json(path, dict(identity=identity, score=row))
    return row


def measure(
    profile, folder, model, rows, args, run, *, arms=None, cluster=False, references=(), planner=plan_for, first_rep=1
):
    records = []
    for arm in ARMS[profile] if arms is None else arms:
        for rep in range(first_rep, first_rep + args.repeats):
            dest = folder / arm.name / f"rep-{rep}"
            dest.mkdir(parents=True, exist_ok=True)
            batch = []
            for index, sample in enumerate(rows, 1):
                path = dest / (sample.key + ".json")
                plan = planner(arm, sample, rep)
                row = score_once(path, sample, plan, model, args, run)
                if row is None:
                    print(f"Soft stop before {profile}/{arm.name}/{rep}/{sample.key}", flush=True)
                    if records:
                        paired(folder.parent, [*references, *records], profile, cluster=cluster)
                    return False
                if index == 1 or index % 20 == 0:
                    print(f"{profile}/{arm.name} rep {rep}: {index}/{len(rows)}", flush=True)
                batch.append(row)
            records.extend(batch)
            report(folder.parent, records, references)
            print(f"Complete: {profile}/{arm.name} rep {rep}, see summary.csv", flush=True)
    paired(folder.parent, [*references, *records], profile, cluster=cluster)
    return True


def run_stage(root, name, model, rows, args, run, arms, references=(), *, planner=plan_for, first_rep=1):
    """Resume one stage of a single-service queue. Only return complete, paired rows."""
    expected = len(arms) * len(rows) * args.repeats
    marker = root / "done.json"
    if not marker.exists():
        print(f"Starting {name} ({expected} requests)", flush=True)
        if not measure(
            name,
            root / "scores",
            model,
            rows,
            args,
            run,
            arms=arms,
            cluster=True,
            references=references,
            planner=planner,
            first_rep=first_rep,
        ):
            return None
        write_json(marker, {"requests": expected})
    with (root / "by_doc.csv").open() as f:
        results = list(csv.DictReader(f))
    if len(results) != expected or json.loads(marker.read_text())["requests"] != expected:
        raise ValueError(f"Incomplete results for {name}")
    return results
