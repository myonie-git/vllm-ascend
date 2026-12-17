"""Position-zero tests with matched endpoints, factorial perturbations and one eager service."""

from collections import Counter, defaultdict
from copy import copy
from types import MappingProxyType

import prepare

from . import dawn, joint, ppl
from .policy import DAY

FIRST1 = joint.Arm("all-first1", positions=(0,))
C8_FIRST1 = joint.Arm("all-c8-first1", positions=(0,), mode="c8")
MAIN = (*joint.BASE, FIRST1, joint.KEY[0], C8_FIRST1, joint.C8[1])
REVERSE = tuple(joint.Arm(f"only-pos{i}", positions=(i,), mode="reverse") for i in (0, 1))
INTERACTION = (
    joint.BASE[0],
    *(
        joint.Arm(f"{name}-{scope}", layers, positions, "reverse")
        for scope, positions in (("full", None), ("skip0", slice(1, None)))
        for name, layers in (("l10", (10,)), ("l11", (11,)), ("both", (10, 11)))
    ),
)
PREFIX = (*joint.BASE, C8_FIRST1)
CUTS = (512, 768)
STAGES = ("day2", "day8", "reverse", "interaction", "shift32")
SHORT = MappingProxyType({"wikitext2_h1792": 48, "c4_h1792": 48, "pg19_h1792": 52, "code_h1792": 64, "agent_h2048": 24})
LONG = MappingProxyType({"pg19_h7936": 13, "code_h7936": 16, "agent_h8192": 16})


def variants(history, donor):
    """Delete at original coordinates. The two insertion orders have identical token multisets."""
    yield "original", history
    for cut in CUTS:
        tail = history[cut + len(donor) :]
        yield f"front{cut}", donor + history[:cut] + tail
        yield f"after8_{cut}", history[:8] + donor + history[8:cut] + tail
        yield f"replace{cut}", history[:cut] + donor + tail


def paired_subset(rows):
    # Every second ID in the two 48-sample cohorts is exactly yesterday's 24-sample draw.
    wiki = [r for r in rows if r.cohort == "wikitext2_h1792"][::2]
    web = [r for r in rows if r.cohort == "c4_h1792"][::2]
    return zip(wiki, web, strict=True)


def shift_samples(rows):
    for i, (wiki, web) in enumerate(paired_subset(rows)):
        for tag, history in variants(wiki.ids[: wiki.start], web.ids[256:288]):
            cohort = "shift_" + tag
            yield ppl.Sample(f"{cohort}-d{i:03}", history + wiki.ids[wiki.start :], wiki.start, cohort)


def batches(rows):
    short = [r for r in rows if r.cohort in SHORT]
    yield "day2", short, MAIN, 2
    yield "day8", [r for r in rows if r.cohort in LONG], MAIN, 1
    yield "reverse", short, REVERSE, 1
    yield "interaction", [r for pair in paired_subset(short) for r in pair], INTERACTION, 2
    yield "shift32", [r for r in rows if r.cohort.startswith("shift_")], PREFIX, 1


def primary(args):
    rows = [
        ppl.Sample(x["id"], x["prompt_token_ids"], x["meta"]["score_from"], x["meta"]["cohort"])
        for x in prepare.frozen(args.data, 48, [1792])
    ]
    rows.extend(r for r in dawn.books(args.data) if r.cohort in SHORT or (r.cohort in LONG and r.key.endswith("-w0")))
    rows.extend(r for r in dawn.agents(args.agent_data) if r.cohort in SHORT or r.cohort in LONG)
    counts = Counter(r.cohort for r in rows)
    if counts != SHORT | LONG:
        raise ValueError(f"Expected the full public corpus and previous 24/16 agent samples; got {dict(counts)}")
    return rows


def samples(args):
    rows = primary(args)
    rows.extend(list(shift_samples(rows)))
    total = 0
    for name, group, arms, reps in batches(rows):
        requests = len(group) * len(arms) * reps
        total += requests
        print(f"{name}: {len(group)} samples x {len(arms)} arms x {reps} runs = {requests} requests")
    print(f"{DAY}: one service, {total} requests, last {prepare.TARGET} tokens scored")
    return rows


def endpoints(records, rows):
    """Match the single reverse pass to day2 rep 1, not its average or a previous service."""
    refs = [
        dict(row, rep=1, nll=float(row["nll"]), tail256=float(row["tail256"]))
        for row in records
        if row["arm"] in ("clean", "fake") and row["rep"] == "1"
    ]
    expected = {(r.cohort, r.key, a.name) for r in rows for a in joint.BASE}
    if len(refs) != len(expected) or {(r["corpus"], r["id"], r["arm"]) for r in refs} != expected:
        raise ValueError("Incomplete day2 endpoints for reverse")
    return refs


def comparisons(name):
    if name in ("day2", "day8"):
        yield "C8 width 1 minus 8", ("all-c8-first1",), ("all-c8-first8",)
        yield "BF16 width 1 minus 8", ("all-first1",), ("all-first8",)
        yield "C8 first1 minus BF16 first8", ("all-c8-first1",), ("all-first8",)
        for width in (1, 8):
            yield f"C8 minus BF16 width {width}", (f"all-c8-first{width}",), (f"all-first{width}",)
    elif name == "reverse":
        yield "only pos0 minus only pos1", ("only-pos0",), ("only-pos1",)
    elif name == "interaction":
        for scope in ("full", "skip0"):
            yield f"I_{scope}", (f"both-{scope}", "clean"), (f"l10-{scope}", f"l11-{scope}")
        yield "I_full minus I_skip0", ("both-full", "l10-skip0", "l11-skip0"), ("l10-full", "l11-full", "both-skip0")
    elif name == "shift32":
        pairs = [(f"{op}512", f"{op}768") for op in ("front", "after8_", "replace")]
        for cut in CUTS:
            front, after, replace = f"front{cut}", f"after8_{cut}", f"replace{cut}"
            pairs.extend((tag, "original") for tag in (front, after, replace))
            pairs.extend(((front, after), (front, replace), (after, replace)))
        for left, right in pairs:
            for arm in ("fake", C8_FIRST1.name):
                # Within-variant excess, not the difference of perplexities.
                yield (
                    f"excess {arm}: {left} minus {right}",
                    (left + ":" + arm, right + ":clean"),
                    (left + ":clean", right + ":" + arm),
                )


def effects(name, records):
    from review_mech import contrast

    tables = defaultdict(lambda: defaultdict(dict))
    for row in records:
        cohort, arm, prompt = row["corpus"], row["arm"], row["id"]
        if name == "shift32":
            arm = cohort.removeprefix("shift_") + ":" + arm
            cohort, prompt = "wikitext2_h1792", prompt.rsplit("-", 1)[1]
        # contrast averages repeats and windows within document before bootstrapping.
        key = prompt.partition("-w")[0], prompt, row["rep"]
        table = tables[cohort][arm]
        if key in table:
            raise ValueError(f"Duplicate {name} row: {prompt}/{arm}")
        table[key] = float(row["nll"])
    for cohort, values in tables.items():
        for label, pos, neg in comparisons(name):
            result = contrast(name, cohort, "nll", values, label, pos, neg)
            if result is None:
                raise ValueError(f"Missing arm for {name}/{label}")
            yield result


def measure(profile, folder, model, rows, args, run):
    short = []
    for name, group, arms, repeats in batches(rows):
        stage_args = copy(args)
        stage_args.repeats = repeats
        refs = endpoints(short, group) if name == "reverse" else ()
        root = folder.parent / name
        records = joint.run_stage(root, name, model, group, stage_args, run, arms, refs)
        if records is None:
            return False
        if name == "day2":
            short = [row for row in records if row["rep"] == "1"]
        if name == "day8":
            dawn.matched(folder.parent, {"day2": short, "day8": records}, baseline="day2", suite=profile)
        ppl.export(root / "effects.csv", list(effects(name, records)))
    return True
