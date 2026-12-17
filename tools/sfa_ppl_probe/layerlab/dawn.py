"""One extra eager service. Fixed targets, book/repository clusters and message-level controls."""

import json
from collections import defaultdict

import prepare

from . import joint, ppl
from .policy import DAWN

SIZES = (2048, 8192, 16384, 32768)
HISTORIES = SIZES[:-1]
TARGET = prepare.TARGET
WINDOWS = 4
PREFIX_DOCS = 24
PUBLIC = (*joint.BASE, joint.KEY[1], joint.CONTROLS[0], joint.KEY[0], joint.C8[0])
PREFIX = (
    *joint.BASE,
    joint.KEY[1],
    joint.CONTROLS[1],
    joint.Arm("core-at32", joint.CORE, tuple(range(32, 40))),
    joint.CONTROLS[0],
)
AGENT = (
    *PUBLIC,
    *(joint.Arm(f"core-{kind}8", joint.CORE, (), kind) for kind in ("recent", "turn", "user", "assistant")),
)


def books(path, *, holdout=False):
    docs = {"pg19": {}, "code": {}}
    with ppl.open_corpus(path) as src:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["id"]
            corpus = key.removeprefix("ppl-").partition("-")[0]
            if corpus not in docs or not key.startswith(f"ppl-{corpus}-"):
                continue
            ids = row["prompt_token_ids"]
            if key in docs[corpus] or len(ids) < WINDOWS * max(SIZES) or any(type(x) is not int or x < 0 for x in ids):
                raise ValueError(f"Bad or duplicate long document in {corpus}")
            docs[corpus][key] = ids
    for corpus, group in docs.items():
        if not group:
            raise ValueError(f"No {corpus} documents; use the full ppl-main.jsonl[.gz]")
        for i, key in enumerate(sorted(group)):
            ids = group[key]
            if holdout:
                # Halfway between the first and second quarter endpoints; no reused scoring window.
                end, n = 3 * len(ids) // 8, SIZES[1]
                label = f"{corpus}_h{n - TARGET}"
                yield ppl.Sample(f"{label}-d{i:03}-wX", ids[end - n : end], n - TARGET, label)
                continue
            for j in range(WINDOWS):
                end = (j + 1) * len(ids) // WINDOWS
                for n in SIZES if j == 0 else SIZES[:2]:
                    label = f"{corpus}_h{n - TARGET}"
                    yield ppl.Sample(f"{label}-d{i:03}-w{j}", ids[end - n : end], n - TARGET, label)


def shifted(prefix, donor, chat):
    # Keep the same suffix, absolute target positions and length. For the two
    # insertion orders, even the multiset of history IDs is identical.
    yield "original", prefix
    yield "replace", donor[:8] + prefix[8:]
    for n in (8, 32):
        tail = prefix[512 + n :]
        yield f"insert{n}", donor[:n] + prefix[:512] + tail
        yield f"placebo{n}", prefix[:8] + donor[:n] + prefix[8:512] + tail
    yield "chat", chat + prefix[:512] + prefix[520:]


def prefixes(path, model):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    chat = tok.encode("User: Read the following text carefully.\nAssistant:\n", add_special_tokens=False).ids[:8]
    if len(chat) != 8:
        raise ValueError("Expected an eight-token fixed header")
    size = SIZES[0] - TARGET
    rows = list(prepare.frozen(path, PREFIX_DOCS, [size]))
    for i, row in enumerate(rows):
        ids = row["prompt_token_ids"]
        # Use an interior block from the other corpus, never a scored target.
        donor = rows[(i + PREFIX_DOCS) % len(rows)]["prompt_token_ids"][256:288]
        for name, prefix in shifted(ids[:size], donor, chat):
            cohort = row["meta"]["cohort"] + "_" + name
            yield ppl.Sample(f"{cohort}-d{i:03}", prefix + ids[size:], size, cohort)


def agents(path):
    """One pre-tokenized maximal window per session; discard identifiers before scoring."""
    seen = set()
    for i, row in enumerate(ppl.select_windows(path)):
        target = tuple(row.ids[row.start :])
        if row.start not in HISTORIES or len(target) != TARGET or target in seen:
            raise ValueError("Need one unique 256-token answer per 2K, 8K or 16K history")
        seen.add(target)
        end = 0
        for role, lo, hi in row.spans or ():
            if role not in ("user", "assistant") or lo != end or not lo < hi <= row.start:
                raise ValueError("Provide contiguous visible message spans only")
            end = hi
        if end != row.start:
            raise ValueError("Message spans must cover the entire history")
        sizes = [n for n in HISTORIES if n <= row.start]
        for w in prepare.windows("agent", f"d{i:03}", row.ids[: row.start], list(target), sizes, row.spans):
            meta = w["meta"]
            data = ppl.Sample(w["id"], w["prompt_token_ids"], meta["score_from"], meta["cohort"], meta["spans"])
            for arm in AGENT:
                joint.plan_for(arm, data, 1)
            yield data


def batches(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.cohort.startswith("agent_"):
            tag = f"agent{row.start // 1024}"
        elif row.cohort.startswith(("pg19_", "code_")):
            tag = f"long{len(row.ids) // 1024}"
        else:
            tag = "prefix"
        groups[tag].append(row)
    for tag in ("long2", "agent2", "long8", "agent8", "prefix", "agent16", "repeat", "long16", "long32"):
        group = groups[tag] if tag != "repeat" else groups["long2"] + groups["agent2"]
        if not group:
            continue
        arms = PREFIX if tag == "prefix" else AGENT if tag.startswith("agent") else PUBLIC
        yield tag, group, arms


def samples(args):
    rows = list(books(args.data))
    rows.extend(prefixes(args.data, args.model))
    if args.agent_data:
        rows.extend(agents(args.agent_data))
    else:
        print("No --agent-data; skipping agent stages (no synthetic substitution).")
    total = 0
    for tag, group, arms in batches(rows):
        count = len(group) * len(arms)
        total += count
        print(f"{tag}: {len(group)} targets x {len(arms)} arms = {count} requests")
    print(f"{DAWN}: one service, {total} sequential requests")
    return rows


def matched(root, stages, *, baseline=None, suite=DAWN):
    """Compare only overlapping target IDs; each treatment gets its own clean and fake."""
    from review_mech import contrast

    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for name, rows in stages.items():
        for row in rows:
            corpus, _, variant = row["corpus"].partition("_h")
            tag = variant.partition("_")[2] if name == "prefix" else name
            doc, _, window = row["id"].partition("-")[2].partition("-w")
            data[corpus][tag][row["arm"]][doc, window] = float(row["nll"])
    results = []
    for corpus, groups in data.items():
        for tag, treatment in groups.items():
            if baseline:
                ref = baseline
            elif tag.startswith("insert"):
                ref = tag.replace("insert", "placebo")
            elif "original" in groups:
                ref = "original"
            else:
                ref = "agent2" if corpus == "agent" else "long2"
            if tag == ref or ref not in groups:
                continue
            base = groups[ref]
            keys = treatment["clean"].keys()
            if not keys <= base["clean"].keys():
                raise ValueError("Unpaired dawn target")
            values = {
                side + arm: {k: scores[k] for k in keys}
                for side, group in (("a:", treatment), ("b:", base))
                for arm, scores in group.items()
            }
            for arm in sorted(treatment.keys() & base.keys()):
                if arm == "clean":
                    continue
                label = f"{tag} minus {ref}: excess {arm}"
                results.append(
                    contrast(suite, corpus, "nll", values, label, ("a:" + arm, "b:clean"), ("b:" + arm, "a:clean"))
                )
    if results:
        ppl.export(root / "matched.csv", results)


def measure(profile, folder, model, rows, args, run):
    stages = {}
    for name, group, arms in batches(rows):
        records = joint.run_stage(folder.parent / name, name, model, group, args, run, arms)
        if records is None:
            return False
        stages[name] = records
        matched(folder.parent, stages)
    return True
