#!/usr/bin/env python3
"""Build fixed-target controls from frozen IDs or explicitly cleared local examples."""

import argparse
import json
import os
from pathlib import Path

from layerlab.policy import ROLES
from layerlab.ppl import select

TARGET = 256
HISTORY = (128, 512, 1024, 1792)


def windows(group, sample_id, prefix, target, lengths, spans=()):
    if len(target) < TARGET or len(prefix) < max(lengths):
        raise ValueError(f"Example {sample_id} is too short for the requested lengths")
    for size in lengths:
        offset = len(prefix) - size
        kept = [(role, max(start - offset, 0), stop - offset) for role, start, stop in spans if stop > offset]
        cohort = f"{group}_h{size}"
        yield dict(
            id=f"{cohort}-{sample_id}",
            prompt_token_ids=prefix[-size:] + target[:TARGET],
            meta=dict(cohort=cohort, score_from=size, spans=kept),
        )


def perturb(ids, tokenizer):
    # Modify only standalone, single-token punctuation. Never re-tokenize the target.
    repl = {}
    for a, b in [(",", ";"), (";", ","), (".", "!"), ("!", ".")]:
        old, new = tokenizer.token_to_id(a), tokenizer.token_to_id(b)
        if old is not None and new is not None:
            repl[old] = new
    at = [i for i, v in enumerate(ids) if v in repl]
    if not at:
        return None
    new = ids.copy()
    index = at[len(at) // 2]
    new[index] = repl[ids[index]]
    return new


def frozen(path, count, lengths, tokenizer=None):
    rows = select(path, "paired" if tokenizer is None else "wiki")
    for corpus in ("wikitext2", "c4"):
        subset = sorted((r for r in rows if r.key.startswith(f"ppl-{corpus}-")), key=lambda r: r.key)
        # Choose by ID, never by observed losses. The small quick set is not used here.
        for j in range(min(count, len(subset))):
            sample = subset[j * len(subset) // min(count, len(subset))]
            prefix, target = sample.ids[:-TARGET], sample.ids[-TARGET:]
            seq = sample.key.rsplit("-", 1)[1]
            if tokenizer is None:
                yield from windows(corpus, seq, prefix, target, lengths)
            else:
                # One perturbation inside each scored history, not in its discarded prefix.
                for length in lengths:
                    old = prefix[-length:]
                    changed = perturb(old, tokenizer)
                    if changed is None:
                        print(f"No standalone punctuation: omitted both sides of pair {seq}/{length}")
                        continue
                    yield from windows("original", seq, old, target, [length])
                    yield from windows("punct", seq, changed, target, [length])


def external(path, lengths, tokenizer, mode):
    """Never open chat databases. Input is explicitly selected by the operator."""

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    seen = set()
    labels = None
    with path.open() as src:
        for index, line in enumerate(src):
            if not line.strip():
                continue
            row = json.loads(line)
            target = encode(row["target"])[:TARGET]
            if tuple(target) in seen:
                raise ValueError(f"Repeated target at line {index + 1}")
            seen.add(tuple(target))
            if mode == "edits":
                prefixes = row["prefixes"]
                if labels is None:
                    labels = set(prefixes)
                if (
                    set(prefixes) != labels
                    or "original" not in labels
                    or not labels <= {"original", "rewrite", "entity", "punct"}
                    or len(labels) < 2
                ):
                    raise ValueError("Provide matching original and edited prefixes for every target")
                tails = set()
                for name, text in prefixes.items():
                    prefix = encode(text)
                    for length in lengths:
                        tail = tuple(prefix[-length:])
                        if tail in tails:
                            raise ValueError(f"Identical edited contexts for example {index}, length {length}")
                        tails.add(tail)
                    yield from windows(name, index, prefix, target, lengths)
            else:
                history, spans = [], []
                for part in row["history"]:
                    role = part["role"]
                    if role not in ROLES:
                        raise ValueError(f"Unknown role at line {index + 1}")
                    start = len(history)
                    history.extend(encode(part["text"]))
                    if len(history) > start:
                        spans.append((role, start, len(history)))
                yield from windows("agent", index, history, target, lengths, spans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["context", "punct", "edits", "agent"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="Local tokenizer.json; not required for context")
    parser.add_argument("--count", type=int, default=24, help="Uniformly spaced fragments per frozen corpus")
    parser.add_argument("--history", type=int, nargs="+")
    args = parser.parse_args()
    lengths = args.history or dict(context=HISTORY, agent=(2048, 8192, 16384)).get(args.mode, (1792,))
    if min(lengths) < 1 or len(set(lengths)) != len(lengths) or args.count <= 0:
        parser.error("Use positive count and distinct positive history lengths")
    tokenizer = None
    if args.mode != "context":
        if not args.tokenizer:
            parser.error("--tokenizer is required for text edits and agent data")
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
    if args.mode in ("context", "punct"):
        samples = frozen(args.data, args.count, lengths, tokenizer)
    else:
        samples = external(args.data, lengths, tokenizer, args.mode)
    rows = list(samples)
    if not rows:
        parser.error("No examples")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as dst:
        for row in rows:
            dst.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(f"Prepared {len(rows)} local windows with {TARGET} scored tokens each")


if __name__ == "__main__":
    os.umask(0o077)
    main()
