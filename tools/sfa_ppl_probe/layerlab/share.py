"""Joint-Share: frozen layer swaps and equal-donor sharing, calibrated on Joint-Weekend."""

import json
from collections import Counter

import weekend_analysis as wa

from . import day, dynamic, factor, ppl, weekend
from . import weekend_plan as wp
from .policy import ALL, N
from .runtime import fingerprint

# Zero-based six-layer blocks, locked before evaluating fresh windows.
GLOBAL = (1, 2, 3, 4, 5, 8)
SWAPPED = (1, 3, 4, 5, 8, 11)
WIKI = (1, 4, 5, 8, 10, 11)
C4 = (0, 1, 2, 3, 4, 7)
COMMON = tuple(i for i in ALL if i // wp.BLOCK in GLOBAL and i // wp.BLOCK in SWAPPED)
FAR_SHIFT = 2 * (N // 4)
NEAREST = tuple(min(COMMON, key=lambda j, i=i: (abs(j - i), j)) for i in ALL)
PAIRED = (*wp.VALIDATE, "lead-2", "far-2", "half-S")
FRESH = (*PAIRED, "swap-6", "wiki-6", "c4-6", "global-share", "swap-share")
PREFIX = ("smoke", "core", "swap", "scan", "allocate", "share")


def stages(rows):
    base = {s.name: s for s in wp.stages(rows)}
    validation = base["validate"].rows
    # The preflight must exercise both domains, even if the supplied rows are grouped.
    yield wp.Stage("fresh", factor.interleave(base["fresh"].rows), FRESH)
    yield wp.Stage("long8", [r for r in validation if r.cohort in day.LONG], PAIRED)
    yield wp.Stage("confirm", [r for r in validation if r.cohort == "c4_h1792"], wp.VALIDATE)


def masks(row, top, arms, stats, controls=None):
    """Share indices, never copy KV values between layers. Keep all original validation arms."""
    base = (*wp.VALIDATE, "lead-2") if "lead-2" in arms else wp.VALIDATE
    out = wp.masks(row, top, base, stats)
    own, static = out[wp.H], out[wp.S]
    if "far-2" in arms:
        # Only odd receivers change. Rotate the 39 even donors by 19 pairs without replacement.
        out["far-2"] = [own[i] if i % 2 == 0 else own[(i - 1 + FAR_SHIFT) % N] for i in ALL]
        out["half-S"] = [own[i] if i % 2 == 0 else static for i in ALL]
    if "swap-6" in arms:
        for arm, groups in (
            ("swap-6", SWAPPED),
            ("wiki-6", WIKI),
            ("c4-6", C4),
            ("global-share", GLOBAL),
            ("swap-share", SWAPPED),
        ):
            out[arm] = [
                own[i] if i // wp.BLOCK in groups else own[NEAREST[i]] if arm.endswith("-share") else static
                for i in ALL
            ]
    return out


def frozen_groups(snap):
    """The pooled winner is also both-6 on new sources. No target scores may select a group."""
    pooled, domains = wa.discovery(snap)
    for name, scores, expected in (
        ("global", pooled["-1"], GLOBAL),
        ("Wiki", domains["wikitext2_h1792"], WIKI),
        ("C4", domains["c4_h1792"], C4),
    ):
        selected = tuple(sorted(wa.order(scores[2])[:6]))
        if selected != expected:
            raise ValueError(f"{name} scan Top6 {selected} differs from frozen {expected}; check inputs")
    return {fold: dict(gain=v[0], cost=v[1]) for fold, v in pooled.items()}


def prepare(args):
    old = args.weekend_run.resolve()
    if args.cmd == "run":
        new = args.out.resolve()
        if old.is_relative_to(new) or new.is_relative_to(old):
            raise ValueError("Use a new root outside Joint-Weekend")
    original = dynamic.population(args)
    prior = factor.prepare(original, args, full=True)
    protocol = json.loads((old / "protocol.json").read_text())
    fresh = wp.fresh_rows(args.data, original)
    rows = original + fresh
    if (
        protocol["samples"] != ppl.manifest(rows)
        or protocol["dynamic_signature"] != prior.signature()
        or protocol["tp"] != 16
        or protocol["chunk"] != 1024
        or protocol["graph"]
    ):
        raise ValueError("Changed dynamic bank, weekend inputs or execution settings")
    snap = wa.snapshot(old)
    if tuple(snap.done) != PREFIX or (old / "fresh").exists():
        raise ValueError("Need the Joint-Weekend snapshot stopped after share, before fresh")
    groups = frozen_groups(snap)
    if Counter(r.cohort for r in fresh) != {"wikitext2_h1792": 80, "c4_h1792": 80} or any(
        snap.folds[r.key] != -1 for r in fresh
    ):
        raise ValueError("Expected 80 unseen Wiki and 80 unseen C4 targets")
    print("Verified Joint-Weekend through share, 358 frozen rankings and the original four folds.")
    print("Frozen groups: global", GLOBAL, "swap", SWAPPED, "Wiki", WIKI, "C4", C4)
    queue = weekend.queue_plan(stages(rows))
    if [s["count"] for s in queue.values()] != [5920, 1924, 960]:
        raise ValueError("Incomplete Joint-Share queue")
    audit = dict(
        weekend=fingerprint(protocol),
        queue=queue,
        groups=fingerprint(groups),
        source_stages={n: fingerprint(json.loads((old / n / "done.json").read_text())) for n in PREFIX},
        policies=fingerprint((GLOBAL, SWAPPED, WIKI, C4, NEAREST)),
    )
    return rows, prior, audit, groups


def measure(profile, folder, model, rows, args, run):
    return weekend.run_queue(
        folder, model, rows, args, run, stages(rows), learned=args.share_groups, planner=masks, preflight=2
    )
