"""Matched K/V interventions. Controller needs only the standard library."""

import json
import math
import time
from collections import defaultdict
from random import Random

from . import ppl, probe
from .policy import ALL, SPLIT_STEP, N
from .runtime import write_json

HISTORY = 768
# Query q predicts observed token q+1. Never score the last prompt position as a query.
QUERIES = tuple(range(HISTORY + SPLIT_STEP - 2, probe.TOKENS - 1, SPLIT_STEP))
FOCUS = (10, 11, 13)
ALL_RANKS = tuple(range(8, 14))
WATCH = (*ALL_RANKS, 14, 20, 40, N - 1)
BUDGET = 8
PROTECT = ("first", "recent", "random", "prefix")
PHASES = (
    "clean",
    "repeat",
    *(f"{op}-{i}" for i in FOCUS for op in ("k", "v", "kv", "full")),
    *(f"{strategy}-10" for strategy in PROTECT),
)


def samples(path):
    rows = ppl.select_windows(path)
    if any(row.start != HISTORY or len(row.ids) != probe.TOKENS for row in rows):
        raise ValueError("Split requires matched 768 + 256 windows")
    return rows


def protection(key, mass):
    """Same eight prefix slots per rank. Selection never sees a target query."""
    if len(mass) != HISTORY or not all(math.isfinite(w) and w >= 0 for w in mass) or not sum(mass):
        raise ValueError("Invalid prefix attention mass")
    return {
        "first": list(range(BUDGET)),
        "recent": list(range(HISTORY - BUDGET, HISTORY)),
        "random": sorted(Random("split:" + key).sample(range(HISTORY), BUDGET)),
        "prefix": sorted(sorted(range(HISTORY), key=mass.__getitem__, reverse=True)[:BUDGET]),
    }


def choose_rows(layer, root, rank, plan, i, clean, decoded, positions):
    """Worker side: the K/V split always uses the clean cache. Only full/keep switch rows."""
    import torch

    phase = plan["phase"]
    rows = probe.phase_rows(root, plan["id"], phase)
    if phase not in PHASES or len(rows) != i or len(decoded[0]) < probe.TOKENS:
        raise RuntimeError(f"Split needs one ordered full prefill: {phase}, layer {i}")
    if i == 0 and not torch.equal(positions.flatten()[: probe.TOKENS].cpu(), torch.arange(probe.TOKENS, device="cpu")):
        raise RuntimeError("Split needs consecutive absolute positions from zero")
    op, _, selected = phase.partition("-")
    capture = phase == "clean" and (rank == 0 or i in ALL_RANKS)
    pair = (clean, decoded) if capture else None
    layer._probe_step = (root, rank, plan, rows, i, pair)
    if selected != str(i) or op not in ("full", *PROTECT):
        return clean
    if op == "full":
        return decoded
    keep = plan["keep"]
    if len(set(keep)) != BUDGET or not 0 <= min(keep) <= max(keep) < HISTORY:
        raise ValueError("Expected eight distinct history positions")
    mask = torch.zeros(len(decoded[0]), dtype=torch.bool, device="cpu")
    mask[keep] = True
    mask = mask.to(decoded[0].device).view(-1, 1)
    return tuple(torch.where(mask, x, y) for x, y in zip(clean, decoded))


def capture_report(layer, i, pair, query, indices, native, positions):
    """Compute the deltas once on the clean pass, not from a perturbed downstream state."""
    import torch

    from . import replay

    def take(tensor, rows):
        # Move only requested query rows to CPU. All keys may be attended.
        return tensor.index_select(0, rows.to(tensor.device)).detach().cpu()

    clean, decoded = (tuple(t[: probe.TOKENS].detach().cpu().float() for t in tensors) for tensors in pair)
    q = tuple(take(t, positions).float() for t in query)
    mask = replay.visible(take(indices, positions), positions, probe.TOKENS)
    base, p, pq, change = replay.decompose(q, clean, decoded, mask, layer.scale)
    report = replay.metrics(clean, decoded, positions, native, base, p, pq, change)
    if i in FOCUS:
        layer._split_deltas = change
    if i == 10:
        history_q = torch.arange(127, HISTORY, 128, device="cpu")
        past_q = tuple(take(t, history_q).float() for t in query)
        visible = replay.visible(take(indices, history_q), history_q, HISTORY)
        weights = replay.weights(*past_q, *(t[:HISTORY] for t in clean), visible, layer.scale)
        report["mass"] = weights.mean(dim=(0, 1)).tolist()
    return report


def intervene(layer, hidden, q, q_pe, indices, output):
    import torch

    from . import replay

    root, rank, plan, rows, i, pair = layer._probe_step
    layer._probe_step = None
    phase = plan["phase"]
    record = {"layer": i}
    if pair or i in WATCH:
        positions = torch.tensor(QUERIES, device="cpu")
        op, _, selected = phase.partition("-")
        if op in ("k", "v", "kv") and selected == str(i):
            output = replay.inject(output, positions, layer._split_deltas[op])
        ix = positions.to(output.device)
        values = output.reshape(-1, layer.local_num_heads, layer.kv_lora_rank)
        attn = values.index_select(0, ix).detach().cpu().float()
        if pair:
            record.update(capture_report(layer, i, pair, (q, q_pe), indices, attn, positions))
        if i in WATCH:
            h = hidden.index_select(0, ix).detach().cpu().float()
            if phase == "clean":
                layer._split_reference = (plan["id"], h, attn)
            else:
                key, ref_h, ref_attn = layer._split_reference
                if key != plan["id"]:
                    raise RuntimeError(f"Stale clean reference at layer {i}")
                record.update(hidden_rel_l2=probe.relative(ref_h, h), attn_rel_l2=probe.relative(ref_attn, attn))
    rows.append(record)
    if len(rows) == N:
        stats = [row for row in rows if len(row) > 1]
        write_json(root / f"probe-{rank}.json", dict(plan=plan, layers=N, stats=stats))
    return output


def collect(run, plan, tp):
    """Only aggregate rank statistics; prefix scores stay in the local session."""
    clean = plan["phase"] == "clean"
    mass = [0.0] * HISTORY
    grouped = defaultdict(list)
    for rank, receipt in probe.receipts(run, plan, tp):
        rows = receipt["stats"]
        expected = (ALL if rank == 0 else ALL_RANKS) if clean else WATCH
        if tuple(row["layer"] for row in rows) != expected:
            raise RuntimeError(f"Missing split metrics on rank {rank}")
        for row in rows:
            i = row.pop("layer")
            if clean and i == 10:
                mass = [x + y for x, y in zip(mass, row.pop("mass"), strict=True)]
            grouped[i].append(row)
    results = []
    for i, values in grouped.items():
        avg = {k: math.fsum(row[k] for row in values) / len(values) for k in values[0]}
        results.append(dict(layer=i, ranks=len(values), **avg))
    return results, protection(plan["id"], mass) if clean else None


def run_sample(sample, model, args, run):
    scores, drift = [], []
    keep = {}
    for phase in PHASES:
        op = phase.partition("-")[0]
        plan = dict(id=sample.key, phase=phase, keep=keep.get(op, []))
        write_json(run / "active.json", plan)
        payload = dict(model=model, prompt=sample.ids, max_tokens=1, temperature=0, prompt_logprobs=1, stream=False)
        response = ppl.fetch(args.port, "completions", payload, args.timeout)
        lp = ppl.parse(sample.ids, response, sample.start)["lp"]
        stats, selected = collect(run, plan, args.tp)
        if phase == "clean":
            local, keep = stats, selected
        else:
            drift.extend(dict(phase=phase, **row) for row in stats)
        nll = -math.fsum(lp[q + 1 - sample.start] for q in QUERIES) / len(QUERIES)
        scores.append(
            dict(
                phase=phase,
                nll_sampled=nll,
                delta_sampled=nll - scores[0]["nll_sampled"] if scores else 0,
                nll_window=-math.fsum(lp) / len(lp),
            )
        )
        print(f"split {sample.key} {phase}: sampled NLL={nll:.5f}", flush=True)
    return dict(local=local, drift=drift, scores=scores)


def measure(profile, folder, model, rows, args, run):
    # Resume at sample boundaries: a new worker must rebuild each clean reference.
    tables = {"local": [], "drift": [], "scores": []}
    for sample in rows:
        path = folder / (sample.key + ".json")
        identity = sample.manifest()
        if not path.exists():
            if args.split_until is not None and time.time() >= args.split_until:
                print(f"Soft stop before split/{sample.key}. Completed samples retained.", flush=True)
                return False
            write_json(path, dict(identity=identity, **run_sample(sample, model, args, run)))
        item = json.loads(path.read_text())
        if (
            item["identity"] != identity
            or tuple(row["phase"] for row in item["scores"]) != PHASES
            or tuple(row["layer"] for row in item["local"]) != ALL
            or len(item["drift"]) != len(WATCH) * (len(PHASES) - 1)
        ):
            raise ValueError(f"Incomplete or mismatched split sample: {path}")
        for name, records in tables.items():
            records.extend(dict(corpus=sample.cohort, id=sample.key, **row) for row in item[name])
            ppl.export(folder.parent / f"{name}.csv", records)
    return True
