"""Isolated eager diagnostics. Only scalar statistics and phase receipts leave the worker."""

import json
from functools import lru_cache
from pathlib import Path

from . import ppl
from .policy import ALL, N, layer_id
from .runtime import fingerprint, write_json

TOKENS = 1024
PHASES = ("clean", "repeat", "fake")


def samples(path):
    return [ppl.Sample(row.key, row.ids[:TOKENS]) for row in ppl.select(path, "quick")]


def receipt_plan(plan):
    # Avoid duplicating up to 78 x 32 positions in each worker's receipt.
    return {"plan_sha": fingerprint(plan)} if "layer_slots" in plan else plan


def receipts(run, plan, tp):
    expected = receipt_plan(plan)
    for rank in range(tp):
        receipt = json.loads((run / f"probe-{rank}.json").read_text())
        if receipt["plan"] != expected or receipt["layers"] != N:
            raise RuntimeError(f"Stale layer probe on rank {rank}: {expected}")
        yield rank, receipt


def measure(profile, folder, model, rows, args, run):
    # Each three-pass sample is atomic: a new service must recreate the in-memory reference.
    results = []
    for sample in rows:
        target = folder / (sample.key + ".json")
        sha = fingerprint(sample.ids)
        if not target.exists():
            for phase in PHASES:
                plan = {"id": sample.key, "phase": phase}
                write_json(run / "active.json", plan)
                payload = dict(model=model, prompt=sample.ids, max_tokens=1, temperature=0, stream=False)
                answer = ppl.fetch(args.port, "completions", payload, args.timeout)
                if answer["usage"]["prompt_tokens"] != TOKENS:
                    raise ValueError("Layer probe requires one complete prompt")
                for rank, receipt in receipts(run, plan, args.tp):
                    if rank == 0 and phase == "fake":
                        stats = receipt["stats"]
            write_json(target, dict(input_sha256=sha, id=sample.key, stats=stats))
        item = json.loads(target.read_text())
        stats = item["stats"]
        if (item["id"], item["input_sha256"]) != (sample.key, sha) or [s["layer"] for s in stats] != list(ALL):
            raise ValueError(f"Wrong layer probe identity or coverage: {target}")
        results.extend(dict(id=sample.key, **s) for s in stats)
        ppl.export(folder.parent / "layer_stats.csv", results)
        print(f"Layer probe: {sample.key}, {N} layers", flush=True)


def relative(ref, value):
    return float((ref - value).norm() / ref.norm().clamp_min(1e-9))


def local_errors(clean, decoded, query, indices, scale):
    """CPU FP32 replay, same last query and same visible sparse subset in both arms."""
    import torch

    k, pe = clean
    kq, peq = decoded
    q, qr = query
    ids = indices.reshape(-1).long()
    ids = ids[ids >= 0]
    if not len(ids) or int(ids.max()) >= len(k) or len(torch.unique(ids)) != len(ids):
        raise ValueError("Expected unique, in-range sparse token indices for the final query")

    def attend(keys, rope):
        logits = (q @ keys[ids].T + qr @ rope[ids].T) * scale
        prob = logits.softmax(-1)
        return prob, prob @ keys[ids]

    p, out = attend(k, pe)
    pq, outq = attend(kq, peq)
    rms = k.square().mean().sqrt()
    return dict(
        kv_rms=float(rms),
        kv_abs_max=float(k.abs().max()),
        kv_outlier_pct=float((k.abs() > 6 * rms).float().mean() * 100),
        kv_rel_l2=relative(k, kq),
        kv_cos=float(torch.nn.functional.cosine_similarity(k, kq).mean()),
        pe_rel_l2=relative(pe, peq),
        keys=len(ids),
        attn_peak=float(p.max(dim=-1).values.mean()),
        attn_peak_fake=float(pq.max(dim=-1).values.mean()),
        attn_tv=float((p - pq).abs().sum(-1).mean() / 2),
        local_attn_rel_l2=relative(out, outq),
    )


@lru_cache(maxsize=1)
def phase_rows(root, sample_id, phase):
    # One rank-local list per serial forward pass, discarded on the next request.
    return []


@lru_cache(maxsize=1)
def active_plan(path):
    return json.loads(path.read_text()) if path.exists() else None


def choose(layer, clean, decoded, positions):
    """All ranks write the same precision. Keep activation references on rank 0 only."""
    import sfa_case
    import torch

    root = Path(sfa_case.__file__).parent.parent
    i = layer_id(layer.layer_name or layer.indexer.k_cache.prefix)
    if i == 0:
        active_plan.cache_clear()
    plan = active_plan(root / "active.json")
    layer._probe_step = None
    if plan is None:  # warmup
        return decoded
    rank = torch.distributed.get_rank()
    if getattr(layer, "_ppl_route", "").startswith("joint-"):
        from .joint_worker import choose_rows

        return choose_rows(layer, root, rank, plan, i, clean, decoded, positions)
    if getattr(layer, "_ppl_route", None) == "split":
        from .split import choose_rows

        return choose_rows(layer, root, rank, plan, i, clean, decoded, positions)
    rows = phase_rows(root, plan["id"], plan["phase"])
    if len(rows) != i or len(decoded[0]) < TOKENS or plan["phase"] not in PHASES:
        raise RuntimeError(f"Expected one ordered prefill in layer probe: {plan} layer={i}")
    local = None
    if rank == 0:
        if not torch.equal(positions.flatten()[:TOKENS].cpu(), torch.arange(TOKENS, device="cpu")):
            raise RuntimeError("Probe requires a contiguous prefill starting at zero")
        if plan["phase"] == "clean":
            local = (clean, decoded)
    layer._probe_step = (root, rank, plan, rows, i, local)
    return decoded if plan["phase"] == "fake" else clean


def observe(layer, hidden, q, q_pe, indices, output):
    """Before V up-projection. Real forward drift includes changes to upstream states and LI."""
    if layer._probe_step is None:
        return output
    if getattr(layer, "_ppl_route", "").startswith("joint-"):
        from .joint_worker import finish

        return finish(layer, q, q_pe, indices, output)
    if getattr(layer, "_ppl_route", None) == "split":
        from .split import intervene

        return intervene(layer, hidden, q, q_pe, indices, output)
    root, rank, plan, rows, i, local = layer._probe_step
    layer._probe_step = None
    record = None
    if rank == 0:
        phase = plan["phase"]
        last = TOKENS - 1
        h = hidden[last].detach().cpu().float()
        out = output.reshape(-1, layer.local_num_heads, layer.kv_lora_rank)[last].detach().cpu().float()
        if phase == "clean":
            clean, decoded = (tuple(t[:TOKENS].cpu().float() for t in pair) for pair in local)
            query = (q[last].cpu().float(), q_pe[last].cpu().float())
            record = local_errors(clean, decoded, query, indices[last].cpu(), layer.scale)
            record["layer"] = i
            layer._probe_reference = (plan["id"], h, out, record)
        else:
            key, h0, out0, record = layer._probe_reference
            if key != plan["id"] or (phase == "fake" and "repeat_hidden_rel_l2" not in record):
                raise RuntimeError(f"Unpaired layer probe: {plan}")
            record[f"{phase}_hidden_rel_l2"] = relative(h0, h)
            record[f"{phase}_attn_rel_l2"] = relative(out0, out)
            if phase == "fake":
                layer._probe_reference = None
    rows.append(record)
    if len(rows) == N:
        receipt = dict(plan=plan, layers=len(rows))
        if rank == 0 and plan["phase"] == "fake":
            receipt["stats"] = rows
        write_json(root / f"probe-{rank}.json", receipt)
    return output
