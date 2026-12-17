"""Request-local layer × absolute position routing for the BF16-storage diagnostic."""

import torch

from . import probe
from .policy import N
from .runtime import fingerprint, write_json


def c8_roundtrip(latent):
    # Same per-token INT8 blocks as custom_kv_rmsnorm_rope; PE stays in BF16.
    import torch_npu

    width = 128
    codes, scales = torch_npu.npu_dynamic_block_quant(
        latent.contiguous().view(-1, 1, latent.shape[-1]),
        dst_type=torch.int8,
        row_block_size=1,
        col_block_size=width,
    )
    if codes.dtype != torch.int8 or scales.numel() * width != latent.numel():
        raise RuntimeError("Unexpected C8 block layout")
    restored = codes.float().reshape(-1, width) * scales.float().reshape(-1, 1)
    return restored.reshape_as(latent).to(latent.dtype)


def begin(plan, rows, positions, chunks, device):
    start = sum(c["count"] for c in chunks)
    count = min(rows, plan["n"] - start)
    if count <= 0 or (chunks and chunks[-1]["next"] != N):
        raise RuntimeError("Unexpected extra prefill or incomplete preceding chunk")
    expected = torch.arange(start, start + count, device="cpu")
    if not torch.equal(positions.flatten()[:count].cpu(), expected):
        raise RuntimeError("Joint probe requires contiguous absolute request positions")
    slots = plan["slots"]
    if "layer_slots" in plan:
        # One transfer per chunk, even when different layers hit different chunks.
        hits = [[p for p in row if start <= p < start + count] for row in plan["layer_slots"]]
        bits = torch.zeros((N, rows), dtype=torch.bool, device="cpu")
        points = [(i, p - start) for i, row in enumerate(hits) for p in row]
        if points:
            layer_ids, offsets = zip(*points)
            bits[list(layer_ids), list(offsets)] = True
        chunks.append(
            dict(
                next=0,
                rows=rows,
                count=count,
                selected=len(points),
                mask=bits.to(device).unsqueeze(-1),
                hits=hits,
                touched=[],
            )
        )
        return
    chosen = None if slots is None else [x - start for x in slots if start <= x < start + count]
    mask = None
    if chosen:
        bits = torch.zeros(rows, dtype=torch.bool, device="cpu")
        bits[chosen] = True
        mask = bits.to(device).view(-1, 1)
    chunks.append(
        dict(next=0, rows=rows, count=count, selected=count if chosen is None else len(chosen), mask=mask, touched=[])
    )


def choose_rows(layer, root, rank, plan, i, clean, decoded, positions):
    chunks = probe.phase_rows(root, plan["id"], (plan["arm"], plan["rep"]))
    n = len(decoded[0])
    if i == 0:
        begin(plan, n, positions, chunks, decoded[0].device)
    if not chunks or chunks[-1]["next"] != i or chunks[-1]["rows"] != n:
        raise RuntimeError(f"Inconsistent joint prefill at layer {i}")
    chunk = chunks[-1]
    chunk["next"] += 1
    layer._probe_step = (root, rank, plan, chunks, i, None)
    mode = plan["mode"]
    clean_background = mode in ("reverse", "k", "v", "kv")
    background = clean if clean_background else decoded
    if i not in plan["layers"] or not chunk["selected"] or ("hits" in chunk and not chunk["hits"][i]):
        return background
    chunk["touched"].append(i)
    if mode == "observe":
        layer._probe_step = (root, rank, plan, chunks, i, clean)
        return clean
    if mode in ("k", "v", "kv"):
        if n != plan["n"] or n != probe.TOKENS:
            raise RuntimeError("History K/V replay requires one 1024-token prefill")
        layer._probe_step = (root, rank, plan, chunks, i, (clean, decoded))
        return clean
    selected = decoded if clean_background else clean
    if mode == "c8":
        selected = (c8_roundtrip(clean[0]), clean[1])
    mask = chunk["mask"][i] if "hits" in chunk else chunk["mask"]
    if mask is None:
        return selected
    return tuple(torch.where(mask, x, y) for x, y in zip(selected, background))


def history_delta(layer, plan, pair, q, q_pe, indices, output):
    """Vary only prefix source rows, but propagate their effects to ALL causal query positions."""
    from . import replay

    clean, decoded = pair
    n = plan["n"]
    slots = plan["slots"]
    keys = [x.detach().cpu().float() for x in clean]
    changed = [x.clone() for x in keys]
    for dst, src in zip(changed, decoded):
        dst[slots] = src.detach().cpu().float()[slots]
    positions = torch.arange(n, device="cpu")
    mask = replay.visible(indices[:n].cpu(), positions, n)
    query = q[:n].cpu().float(), q_pe[:n].cpu().float()
    ref, _, _, delta = replay.decompose(query, keys, changed, mask, layer.scale)
    native = output.reshape(-1, *ref.shape[1:])[:n].cpu().float()
    return replay.inject(output, positions, delta[plan["mode"]]), probe.relative(native, ref)


def finish(layer, q, q_pe, indices, output):
    root, rank, plan, chunks, i, pair = layer._probe_step
    layer._probe_step = None
    observation = None
    if plan["mode"] == "observe":
        from .importance import collect

        observation = collect(plan, chunks, i, pair, q, q_pe, indices, output, layer.scale, rank)
    elif pair:
        output, error = history_delta(layer, plan, pair, q, q_pe, indices, output)
        chunks[-1]["replay_error"] = error
    if i == N - 1 and sum(c["count"] for c in chunks) == plan["n"]:
        stats = []
        for chunk in chunks:
            item = {key: chunk[key] for key in ("count", "selected", "touched")}
            if "hits" in chunk:
                item["hits_sha"] = fingerprint(chunk["hits"])
            stats.append(item)
        receipt = dict(
            plan=probe.receipt_plan(plan), layers=N, chunks=stats, replay_error=chunks[0].get("replay_error")
        )
        if observation is not None:
            receipt["observation"] = observation
        write_json(root / f"probe-{rank}.json", receipt)
    return output
