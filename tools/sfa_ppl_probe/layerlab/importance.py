"""Worker-only history probe. Keep activations in memory for one request, not on disk."""

import math
import time

import torch
import torch.distributed as dist

from . import probe, replay
from .policy import SCORE_CONTROLS, N
from .runtime import fingerprint


def local_scores(query, keys, indices, output, scale, *, controls=False):
    """Per-key max of head averages and the mean mass across queries and heads."""
    q, qr = query
    z, pe = keys
    history = len(z)
    positions = torch.arange(history - len(q), history, device="cpu")
    mask = replay.visible(indices, positions, history)
    weights = replay.weights(q, qr, z, pe, mask, scale)
    # A causally visible key skipped by the sparse selector has weight zero.
    exposures = torch.arange(history, 0, -1, device="cpu").clamp_max(len(q))
    by_head = weights.sum(0)
    peak = by_head.amax(0)
    scores = peak / exposures
    if controls:
        # Only the last len(q) keys have a matching self term. Do not renormalize softmax.
        by_head[:, -len(q) :] -= weights[:, :, -len(q) :].diagonal(dim1=0, dim2=2)
        scores = torch.stack((scores, peak / exposures.clamp_min(8), peak / len(q), by_head.amax(0) / exposures))
    mass = weights.mean((0, 1))
    error = probe.relative(output.reshape_as(q), weights @ z)
    return scores, mass, error


def combine(layers, tp, rank, group):
    """Reduce entire matrices once per observation. All workers use identical tie breaks."""
    if dist.get_world_size(group) != tp or dist.get_rank(group) != rank:
        raise RuntimeError("Expected a single TP group over all audited ranks")
    scores, mass, errors = zip(*layers, strict=True)
    scores, mass = torch.stack(scores), torch.stack(mass)
    dist.all_reduce(scores, op=dist.ReduceOp.MAX, group=group)
    dist.all_reduce(mass, op=dist.ReduceOp.SUM, group=group)
    mass.div_(tp)
    if not all(map(math.isfinite, errors)):
        raise RuntimeError("Non-finite attention replay error")
    if not torch.isfinite(scores).all() or not torch.allclose(mass.sum(1), torch.ones_like(mass[:, 0]), atol=1e-4):
        raise RuntimeError("Invalid TP attention scores or probability mass")
    ranked = scores.argsort(dim=-1, descending=True, stable=True)[..., :32]
    top = ranked if ranked.ndim == 2 else ranked[:, 0]
    result = dict(top_sha=fingerprint(top.tolist()), replay_max_rel_l2=max(errors))
    if ranked.ndim == 3:
        alternatives = {name: ranked[:, i].tolist() for i, name in enumerate(SCORE_CONTROLS, 1)}
        result["controls_sha"] = fingerprint(alternatives)
        if rank == 0:
            result["controls"] = alternatives
    if rank == 0:
        result.update(top=top.tolist(), mass8=mass.gather(1, top[:, :8]).sum(1).tolist())
    return result


def collect(plan, chunks, index, clean, q, qr, indices, output, scale, rank):
    """Append only valid BF16 KV and the last history queries; tolerate a split query window."""
    from vllm.distributed import get_tp_group

    start = time.monotonic()
    n, count = plan["n"], chunks[-1]["count"]
    end = sum(c["count"] for c in chunks)
    state = chunks[0].setdefault("observation", dict(parts={}, layers=[], seconds=0.0))
    pieces = state["parts"].setdefault(index, ([], []))
    pieces[0].append(tuple(x[:count].detach().to("cpu", copy=True) for x in clean))
    lo = max(0, count + n - plan["queries"] - end)
    if lo < count:
        pieces[1].append(tuple(x[lo:count].detach().to("cpu", copy=True) for x in (q, qr, indices, output)))
    if end == n:
        keys = [torch.cat(xs).float() for xs in zip(*pieces[0], strict=True)]
        q, qr, ids, out = (torch.cat(xs) for xs in zip(*pieces[1], strict=True))
        if len(q) != plan["queries"] or len(keys[0]) != n or index != len(state["layers"]):
            raise RuntimeError("Incomplete history or query window")
        state["layers"].append(
            local_scores((q.float(), qr.float()), keys, ids, out.float(), scale, controls=plan.get("controls", False))
        )
        del state["parts"][index]
    if index == N - 1 and end == n:
        result = combine(state["layers"], plan["tp"], rank, get_tp_group().cpu_group)
        result["seconds"] = state["seconds"] + time.monotonic() - start
        del chunks[0]["observation"]
        return result
    state["seconds"] += time.monotonic() - start
