"""CPU FP32 counterfactuals for a single full prefill. Never called by native PPL runs."""

import torch

from .probe import relative


def visible(indices, positions, n):
    # Logical indices from LI, not physical page addresses. Future rows are causal padding.
    ids = indices.reshape(len(positions), -1).long()
    valid = (ids >= 0) & (ids <= positions[:, None])
    mask = torch.zeros(len(ids), n, dtype=torch.bool, device="cpu")
    batch = torch.arange(len(ids), device="cpu")[:, None].expand_as(ids)
    mask[batch[valid], ids[valid]] = True
    counts = mask.sum(-1)
    if not counts.all() or not torch.equal(counts, valid.sum(-1)):
        raise ValueError("Empty or duplicate causal LI rows")
    return mask


def weights(q, qr, k, pe, mask, scale):
    logits = (q @ k.T + qr @ pe.T) * scale
    return logits.masked_fill(~mask[:, None, :], -torch.inf).softmax(-1)


def decompose(query, clean, decoded, mask, scale):
    """Both sides use the same Q and the same LI set. PE belongs only to the score side."""
    q, qr = query
    z, pe = clean
    zq, peq = decoded
    p = weights(q, qr, z, pe, mask, scale)
    pq = weights(q, qr, zq, peq, mask, scale)
    base = p @ z
    change = {"k": pq @ z - base, "v": p @ zq - base, "kv": pq @ zq - base}
    return base, p, pq, change


def metrics(clean, decoded, positions, native, base, p, pq, change):
    z, pe = clean
    zq, peq = decoded
    peak, top = p.max(dim=-1)
    # Fraction of sampled queries sharing the same top key, per head then averaged.
    mode = top.mode(dim=0).values
    pos = positions[:, None]
    rms = z.square().mean().sqrt()
    interaction = change["kv"] - change["k"] - change["v"]
    return dict(
        kv_rel_l2=relative(z, zq),
        kv_rms=float(rms),
        kv_outlier_pct=float((z.abs() > 6 * rms).float().mean() * 100),
        pe_rel_l2=relative(pe, peq),
        attn_peak=float(peak.mean()),
        effective_keys=float(p.square().sum(-1).reciprocal().mean()),
        attn_tv=float((p - pq).abs().sum(-1).mean() / 2),
        top1_change=float((top != pq.argmax(-1)).float().mean()),
        top1_reuse=float((top == mode).float().mean()),
        top1_first8=float((top < 8).float().mean()),
        top1_self=float((top == pos).float().mean()),
        top1_previous=float((top == pos - 1).float().mean()),
        replay_vs_bf16_rel_l2=relative(native, base),
        interaction_rel_l2=float(interaction.norm() / base.norm().clamp_min(1e-9)),
        **{f"local_{key}_rel_l2": float(delta.norm() / base.norm().clamp_min(1e-9)) for key, delta in change.items()},
    )


def inject(output, positions, delta):
    """Add only the FP32 difference; a zero intervention keeps the native BF16 result."""
    flat = output.reshape(-1, delta.shape[1] * delta.shape[2])
    patch = torch.zeros(flat.shape, device="cpu", dtype=torch.float32)
    patch[positions] = delta.flatten(1)
    return (flat.float() + patch.to(output.device)).to(output.dtype).reshape_as(output)
