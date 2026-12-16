"""Decode the *actual* native writer's three outputs; never fit a new codebook."""

import json
from functools import lru_cache
from pathlib import Path

import torch

from .runtime import write_json


def decode(packed_pe, packed_k, scale_bytes, quantizer, *, rotated):
    # CANN uses the codebook rounded to BF16, low nibble first.
    codes = packed_k.contiguous().view(torch.uint8)
    lut = quantizer.centroids.to(torch.bfloat16).float()
    # Index a 256-entry LUT like the TQ4 reader, without uint8 shifts on the device.
    pairs = torch.stack((lut.repeat(16), lut.repeat_interleave(16)), dim=1)
    scale = scale_bytes.contiguous().view(torch.float16).float().reshape(-1, 1)
    latent = pairs[codes.long()].flatten(1) * scale
    if not rotated:
        latent = quantizer.inverse(latent)
    # The TQ4 writer stores PE / scale as BF16 in the middle of each slot.
    pe = packed_pe.contiguous().view(torch.bfloat16).float() * scale
    return latent.to(torch.bfloat16).contiguous(), pe.to(torch.bfloat16).contiguous()


def write(main_cache, slots, latent, pe, scatter):
    if not latent.shape[0]:
        return
    # As for native TQ4, delegate padding (-1) and the paged slot mapping to the Ascend scatter.
    idx = slots[: latent.shape[0]].reshape(-1, 1)
    for dst, rows in ((main_cache[0], latent), (main_cache[1], pe)):
        scatter(dst.view(-1, rows.shape[-1]), idx, rows)


@lru_cache(maxsize=1)
def load_mask(path, revision, device):
    """One local, single-request eager service. The controller atomically replaces the plan."""
    plan = json.loads(path.read_text())
    mask = torch.zeros(plan["n"], dtype=torch.bool)
    mask[plan["keep"]] = True
    mask = mask.to(device)
    rank = torch.distributed.get_rank()
    write_json(path.parent / f"mask-{rank}.json", {"request": plan["request"]})
    return mask


def restore_tokens(latent, pe, clean, positions):
    import sfa_case

    path = Path(sfa_case.__file__).resolve().parent.parent / "active.json"
    if not path.exists():  # Worker startup, before the first request.
        return latent, pe
    stat = path.stat()
    mask = load_mask(path, (stat.st_ino, stat.st_mtime_ns), latent.device)
    # positions are absolute in the request, unlike offsets within each prefill chunk.
    indices = positions.flatten()[: latent.shape[0]].to(device=latent.device, dtype=torch.long)
    selected = mask.index_select(0, indices.clamp(0, mask.numel() - 1)).view(-1, 1)
    return torch.where(selected, clean[0], latent), torch.where(selected, clean[1], pe)
