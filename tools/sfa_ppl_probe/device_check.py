"""Optional one-card test. Run explicitly in a container with a single assigned NPU."""

import argparse
import importlib.util
from pathlib import Path

import torch
from layerlab.fake import decode
from verify import load, writer


def rel(reference, value):
    return float((reference - value).norm() / reference.norm().clamp_min(1e-9))


def check(n, device, codec):
    # Match CANN TND/PA_BSND. Feed both readers exactly the same valid token positions.
    h = 8 if n == 128 else 4
    b = 128
    tq = codec.TurboQuantLatent()
    q, pe_q, k, pe = [torch.randn(shape).bfloat16() for shape in ((4, h, 512), (4, h, 64), (n, 512), (n, 64))]
    raw = tq.compress(k.to(device)).view(n, 258)
    codes = raw[:, :256].contiguous()
    scale = raw[:, 256:].contiguous().view(torch.float16)
    scaled_pe = (pe.to(device).float() / scale.float()).bfloat16()
    kr = scaled_pe.view(torch.uint8)
    cache = torch.cat((codes, kr, scale.view(torch.uint8)), dim=1).view(torch.int8).view(-1, b, 1, 386)
    deq, rope = decode(kr, codes, scale.view(torch.uint8), tq, rotated=True)
    flat = tq.forward(q.to(device))
    query = torch.cat((flat, pe_q.to(device)), dim=-1).contiguous()
    table = torch.arange(n // b - 1, -1, -1, dtype=torch.int32).reshape(1, -1)
    ids = torch.arange(n, dtype=torch.int32).expand(4, 1, n).clone()
    for i in range(4):
        ids[i, 0, n - 3 + i :] = -1
    if device != "cpu":
        result = torch_npu.npu_kv_quant_sparse_flash_attention(
            query,
            cache,
            cache,
            ids.to(device),
            key_dequant_scale=None,
            value_dequant_scale=None,
            block_table=table.to(device),
            actual_seq_lengths_query=torch.tensor([4], dtype=torch.int32, device=device),
            actual_seq_lengths_kv=torch.tensor([n], dtype=torch.int32, device=device),
            scale_value=1 / 24,
            key_quant_mode=3,
            value_quant_mode=3,
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            quant_scale_repo_mode=1,
            tile_size=128,
            rope_head_dim=64,
        )
        native = (result[0] if isinstance(result, tuple) else result).cpu().float().reshape(4, h, 512)
    # Independently unpack little nibbles; do not use the same LUT as the probe.
    codes = codes.cpu()
    scale = scale.cpu().float()
    ix = torch.stack((codes & 15, codes >> 4), -1).reshape(n, 512).long()
    centers = torch.tensor(codec.CENTROIDS).bfloat16().float()
    kv = centers[ix] * scale
    pk = scaled_pe.cpu().float() * scale
    assert torch.equal(deq.cpu(), kv.bfloat16()) and torch.equal(rope.cpu(), pk.bfloat16())
    qrot = flat.cpu().float()

    def ref(x, p):
        rows = []
        for j in range(4):
            logical = ids[j, 0, : n - 3 + j].long()
            loc = table[0, logical // b].long() * b + logical % b
            logits = (qrot[j] @ x[loc].T + pe_q[j].float() @ p[loc].T) / 24
            rows.append(logits.softmax(-1) @ x[loc])
        return torch.stack(rows)

    exact = ref(kv, pk)
    restored = ref(deq.cpu().float(), rope.cpu().float())
    print(f"rows={n} fake_rot_bf16_vs_fp32_ref={rel(exact, restored):.6g}", flush=True)
    if device != "cpu":
        if not torch.isfinite(native).all():
            raise ValueError("Native attention returned a non-finite result.")
        print(f"rows={n} native_vs_same_packed_ref={rel(exact, native):.6g}", flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--npu", action="store_true")
    arg.add_argument("--source", type=Path)
    a = arg.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(711)
    src = a.source or Path(importlib.util.find_spec("vllm_ascend").origin).resolve().parent
    folder = src / "quantization/methods/kv_cache/turboquant"
    load("testq", folder / "__init__.py")
    lib = load("testq.latent", folder / "latent.py")
    if a.npu:
        import torch_npu

        torch.npu.set_device(0)
    else:
        lib._get_turbo_quant_op = lambda: writer
    for length in (128, 2048):
        check(length, "npu:0" if a.npu else "cpu", lib)
