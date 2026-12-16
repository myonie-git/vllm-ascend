"""Fail closed on the actual per-rank model and bound cache views, not CLI flags."""

from .policy import (
    ALL,
    LI8,
    PACKED_PROFILES,
    PROBES,
    SFA_C8_BYTES,
    SFA_TQ_BYTES,
    TOKEN_POLICIES,
    TQ,
    layer_id,
    layer_route,
)


def require(ok, msg):
    if not ok:
        raise RuntimeError("SFA audit: " + msg)


def tensors(value):
    if isinstance(value, (tuple, list)):
        return [t for seq in value for t in tensors(seq)]
    return [value]


def describe(value, expected, where):
    views = tensors(value)
    require(len(views) == len(expected), f"{where}: {len(views)} tensors, expected {len(expected)}")
    records = []
    for view, (dtype, width) in zip(views, expected):
        shape = list(getattr(view, "shape", ()))
        actual = str(getattr(view, "dtype", None))
        require(
            len(shape) == 4 and min(shape) > 0 and shape[-2:] == [1, width] and actual == dtype,
            f"{where}: got {actual} {shape}, expected {dtype} [blocks, block_size, 1, {width}]",
        )
        records.append([actual, shape])
    return records


def inspect_layers(context, impl_cls, profile):
    records = {}
    for name, layer in context.items():
        impl = getattr(layer, "impl", None)
        if not isinstance(impl, impl_cls):
            continue
        i = layer_id(name)
        # IndexerWrapper exposes k_cache but not every low-bit flag.
        idx = getattr(impl.indexer, "impl", impl.indexer)
        require(i not in records and layer_id(idx.k_cache.prefix) == i, f"{name} duplicate or wrong indexer")
        route = layer_route(profile, i)
        c8 = route == "c8"
        real = route == "real"
        fake = route in ("fake", "fake-rot") + PROBES + TOKEN_POLICIES
        li8 = i in LI8
        active = getattr(impl, "_ppl_route", None)
        require(active == (route if fake or route == "bf16" else None), f"{name}: wrong probe {active}")
        require(
            bool(impl.enable_sparse_sfa_c8) == c8 and bool(impl.enable_sparse_sfa_turboquant) == real,
            f"{name}: packed flags do not match",
        )
        require((impl.turboquant is not None) == (real or fake), f"{name}: wrong TQ helper")
        width = SFA_C8_BYTES if c8 else SFA_TQ_BYTES if real else 0
        if profile in PACKED_PROFILES:
            require(impl.kv_cache_dtype == ("int8" if c8 else TQ), f"{name}: wrong per-layer cache dtype")
        require(bool(idx.enable_sparse_li_c8) == li8 and not idx.enable_sparse_li_c4, f"{name} wrong LI route")
        for attr in ("sparse_li_fake_quant_mode", "sparse_li_int4_mode"):
            require(getattr(idx, attr, "disabled") == "disabled", f"{name} unexpected {attr}")
        prep = str(impl.preprocess_type)
        require(
            route in ("stock", "c8") or getattr(impl.preprocess_type, "name", prep).split(".")[-1] == "NATIVE",
            f"{name} unexpected preprocessing {prep}",
        )
        rec = {"layer": i, "sfa": route, "li": "int8" if li8 else "bf16", "prepare": prep}
        rec["main"] = describe(
            layer.kv_cache,
            [("torch.int8", width)] if width else [("torch.bfloat16", 512), ("torch.bfloat16", 64)],
            name,
        )
        expected = [("torch.int8", 128), ("torch.float16", 1)] if li8 else [("torch.bfloat16", 128)]
        rec["index"] = describe(idx.k_cache.kv_cache, expected, idx.k_cache.prefix)
        sizes = {tuple(shape[:2]) for _, shape in rec["main"] + rec["index"]}
        require(len(sizes) == 1, f"{name}: inconsistent paging {sizes}")
        records[i] = rec
    require(set(records) == set(ALL), f"expected 78 SFA layers; missing {sorted(set(ALL) - set(records))}")
    return [records[i] for i in ALL]
