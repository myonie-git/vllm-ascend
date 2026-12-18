"""Offline numerical rehearsal, using a trusted source tree and the actual instrumented methods."""

import argparse
import ast
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import torch
from layerlab import day, dynamic, factor, importance, joint, joint_worker, policy, ppl, probe, replay, runtime, split


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def writer(x, centers):
    norm = (x.square().sum(-1) + 1e-16).sqrt()
    codes = torch.bucketize(x / norm[:, None], (centers[:-1] + centers[1:]) / 2, right=True)
    return (codes[:, ::2] | (codes[:, 1::2] << 4)).byte(), norm.half()


def scatter(dst, slots, values):
    for slot, value in zip(slots.flatten().tolist(), values):
        if slot >= 0:
            dst[slot] = value


def check_mixed(source):
    """Run native constructor selection, size helpers and attention dispatch with CPU stand-ins."""
    text = runtime.mixed_source((source / runtime.SFA).read_bytes())
    impl = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "AscendSFAImpl")
    methods = {n.name: n for n in impl.body if isinstance(n, ast.FunctionDef)}
    init = methods["__init__"].body
    start = next(i for i, n in enumerate(init) if isinstance(n, ast.ImportFrom) and n.module == "layerlab.policy")
    end = next(
        i for i, n in enumerate(init) if isinstance(n, ast.Assign) and getattr(n.targets[0], "attr", "") == "turboquant"
    )
    init_steps = init[start : end + 1]
    # The newer constructor also queries hardware capability for a separate C8 fast path.
    selected = [
        n
        for n in init_steps
        if not (isinstance(n, ast.Assign) and getattr(n.targets[0], "attr", "") == "use_glm_int8_qsfa")
    ]
    selector = compile(ast.Module(body=selected, type_ignores=[]), "mixed selector", "exec")
    utils = ast.parse((source / "attention/utils.py").read_bytes())
    names = {"get_sfa_qsfa_packed_head_dim", "get_tq_packed_bytes", "get_tq_fused_slot_bytes"}
    funcs = [n for n in utils.body if isinstance(n, ast.FunctionDef) and n.name in names]
    funcs.append(methods["_execute_sparse_flash_attention_process"])
    funcs[-1].decorator_list = []
    scope = dict(
        torch=torch,
        get_dtype_size=lambda t: torch.empty((), dtype=t).element_size(),
        SFA_QSFA_TILE_SIZE=128,
        kv_cache_dtype_str_to_dtype=lambda dtype, model: getattr(torch, dtype),
        TurboQuantLatent=lambda: Obj(inverse=lambda x: x),
        DeviceOperator=Obj(execute_sparse_flash_attention_process=lambda *a, **kw: "c8"),
    )
    exec("from __future__ import annotations\n" + ast.unparse(ast.Module(body=funcs, type_ignores=[])), scope)
    count = 0
    for name, mask in policy.MIXED.items():
        with patch.dict(sys.modules, {"sfa_case": Obj(HIGH_LAYERS=mask)}):
            for i in policy.ALL:
                prefix = f"model.layers.{i}.self_attn"
                layer = Obj(
                    layer_name=prefix if i % 2 else None,
                    indexer=Obj(k_cache=Obj(prefix=prefix + ".indexer.k_cache")),
                    vllm_config=Obj(cache_config=Obj(cache_dtype="int8"), model_config=None),
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    sfa_qsfa_tile_size=128,
                    _tq_rotate_query=lambda q, p: q,
                    _turboquant_sfa=lambda *a, **kw: ("real", None, None),
                )
                exec(selector, scope, {"self": layer})
                assert (layer.enable_sparse_sfa_c8, layer.enable_sparse_sfa_turboquant) == (i in mask, i not in mask)
                assert layer.kv_cache_dtype == ("int8" if i in mask else policy.TQ)
                assert layer.sfa_qsfa_packed_kv_head_dim == (656 if i in mask else 386)
                route = scope["_execute_sparse_flash_attention_process"](
                    layer, None, None, (None,), None, Obj(block_table=None), None, None
                )
                assert route == policy.layer_route(name, i)
                count += 1
    print(f"CPU_MIXED_PASS: {count} layer decisions, packed widths and dispatch (mock ops)")


def check_probe(source):
    compile(runtime.route_source((source / runtime.SFA).read_bytes(), probe=True), runtime.SFA, "exec")
    n = 7
    clean = (torch.randn(n, 512), torch.randn(n, 64))
    decoded = (clean[0] * 0.75, clean[1])
    q, pe = torch.randn(n, 2, 512), torch.randn(n, 2, 64)
    ids = torch.arange(n).expand(n, 1, n)
    exact = probe.local_errors(clean, clean, (q[-1], pe[-1]), ids[-1], 1 / 24)
    assert exact["attn_tv"] == exact["local_attn_rel_l2"] == 0
    layers = [
        Obj(layer_name=f"model.layers.{i}.attn", scale=1 / 24, local_num_heads=2, kv_lora_rank=512) for i in policy.ALL
    ]
    with tempfile.TemporaryDirectory() as tmp, patch.object(probe, "TOKENS", n):
        root = Path(tmp)
        case = Obj(__file__=str(root / "runtime/sfa_case.py"))
        with patch.dict(sys.modules, {"sfa_case": case}), patch.object(torch.distributed, "get_rank", return_value=0):
            for phase in probe.PHASES:
                runtime.write_json(root / "active.json", dict(id="synthetic", phase=phase))
                for layer in layers:
                    chosen = probe.choose(layer, clean, decoded, torch.arange(n))
                    assert chosen is (decoded if phase == "fake" else clean)
                    h = chosen[0]
                    probe.observe(layer, h, q, pe, ids, h[:, None].expand(-1, 2, -1))
        rows = json.loads((root / "probe-0.json").read_text())["stats"]
        assert len(rows) == policy.N
        for row in rows:
            assert row["repeat_hidden_rel_l2"] == row["repeat_attn_rel_l2"] == 0
            assert row["attn_tv"] > 0 and row["local_attn_rel_l2"] > 0
            assert all(abs(row[k] - 0.25) < 1e-5 for k in ("kv_rel_l2", "fake_hidden_rel_l2", "fake_attn_rel_l2"))
    print("CPU_PROBE_PASS: three passes, 78 layers, identical clean controls and known perturbation")


def check_split():
    """Run the actual worker hooks on synthetic data. No model, NPU or service."""
    n = probe.TOKENS
    pos = torch.arange(n)
    ids = pos.expand(n, 1, n)
    queries = torch.tensor(split.QUERIES)
    z, pe = torch.randn(n, 8), torch.randn(n, 2)
    q, qr = torch.randn(n, 2, 8), torch.randn(n, 2, 2)
    q_pair = q[queries], qr[queries]
    mask = replay.visible(ids[queries], queries, n)
    assert torch.equal(mask.sum(-1), queries + 1)
    clean, decoded = (z, pe), (z * 0.5, pe * 0.5)
    base, _, _, changes = replay.decompose(q_pair, clean, decoded, mask, 0.25)
    assert torch.allclose(changes["v"], -base / 2)
    assert torch.allclose(changes["kv"], (base + changes["k"]) / 2 - base)
    assert not torch.allclose(changes["k"], changes["v"])
    output = torch.zeros(n, 2, 8)
    output[queries] = base
    layers = [
        Obj(layer_name=f"model.layers.{i}.attn", scale=0.25, local_num_heads=2, kv_lora_rank=8, _ppl_route="split")
        for i in policy.ALL
    ]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        case = Obj(__file__=str(root / "runtime/sfa_case.py"))
        choices = {}
        for phase in split.PHASES:
            op, _, target = phase.partition("-")
            plan = dict(id="sample", phase=phase, keep=choices.get(op, []))
            runtime.write_json(root / "active.json", plan)
            with (
                patch.dict(sys.modules, {"sfa_case": case}),
                patch.object(torch.distributed, "get_rank", return_value=0),
            ):
                for i, layer in enumerate(layers):
                    actual = probe.choose(layer, clean, decoded, pos)
                    if plan["keep"] and i == 10:
                        assert torch.equal(torch.where((actual[0] == z).all(-1))[0], torch.tensor(plan["keep"]))
                    else:
                        assert actual is (decoded if op == "full" and target == str(i) else clean)
                    result = probe.observe(layer, z, q, qr, ids, output)
                    if op in changes and target == str(i):
                        assert torch.allclose(result[queries], base + changes[op])
                        assert torch.equal(result[: split.HISTORY], output[: split.HISTORY])
                    else:
                        assert result is output
            stats, keep = split.collect(root, plan, 1)
            if phase == "clean":
                choices = keep
                assert len(stats) == policy.N and stats[10]["replay_vs_bf16_rel_l2"] < 1e-6
    print("CPU_SPLIT_PASS: sparse causal scores, K/V separation, interventions, receipts and equal budgets")


def check_joint():
    """Exercise every joint policy with absolute positions and simulated INT8 blocks."""

    def block_quant(x, *, dst_type, row_block_size, col_block_size):
        assert (dst_type, row_block_size, col_block_size) == (torch.int8, 1, 128)
        scale = torch.tensor([1, 2, 3, 4], dtype=torch.float32).expand(len(x), 1, -1)
        return torch.ones_like(x, dtype=torch.int8), scale

    clean = (torch.full((32, 512), 9.0).bfloat16(), torch.full((32, 64), 7.0).bfloat16())
    decoded = tuple(torch.zeros_like(x) for x in clean)
    c8 = torch.arange(1, 5).repeat_interleave(128).bfloat16()
    sample = ppl.Sample("probe", list(range(64)), 56)
    other = ppl.Sample("other", list(range(64)), 56)
    bank = {
        r.key: {"top": [[(i * 7 + j + k) % 56 for j in range(32)] for i in policy.ALL]}
        for k, r in enumerate((sample, other))
    }
    planner = dynamic.planner_for([sample, other], bank)
    arms = (*joint.WIKI, *joint.SCAN, *day.MAIN, *day.REVERSE, *day.INTERACTION)
    plans = [(a, joint.plan_for(a, sample, 1)) for a in arms]
    plans.extend((a, planner(a, sample, 1)) for a in (*dynamic.MAIN, *dynamic.WIDE))
    masks = factor.masks_for([sample, other], [sample], bank)
    for name in (*factor.MAIN[1:], "core-only", "except-core"):
        plans.append((joint.Arm(name, mode="c8"), factor.plan_for(name, sample, 2, masks)))
    layers = [Obj(layer_name=f"model.layers.{i}.attn", _ppl_route="joint-wiki") for i in policy.ALL]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        case = Obj(__file__=str(root / "runtime/sfa_case.py"))
        with (
            patch.dict(sys.modules, {"sfa_case": case, "torch_npu": Obj(npu_dynamic_block_quant=block_quant)}),
            patch.object(torch.distributed, "get_rank", return_value=0),
        ):
            for arm, plan in plans:
                runtime.write_json(root / "active.json", plan)
                for start in (0, 32):
                    pos = torch.arange(start, start + 32)
                    keep = torch.ones(32, dtype=torch.bool)
                    if plan["slots"] is not None:
                        keep = torch.isin(pos, torch.tensor(plan["slots"]))
                    for i, layer in enumerate(layers):
                        latent, rope = probe.choose(layer, clean, decoded, pos)
                        mask = keep if i in arm.layers else torch.zeros_like(keep)
                        if "layer_slots" in plan:
                            mask = torch.isin(pos, torch.tensor(plan["layer_slots"][i]))
                        if arm.mode == "reverse":
                            mask = ~mask
                        expected = c8 if arm.mode == "c8" else clean[0]
                        assert torch.equal(latent, torch.where(mask[:, None], expected, decoded[0]))
                        assert torch.equal(rope, torch.where(mask[:, None], clean[1], decoded[1]))
                        probe.observe(layer, None, None, None, None, None)
                joint.check_receipts(root, plan, 1)
    print("CPU_JOINT_PASS: two chunks, factor templates, per-layer masks, reverse, INT8 scale and PE")


def check_importance():
    """Check causal exposure, sparse LI, split query windows, TP max and mean mass."""
    query = torch.zeros(2, 2, 4), torch.zeros(2, 2, 2)
    keys = torch.ones(4, 4), torch.zeros(4, 2)
    ids = torch.tensor([[0, 2, 3], [0, 3, -1]])
    scores, mass, error = importance.local_scores(query, keys, ids, torch.ones_like(query[0]), 1)
    assert scores.tolist() == [0.5, 0, 0.25, 0.5] and mass.tolist() == [0.5, 0, 0.25, 0.25] and not error
    variants, baseline, _ = importance.local_scores(query, keys, ids, torch.ones_like(query[0]), 1, controls=True)
    assert variants.tolist() == [scores.tolist(), [0.125, 0, 0.0625, 0.0625], [0.5, 0, 0.25, 0.25], [0.5, 0, 0, 0]]
    assert torch.equal(baseline, mass)

    def reduce(matrix, op, group):
        assert group == "cpu" and matrix.shape in ((policy.N, 72), (policy.N, 4, 72))
        if op == torch.distributed.ReduceOp.MAX:
            matrix[..., 42] = 0.9
        else:
            assert op == torch.distributed.ReduceOp.SUM
            matrix[:, 42] += 0.9
            matrix[:, 70] += 0.1

    layer = Obj(scale=1)
    plan = joint.plan_for(
        joint.Arm("rank-history", positions=None, mode="observe"), ppl.Sample("probe", list(range(72))), 1
    )
    plan.update(queries=64, tp=2, controls=True)
    tp = Obj(get_tp_group=lambda: Obj(cpu_group="cpu"))
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.dict(sys.modules, {"vllm.distributed": tp}),
        patch.object(torch.distributed, "get_world_size", return_value=2),
        patch.object(torch.distributed, "get_rank", return_value=0),
        patch.object(torch.distributed, "all_reduce", side_effect=reduce),
    ):
        root = Path(tmp)
        clean = torch.ones(40, 4), torch.zeros(40, 2)
        decoded = tuple(torch.zeros_like(x) for x in clean)
        ids = torch.tensor([0, 1, -1]).expand(40, 3)
        q, qr = torch.zeros(40, 2, 4), torch.zeros(40, 2, 2)
        output = torch.ones_like(q)
        for start in (0, 40):  # Last eight rows of the second chunk are padding.
            for i in policy.ALL:
                rows = joint_worker.choose_rows(
                    layer, root, 0, plan, i, clean, decoded, torch.arange(start, start + 40)
                )
                assert rows is clean
                assert joint_worker.finish(layer, q, qr, ids, output) is output
        result = json.loads((root / "probe-0.json").read_text())["observation"]
        assert all(row[:3] == [42, 0, 1] for row in result["top"])
        assert result["controls_sha"] == runtime.fingerprint(result["controls"])
        assert all(result["controls"][a] == result["top"] for a in policy.SCORE_CONTROLS)
        assert all(abs(v - 0.95) < 1e-6 for v in result["mass8"]) and not result["replay_max_rel_l2"]
    print("CPU_IMPORTANCE_PASS: causal exposure, padded chunks, TP reduction and stable ranking")


def check_history_delta():
    n = 16
    layer = Obj(scale=0.25, local_num_heads=2, kv_lora_rank=8)
    ids = torch.arange(n).expand(n, 1, n)
    z, pe = torch.randn(n, 8), torch.randn(n, 2)
    q, qr = torch.randn(n, 2, 8), torch.randn(n, 2, 2)
    mixed = z.clone()
    mixed[:8] *= 0.5
    mask = torch.ones(n, n, dtype=torch.bool).tril()
    clean_p = replay.weights(q, qr, z, pe, mask, layer.scale)
    mixed_p = replay.weights(q, qr, mixed, pe, mask, layer.scale)
    base = clean_p @ z
    for mode, target in (("k", mixed_p @ z), ("v", clean_p @ mixed), ("kv", mixed_p @ mixed)):
        plan = dict(n=n, slots=list(joint.FIRST), mode=mode)
        result, error = joint_worker.history_delta(layer, plan, ((z, pe), (z * 0.5, pe)), q, qr, ids, base)
        assert error < 1e-6 and torch.allclose(result, target, atol=1e-6)
    print("CPU_HISTORY_PASS: prefix-only score and value changes at all causal queries")


def exercise(source):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    check_mixed(source)
    check_probe(source)
    check_split()
    check_joint()
    check_importance()
    check_history_delta()
    path = source / "quantization/methods/kv_cache/turboquant"
    load("probe_tq", path / "__init__.py")
    codec = load("probe_tq.latent", path / "latent.py")
    codec._get_turbo_quant_op = lambda: writer
    text = runtime.inspect_package(source)[runtime.SFA]
    tree = ast.parse(text)
    impl = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendSFAImpl")
    methods = [
        n
        for n in impl.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("_fused_preprocess_type", "exec_kv", "_exec_kv_local", "_execute_sparse_flash_attention_process")
    ]
    methods += [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "turboquant_kv_rmsnorm_rope"]
    for n in methods:
        n.decorator_list = []

    def attend(_, q, pe, cache, *args, **kwargs):
        k, kr = cache
        s = (q.float() @ k.view(-1, 512).float().T + pe.float() @ kr.view(-1, 64).float().T) / 24
        return (s.softmax(-1) @ k.view(-1, 512).float()).bfloat16()

    scope = dict(
        torch=torch,
        get_tq_packed_bytes=lambda d: d // 2,
        DeviceOperator=Obj(scatter_cache=scatter, execute_sparse_flash_attention_process=attend),
        torch_npu=Obj(npu_rms_norm=lambda x, gamma, epsilon: (x, None), npu_interleave_rope=lambda x, c, s: x),
    )
    # Only compile selected functions from the local vLLM-Ascend installation, with CPU substitutes.
    exec("from __future__ import annotations\n" + ast.unparse(ast.Module(body=methods, type_ignores=[])), scope)
    x = torch.randn(7, 576).bfloat16()
    q = torch.randn(4, 512).bfloat16()
    pe = torch.randn(4, 64).bfloat16()
    slots = torch.tensor([1, 5, -1, 0, 7, 6, 3])
    valid = slots >= 0
    outputs = {}
    for name in ("bf16", "fake", "fake-rot"):
        tq = codec.TurboQuantLatent() if name != "bf16" else None
        layer = Obj(
            _ppl_route=name,
            enable_sparse_sfa_turboquant=False,
            enable_sparse_sfa_c8=False,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            num_kv_heads=1,
            turboquant=tq,
            kv_a_layernorm=Obj(weight=None, variance_epsilon=1e-5),
        )
        assert scope["_fused_preprocess_type"](layer) is None
        cache = [torch.zeros(2, 4, 1, w, dtype=torch.bfloat16) for w in (512, 64)]
        write_kv = scope.get("_exec_kv_local") or scope["exec_kv"]
        assert write_kv(layer, x, None, None, cache, slots, None) == (None, None)
        k, kr = [v.flatten(0, 2) for v in cache]
        assert not k[[2, 4]].count_nonzero() and not kr[[2, 4]].count_nonzero()
        if tq is None:
            expected = x[:, :512]
            expected_pe = x[:, 512:]
        else:
            packed = tq.compress(x[:, :512]).squeeze(1)
            codes = torch.stack((packed[:, :256] & 15, packed[:, :256] >> 4), dim=-1).flatten(1)
            scale = packed[:, 256:].contiguous().view(torch.float16).float()
            expected = tq.centroids.bfloat16()[codes.long()].float() * scale
            if name == "fake":
                expected = expected @ tq.rotation.T
            expected = expected.bfloat16()
            expected_pe = ((x[:, 512:].float() / scale).bfloat16().float() * scale).bfloat16()
        assert torch.equal(k[slots[valid]], expected[valid])
        assert torch.equal(kr[slots[valid]], expected_pe[valid])
        result = scope["_execute_sparse_flash_attention_process"](layer, q, pe, cache, None, None, None, None)
        outputs[name] = result.float()
        assert result.isfinite().all()
    gap = torch.linalg.norm(outputs["fake"] - outputs["fake-rot"]) / torch.linalg.norm(outputs["fake"])
    # Exercise actual masked writes at a nonzero chunk offset, then change the policy in the same worker.
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        case = Obj(__file__=str(root / "runtime/sfa_case.py"))
        layer._ppl_route = "keep-user"
        with patch.dict(sys.modules, {"sfa_case": case}), patch.object(torch.distributed, "get_rank", return_value=0):
            for req, keep in enumerate(([11, 16], [10, 13, 14])):
                runtime.write_json(root / "active.json", dict(n=17, keep=keep, request=req))
                metadata = Obj(positions=torch.arange(10, 17))
                write_kv(layer, x, None, None, cache, slots, metadata)
                pick = torch.isin(metadata.positions, torch.tensor(keep)).view(-1, 1)
                mixed = torch.where(
                    pick, x[:, :512], tq.inverse(tq.centroids.bfloat16()[codes.long()].float() * scale).bfloat16()
                )
                assert torch.equal(k[slots[valid]], mixed[valid])
                assert torch.equal(kr[slots[valid]], torch.where(pick, x[:, 512:], expected_pe)[valid])
                assert (root / "mask-0.json").exists()
    assert gap < 0.03, gap
    assert not torch.equal(outputs["bf16"], outputs["fake"])
    print(f"CPU_REHEARSAL_PASS (simulated NPU ops); fake vs fake-rot relative L2={gap:.5f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path, nargs="?")
    arg = p.parse_args()
    exercise(arg.source or Path(importlib.util.find_spec("vllm_ascend").origin).resolve().parent)
