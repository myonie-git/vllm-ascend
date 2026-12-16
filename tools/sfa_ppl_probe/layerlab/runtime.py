"""Create an isolated, process-local view of an existing offline installation."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
from pathlib import Path

from .policy import LI8, PACKED_PROFILES, PROBES, N

KIT = Path(__file__).resolve().parent.parent
SFA = "attention/sfa_v1.py"
COMPAT = json.loads((KIT / "layerlab/compat.json").read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def write_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def compat_source(name, data):
    recipe = COMPAT[name]
    # Old line-number patches apply only to the original image, never to a site's own LI changes.
    if digest(data) != recipe["base"]:
        return data
    lines = data.decode().splitlines(keepends=True)
    for start, count, new in reversed(recipe["hunks"]):
        lines[start : start + count] = [line + "\n" for line in new]
    result = "".join(lines).encode()
    if digest(result) != recipe["patched"]:
        raise ValueError(f"Compatibility patch failed hash check: {name}")
    return result


def mixed_source(source):
    """Select the native format before the constructor sizes the packed slot and prepares weights."""
    lines = source.decode().splitlines(keepends=True)
    first = "        self.enable_sparse_sfa_turboquant = "
    second = "        self.enable_sparse_sfa_c8 = "
    pairs = [i for i, line in enumerate(lines[:-1]) if line.startswith(first) and lines[i + 1].startswith(second)]
    if len(pairs) != 1:
        raise ValueError("Cannot locate the per-layer SFA dtype selection in AscendSFAImpl")
    i = pairs[0]
    # Both the older runner (per-impl flags) and newer MLA spec (also kv_cache_dtype)
    # retain their own cache allocation, preprocessing and attention implementations.
    lines[i : i + 2] = [
        """        from layerlab.policy import TQ, layer_id
        from sfa_case import HIGH_LAYERS
        self.enable_sparse_sfa_c8 = layer_id(self.layer_name or self.indexer.k_cache.prefix) in HIGH_LAYERS
        self.enable_sparse_sfa_turboquant = not self.enable_sparse_sfa_c8
        self.kv_cache_dtype = "int8" if self.enable_sparse_sfa_c8 else TQ
"""
    ]
    result = "".join(lines).encode()
    compile(result, SFA, "exec")
    return result


def route_source(source, *, probe=False):
    """Instrument the installed constructor and writer, never the shared installation."""
    text = source.decode()

    def replace_once(before, after):
        nonlocal text
        if text.count(before) != 1:
            raise ValueError(f"Unknown SFA source near {before[:68]!r}. Do not change the installed package.")
        text = text.replace(before, after)

    init = "        self.turboquant = TurboQuantLatent() if self.enable_sparse_sfa_turboquant else None"
    replace_once(
        init,
        """        from sfa_case import PROFILE
        from layerlab.policy import RESTORE, layer_id, layer_route
        self._ppl_route = PROFILE
        if PROFILE in RESTORE:
            self._ppl_route = layer_route(PROFILE, layer_id(self.layer_name or self.indexer.k_cache.prefix))
        self.turboquant = TurboQuantLatent() if self._ppl_route != "bf16" else None""",
    )
    # Selected before weight packing, just as in native TQ4. All three controls share pre-processing.
    gate = "    def _fused_preprocess_type(self) -> PreprocessType | None:\n"
    replace_once(gate, gate + "        if self._ppl_route:\n            return None\n")
    warm = (
        "        if self.enable_sparse_sfa_turboquant:\n"
        "            assert self.turboquant is not None\n            # Build"
    )
    replace_once(warm, "        if self.turboquant is not None:\n            # Build")
    entry = """        if self.enable_sparse_sfa_turboquant:
            assert self.kv_a_layernorm is not None
            assert self.turboquant is not None
            return turboquant_kv_rmsnorm_rope("""
    replace_once(
        entry,
        """        if self._ppl_route:
            from layerlab.fake import decode, restore_tokens, write
            clean = [] if self._ppl_route.startswith("keep-") else None
            parts = turboquant_kv_rmsnorm_rope(
                kv_no_split, self.kv_a_layernorm.weight, cos, sin, self.kv_lora_rank,
                self.qk_rope_head_dim, turboquant=self.turboquant,
                epsilon=self.kv_a_layernorm.variance_epsilon, clean=clean,
            )
            if self._ppl_route == "bf16":
                latent, pe = parts
            else:
                latent, pe = decode(*parts, self.turboquant, rotated=self._ppl_route == "fake-rot")
                if clean is not None:
                    latent, pe = restore_tokens(latent, pe, clean, attn_metadata.positions)
            write(kv_cache, slots, latent, pe, DeviceOperator.scatter_cache)
            return None, None
"""
        + entry,
    )
    if probe:
        # Only the dedicated eager probe captures a clean/roundtrip pair on the same input.
        replace_once('clean = [] if self._ppl_route.startswith("keep-") else None', "clean = []")
        replace_once(
            "latent, pe = restore_tokens(latent, pe, clean, attn_metadata.positions)",
            """from layerlab.probe import choose
                    latent, pe = choose(self, clean, (latent, pe), attn_metadata.positions)""",
        )
        replace_once(
            "attn_output = self._v_up_proj(attn_output)",
            """from layerlab.probe import observe
            attn_output = observe(self, hidden_states, ql_nope, q_pe, topk_indices, attn_output)
            attn_output = self._v_up_proj(attn_output)""",
        )
    # BF16 reference takes the exact TQ4 writer intermediate before compress().
    pack = "    packed_bytes = get_tq_packed_bytes(kv_lora_rank)"
    keyword = "    turboquant: TurboQuantLatent,\n"
    replace_once(keyword, keyword + "    clean=None,\n")
    replace_once(
        pack,
        """    if turboquant is None:
        return k_nope.contiguous(), k_rope.contiguous()
    if clean is not None:
        clean.extend((k_nope, k_rope))
"""
        + pack,
    )
    attention = "        output = DeviceOperator.execute_sparse_flash_attention_process("
    replace_once(
        attention,
        """        if self._ppl_route == "fake-rot":
            ql_nope = self.turboquant.forward(ql_nope)
"""
        + attention,
    )
    # Do not depend on the name of the method that follows attention.
    end = text.index("\n        return output\n", text.index(attention))
    rotate = '\n        if self._ppl_route == "fake-rot":\n            output = self.turboquant.inverse(output)'
    return (text[:end] + rotate + text[end:]).encode()


def inspect_package(source):
    overrides = {name: compat_source(name, (source / name).read_bytes()) for name in COMPAT}
    overrides[SFA] = route_source((source / SFA).read_bytes())
    for path, code in overrides.items():
        compile(code, path, "exec")
    return overrides


def check_model(model):
    config = json.loads((model / "config.json").read_text())
    expected = dict(
        model_type="glm_moe_dsa", num_hidden_layers=N, index_head_dim=128, kv_lora_rank=512, qk_rope_head_dim=64
    )
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Unexpected model parameter {key}={config.get(key)!r}; expected {value}")
    quant = model / "quant_model_description.json"
    if b"W4A8_DYNAMIC" not in quant.read_bytes():
        raise ValueError("Expected a ModelSlim W4A8_DYNAMIC checkpoint.")
    weights = sorted(model.glob("*.safetensors"))
    if not weights or not all(f.is_file() and f.stat().st_size for f in weights):
        raise ValueError("No usable local safetensors files.")
    files = sorted([*model.glob("*.json"), *model.glob("*.jinja")])
    return {
        "metadata_sha256": {p.name: digest(p.read_bytes()) for p in files},
        "weight_inventory": fingerprint([(p.name, p.stat().st_size) for p in weights]),
        "weight_files": len(weights),
    }


def inspect_runtime(model):
    packages = {p: importlib.metadata.version(p) for p in ("vllm", "vllm-ascend", "torch", "torch-npu")}
    if not shutil.which("vllm") or not importlib.util.find_spec("cann_ops_nn"):
        raise ValueError("vllm CLI or cann_ops_nn not found in this environment.")
    source = Path(importlib.util.find_spec("vllm_ascend").origin).resolve().parent
    overrides = inspect_package(source)
    record = {
        "versions": packages,
        "model": check_model(model),
        "original_sources": {str(p.relative_to(source)): digest(p.read_bytes()) for p in sorted(source.rglob("*.py"))},
        "prepared_sha256": {name: digest(data) for name, data in overrides.items()},
        "kit_sha256": fingerprint(
            {p.name: digest(p.read_bytes()) for p in [KIT / "lab.py", *(KIT / "layerlab").glob("*.py")]}
        ),
    }
    record["source_fingerprint"] = fingerprint(record.pop("original_sources"))
    record["fingerprint"] = fingerprint(record)
    return source, overrides, record


def stage(source, overrides, case, run):
    """All writes target a new local run dir. Reuse installed shared libraries."""
    runtime = run / "runtime"
    runtime.mkdir()

    def local_copy(src, dst):
        if str(src).endswith(".py"):
            shutil.copyfile(src, dst)
        else:
            os.symlink(os.path.abspath(src), dst)
        return dst

    target = runtime / "vllm_ascend"
    if target.is_relative_to(source):
        raise ValueError("Choose an output directory outside the installed vllm_ascend package.")
    shutil.copytree(
        source, target, copy_function=local_copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
    )
    for name, code in overrides.items():
        if name == SFA and case["name"] in PACKED_PROFILES:
            (target / SFA).write_bytes(mixed_source((source / SFA).read_bytes()))
        elif name == SFA and case["name"] in PROBES:
            code = route_source((source / SFA).read_bytes(), probe=True)
            compile(code, SFA, "exec")
            (target / SFA).write_bytes(code)
        elif name != SFA or case["instrument"]:
            (target / name).write_bytes(code)
    (runtime / "sfa_case.py").write_text(
        f"HIGH_LAYERS = {tuple(case['sfa_int8'])!r}\nPROFILE = {case['name']!r}\n"
        f"SFA_SHA = {digest((target / SFA).read_bytes())!r}\n"
    )
    (run / "audit").mkdir()
    return runtime


def command(model, case, port, graph, max_len, tp, chunk):
    cfg = {"sparse_li_c8_layer_ids": list(LI8)}
    args = [
        "vllm",
        "serve",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        "glm51-" + case["name"],
        "--distributed-executor-backend",
        "mp",
        "--tensor-parallel-size",
        str(tp),
        "--enable-expert-parallel",
        "--seed",
        "1024",
        "--dtype",
        "bfloat16",
        "--quantization",
        "ascend",
        "--trust-remote-code",
        "--kv-cache-dtype",
        case["global_dtype"],
        "--attention_config.indexer_kv_dtype",
        "int8",
        "--additional-config",
        json.dumps(cfg, separators=(",", ":")),
        "--max-model-len",
        str(max_len),
        "--max-num-seqs",
        "32",
        "--max-num-batched-tokens",
        str(chunk),
        "--gpu-memory-utilization",
        "0.94",
        "--enable-chunked-prefill",
        "--no-enable-prefix-caching",
        "--generation-config",
        "vllm",
        "--reasoning-parser",
        "glm45",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "glm47",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
        "--worker-cls",
        "layerlab.worker.AuditedWorker",
    ]
    if graph:
        args.extend(
            [
                "--compilation-config",
                '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}',
            ]
        )
    else:
        args.append("--enforce-eager")
    return args


def server_env(runtime, run):
    env = os.environ.copy()
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        PYTHONDONTWRITEBYTECODE="1",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_PP_LAYER_PARTITION=str(N),
        VLLM_CACHE_ROOT=str(run / "vllm-cache"),
        TORCHINDUCTOR_CACHE_DIR=str(run / "inductor-cache"),
        PYTHONPATH=os.pathsep.join(filter(None, [str(runtime), str(KIT), env.get("PYTHONPATH")])),
    )
    return env
