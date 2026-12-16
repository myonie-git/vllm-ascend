import contextlib
import io
import json
import math
import socket
import sys
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import analyze
from layerlab import audit, cli, policy, ppl, runtime


def view(dtype, width):
    return Obj(dtype="torch." + dtype, shape=(3, 128, 1, width))


class Impl:
    pass


def context(mask):
    data = {}
    for i in policy.ALL:
        prefix = f"model.layers.{i}.self_attn"
        c8 = i in mask
        li = i in policy.LI8
        iv = [view("int8", 128), view("float16", 1)] if li else [view("bfloat16", 128)]
        impl = Impl()
        impl.enable_sparse_sfa_c8 = c8
        impl.enable_sparse_sfa_turboquant = not c8
        impl.kv_cache_dtype = "int8" if c8 else policy.TQ
        impl.indexer = Obj(
            k_cache=Obj(prefix=prefix + ".indexer.k_cache", kv_cache=tuple(iv)),
            enable_sparse_li_c8=li,
            enable_sparse_li_c4=False,
        )
        impl.layer_name = prefix + ".attn"
        impl.turboquant = None if c8 else object()
        impl.sfa_qsfa_packed_kv_head_dim = 656 if c8 else 386
        impl.preprocess_type = "PROLOG_V3" if c8 else "NATIVE"
        data[impl.layer_name] = Obj(impl=impl, kv_cache=(view("int8", 656 if c8 else 386),))
    return data


class TestProbe(unittest.TestCase):
    def test_protocol(self):
        for name in policy.PROFILES:
            cmd = runtime.command("/model", policy.make_case(name), 8020, False, 202752, 16, 1024)
            cfg = json.loads(cmd[cmd.index("--additional-config") + 1])
            self.assertEqual(cfg["sparse_li_c8_layer_ids"], list(range(5, 74)))
            self.assertEqual(cmd[cmd.index("--attention_config.indexer_kv_dtype") + 1], "int8")
            expected = "int8" if name == "c8" or name.startswith("mix-") else "auto"
            if name == "real":
                expected = "turboquant_4bit_nc"
            self.assertEqual(cmd[cmd.index("--kv-cache-dtype") + 1], expected)
            self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], "1024")

    def test_source_compatibility(self):
        with self.assertRaisesRegex(ValueError, "per-layer"):
            runtime.mixed_source(b"unknown")
        with self.assertRaises(ValueError):
            runtime.route_source(b"unknown")
        for name in runtime.COMPAT:
            local = b"sparse_li_c8_layer_ids = [5, 6]\nlocal_extra_field = True\n"
            self.assertEqual(runtime.compat_source(name, local), local)

    def test_binding(self):
        for name in policy.PROFILES:
            data = context(policy.make_case(name)["sfa_int8"])
            for i, layer in enumerate(data.values()):
                impl = layer.impl
                route = policy.layer_route(name, i)
                if route not in ("real", "c8"):
                    impl.turboquant = object() if route.startswith(("fake", "keep-", *policy.PROBES)) else None
                    impl.enable_sparse_sfa_turboquant = False
                    impl._ppl_route = route if name != "stock" else None
                    impl.sfa_qsfa_packed_kv_head_dim = 0
                    layer.kv_cache = (view("bfloat16", 512), view("bfloat16", 64))
                idx = impl.indexer
                impl.indexer = Obj(impl=idx, k_cache=idx.k_cache)
            audit.inspect_layers(data, Impl, name)
            data["model.layers.15.self_attn.attn"].impl.indexer.impl.enable_sparse_li_c8 = False
            with self.assertRaisesRegex(RuntimeError, "wrong LI"):
                audit.inspect_layers(data, Impl, name)

    def test_native_layers(self):
        expected = {
            "a": (0, 2),
            "b": (3, 5),
            "c": (6, 8),
            "d": (9, 12),
            "e": (0, 4),
            "f": (0, 8),
            "g": (0, 12),
            "h": (0, 25),
        }
        for letter, (first, last) in expected.items():
            name = "mix-" + letter
            case = policy.make_case(name)
            self.assertFalse(case["fake"] or case["instrument"])
            self.assertEqual(case["sfa_int8"], list(range(first, last + 1)))
            self.assertEqual(sorted(case["sfa_int8"] + case["sfa_tq4"]), list(range(78)))
            self.assertEqual(case["sfa_bytes_per_token"], 386 * 78 + (last - first + 1) * 270)
        self.assertEqual(policy.make_case("mix-tq4")["sfa_tq4"], list(range(78)))
        data = context(range(13))
        audit.inspect_layers(data, Impl, "mix-g")
        data["model.layers.13.self_attn.attn"].kv_cache = (view("int8", 656),)
        with self.assertRaisesRegex(RuntimeError, "386"):
            audit.inspect_layers(data, Impl, "mix-g")
        with self.assertRaisesRegex(RuntimeError, "packed flags"):
            audit.inspect_layers(context(range(12)), Impl, "mix-g")

    def test_d_masks(self):
        names = ("mix-d", "mix-tq4", *policy.D_SINGLE, *policy.D_LEAVE, *policy.D_PAIRS)
        self.assertEqual(len(names), 16)
        self.assertEqual(
            {policy.MIXED[name] for name in names},
            {mask for k in range(5) for mask in combinations(range(9, 13), k)},
        )
        for i in range(9, 13):
            self.assertEqual(policy.MIXED[f"mix-only-{i}"], (i,))
            self.assertNotIn(i, policy.MIXED[f"mix-drop-{i}"])
        for lo, hi in ((0, 3), (5, 8), (9, 12), (13, 16), (40, 43), (74, 77)):
            case = policy.make_case(f"mix-rev-{lo}-{hi}")
            self.assertEqual(case["sfa_tq4"], list(range(lo, hi + 1)))
            self.assertEqual(case["sfa_bytes_per_token"], 78 * 656 - 4 * 270)
        for lo, hi in ((9, 15), (9, 18), (9, 21), (9, 25), (13, 25)):
            case = policy.make_case(f"mix-high-{lo}-{hi}")
            self.assertEqual(case["sfa_int8"], list(range(lo, hi + 1)))
            self.assertEqual(case["sfa_bytes_per_token"], 78 * 386 + (hi - lo + 1) * 270)

    def test_parse(self):
        ids = [7, 10]
        response = {
            "usage": {"prompt_tokens": 2},
            "choices": [
                {"prompt_logprobs": [None, {"7": {"rank": 1, "logprob": -0.1}, "10": {"rank": 3, "logprob": -4.2}}]}
            ],
        }
        self.assertEqual(ppl.parse(ids, response), {"lp": [-4.2], "rank": [3], "top1": [7]})
        for bad in ([7, 22], [7]):
            with self.assertRaises(ValueError):
                ppl.parse(bad, response)
        response["choices"][0]["prompt_logprobs"][1]["10"]["logprob"] = math.nan
        with self.assertRaises(ValueError):
            ppl.parse(ids, response)

    def test_data_and_loopback(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            source = folder / "original"
            (source / "attention").mkdir(parents=True)
            (source / runtime.SFA).write_text("native")
            path = folder / "data.jsonl"
            path.write_text(
                "".join(
                    json.dumps({"id": f"ppl-wikitext2-{i:04d}", "prompt_token_ids": [i] * 2048}) + "\n"
                    for i in ppl.QUICK
                )
            )
            with self.assertRaises(ValueError):
                ppl.select(path, "wiki")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            out = folder / "out"
            argv = [
                "lab.py",
                "run",
                "--data",
                str(path),
                "--model",
                tmp,
                "--out",
                str(out),
                "--port",
                str(port),
                "--start-timeout",
                "10",
            ]
            stub = [sys.executable, str(runtime.KIT / "tests/stub_server.py"), str(port)]
            with (
                patch.object(runtime, "inspect_runtime", return_value=(source, {runtime.SFA: b"patch"}, {})),
                patch("layerlab.server.command", return_value=stub),
                patch.object(sys, "argv", argv),
            ):
                cli.main()
                self.assertFalse((out / "bf16").exists())
                self.assertFalse((out / "real").exists())
                self.assertEqual(len(list((out / "fake").glob("rep-*/items/*.json"))), 16)
                argv.extend(["--profiles", "bf16", "real"])
                cli.main()
                self.assertIn(str(math.exp(2)), (out / "summary.csv").read_text())
                self.assertIn("fake,1,real,1,wikitext2,8,1.0", (out / "pairs.csv").read_text())
                analyze.analyze(out, folder / "offline")
                self.assertIn("wikitext2,2,bf16", (folder / "offline" / "agreement.csv").read_text())
                self.assertEqual((source / runtime.SFA).read_text(), "native")
                for name, content in (("bf16", "patch"), ("fake", "patch"), ("real", "native")):
                    run = next((out / name).glob("session-*"))
                    self.assertEqual((run / "runtime/vllm_ascend" / runtime.SFA).read_text(), content)
                argv.append("--resume")
                cli.main()
                argv.extend(["--chunk", "2048"])
                with self.assertRaisesRegex(ValueError, "Changed model"):
                    cli.main()
