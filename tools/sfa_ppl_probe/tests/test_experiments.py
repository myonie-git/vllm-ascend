import contextlib
import csv
import io
import json
import math
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import analyze
import match
import overnight
import prepare
from layerlab import cli, policy, ppl, probe, runtime


class Tokenizer:
    def token_to_id(self, s):
        return ord(s)

    def encode(self, s, **kwargs):
        return SimpleNamespace(ids=list(map(ord, s)))


class TestExperiments(unittest.TestCase):
    def test_constant_targets(self):
        prefix = list(range(1792))
        target = list(range(2000, 2256))
        results = list(prepare.windows("example", 0, prefix, target, prepare.HISTORY))
        for r, h in zip(results, prepare.HISTORY):
            self.assertEqual(r["meta"]["score_from"], h)
            self.assertEqual(r["prompt_token_ids"], prefix[-h:] + target)
        self.assertEqual(prepare.perturb([1, 44, 2], Tokenizer()), [1, 59, 2])
        with self.assertRaises(ValueError):
            list(prepare.windows("example", 0, [1], target, [2]))
        # The very first scored token is predicted by the last prefix token.
        resp = {
            "usage": {"prompt_tokens": 3},
            "choices": [{"prompt_logprobs": [None, None, {"9": {"logprob": -3, "rank": 1}}]}],
        }
        self.assertEqual(ppl.parse([7, 8, 9], resp, 2)["lp"], [-3])

    def test_restore_policy(self):
        groups = [policy.restored(name) for name in policy.LAYER_GROUPS]
        self.assertEqual(sum(groups, ()), policy.ALL)
        for name in policy.RESTORE:
            self.assertEqual(sum(policy.layer_route(name, i) == "bf16" for i in policy.ALL), 13)
        example = ppl.Sample("example", list(range(30)), 20, "sample", [("user", 1, 3)])
        keep, count = policy.token_plan("keep-user", example)
        self.assertTrue({1, 2}.issubset(keep))
        self.assertEqual(count, 2)
        for name in ("keep-user", "keep-random", "keep-recent"):
            keep, _ = policy.token_plan(name, example)
            self.assertEqual(len(set(keep)), 4)
            self.assertLess(max(keep), 20)
        with self.assertRaises(ValueError):
            policy.token_plan("keep-tool", example)

    def test_manual_edits_and_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data"
            path.write_text(
                json.dumps(
                    {
                        "history": [{"role": "user", "text": "user"}, {"role": "code", "text": "code"}],
                        "target": "x" * 256,
                    }
                )
            )
            ex = list(prepare.external(path, [6], Tokenizer(), "agent"))[0]
            self.assertEqual(ex["meta"]["spans"], [("user", 0, 2), ("code", 2, 6)])
            path.write_text(json.dumps({"prefixes": {"original": "old", "entity": "new"}, "target": "x" * 256}))
            a, b = list(prepare.external(path, [3], Tokenizer(), "edits"))
            self.assertEqual(a["prompt_token_ids"][3:], b["prompt_token_ids"][3:])

    def test_stats(self):
        self.assertAlmostEqual(analyze.correlations([1, 2, 3], [3, 2, 1])["spearman"], -1)
        self.assertEqual(list(analyze.ranks([3, 1, 1, 5])), [2, 0.5, 0.5, 3])
        self.assertIsNone(analyze.correlations([1, 1], [2, 3])["pearson"])
        self.assertIsNone(analyze.concentration([-1, 0])["top1_share_pct"])
        self.assertAlmostEqual(analyze.concentration([2, -5, 6])["top1_share_pct"], 75)
        self.assertAlmostEqual(dict(analyze.overlap([1, 2, 3], [3, 2, 1]))["top5_overlap_pct"], 0)
        bands = analyze.defaultdict(analyze.Stats)
        positions = analyze.defaultdict(analyze.Stats)
        a = dict(lp=[-0.001, -4, -3], rank=[1, 3, 1], top1=[1, 4, 2])
        b = dict(lp=[-1, -3, -4], rank=[2, 1, 0], top1=[2, 2, 2])
        d = []
        mean, streak = analyze.chunks({"score_from": 1023}, a, b, bands, positions, d)
        self.assertAlmostEqual(mean, 0.999 / 3)
        self.assertEqual(streak, 1)
        self.assertEqual((positions[7].count, positions[8].count), (1, 2))
        self.assertEqual((bands[4].lost, bands[0].gained, bands[0].ranked), (1, 1, 1))

    def test_match(self):
        with contextlib.redirect_stdout(io.StringIO()):
            rows = {
                ("wikitext2", 0): {"c8-r2": 1, "c8": 1, "c4li8": 3},
                ("c4", 1): {"c8-r2": 1.001, "c8": 1, "c4li8": 2},
                ("c4", 2): {"c8-r2": 1.005, "c8": 1, "c4li8": 4},
            }
            self.assertEqual(match.compare(rows, 0.01), (1, 1))

    def test_queue_budget(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args = SimpleNamespace(
                out=Path(tmp),
                previous=None,
                stages=["reference"],
                dry_run=False,
                hours=0.1,
                reserve_minutes=30,
                model="m",
                data="d",
            )
            with patch("overnight.subprocess.run") as run, patch("overnight.analyze.analyze") as report:
                overnight.queue(args)
                run.assert_not_called()
                args.hours = 8
                overnight.queue(args)
                self.assertEqual(run.call_count, 3)
                report.assert_called_once()

    def test_d_night_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args = SimpleNamespace(
                out=Path(tmp),
                previous=None,
                stages=["d-night"],
                dry_run=True,
                hours=9,
                reserve_minutes=30,
                model="m",
                data="d",
            )
            with patch("overnight.subprocess.run") as run, patch("overnight.make_windows", return_value="w"):
                overnight.queue(args)
                run.assert_not_called()
                self.assertEqual(list(args.out.iterdir()), [])
                args.dry_run = False
                with patch("overnight.time.time", return_value=1000):
                    overnight.queue(args)
                commands = [call.args[0] for call in run.call_args_list]
                names = [cmd[cmd.index("--profiles") + 1] for cmd in commands]
                self.assertEqual(len(commands), 36)
                self.assertEqual(names[-1], "probe")
                self.assertEqual(names[:5], ["mix-d", "c8", "real", "mix-h", "mix-g"])
                self.assertEqual(names[5:9], ["mix-d", "c8", "real", "mix-tq4"])
                self.assertEqual(names[13], "mix-rev-9-12")
                self.assertEqual(len(set(names[5:-1])), 30)
                for i, cmd in enumerate(commands):
                    self.assertIn("--resume", cmd)
                    self.assertEqual(cmd[cmd.index("--data") + 1], "w" if i < 5 else "d")
                    self.assertEqual(cmd[cmd.index("--repeats") + 1], "1" if i < 5 or i == 35 else "2")
                run.reset_mock()
                with patch("overnight.time.time", return_value=1000 + 510 * 60):
                    overnight.queue(args)
                run.assert_not_called()
                args.stages = ["mix-scan"]
                overnight.queue(args)
                self.assertEqual(run.call_count, 7)

    def test_factorial_d(self):
        # Only the pair 9+10 has a joint benefit. Its gain should be split equally.
        rows = []
        for name, mask in policy.MIXED.items():
            loss = 6 - (9 in mask) - 2 * ({9, 10} <= set(mask))
            rows.append(dict(profile=name, rep=1, corpus="wiki", nll=loss))
        effects = ppl.d_effects(rows)
        self.assertEqual([x["single_gain_nll"] for x in effects], [1, 0, 0, 0])
        self.assertEqual([x["drop_cost_nll"] for x in effects], [3, 2, 0, 0])
        self.assertEqual([x["shapley_gain_nll"] for x in effects], [2, 1, 0, 0])
        incomplete = [row for row in rows if row["profile"] != "mix-tq4"]
        incomplete.append(dict(profile="mix-tq4", rep=2, corpus="wiki", nll=0))
        for row in ppl.d_effects(incomplete):
            self.assertEqual(row["completed_masks"], 15)
            self.assertIsNone(row["single_gain_nll"])
            self.assertIsNone(row["shapley_gain_nll"])

    def test_probe_receipts_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            run = Path(tmp)
            folder = run / "probe"
            folder.mkdir()
            samples = [ppl.Sample("test", [2] * probe.TOKENS)]
            args = SimpleNamespace(port=1, tp=2, timeout=10)
            phases = []

            def fetch(*_):
                plan = json.loads((run / "active.json").read_text())
                phases.append(plan["phase"])
                stats = [dict(layer=i, kv_rel_l2=0.1) for i in range(policy.N)]
                for rank in range(args.tp):
                    receipt = dict(plan=plan, layers=policy.N, stats=stats)
                    if rank == 1 and len(phases) == 2:
                        receipt["plan"] = {"phase": "clean", "id": "test"}
                    runtime.write_json(run / f"probe-{rank}.json", receipt)
                return {"usage": {"prompt_tokens": probe.TOKENS}}

            with patch("layerlab.ppl.fetch", side_effect=fetch):
                with self.assertRaisesRegex(RuntimeError, "rank 1"):
                    probe.measure("probe", folder, "mock", samples, args, run)
                self.assertFalse((folder / "test.json").exists())
                probe.measure("probe", folder, "mock", samples, args, run)
                probe.measure("probe", folder, "mock", samples, args, run)
                self.assertEqual(phases, ["clean", "repeat", "clean", "repeat", "fake"])
                self.assertEqual(len((run / "layer_stats.csv").read_text().splitlines()), policy.N + 1)
                samples[0].ids[0] = 3
                with self.assertRaisesRegex(ValueError, "identity"):
                    probe.measure("probe", folder, "mock", samples, args, run)

    def test_probe_separate_from_ppl(self):
        argv = ["lab.py", "run", "--data", "D", "--model", "M", "--out", "O"]
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in ("--suite probe --profiles mix-d", "--profiles probe", "--suite probe --graph"):
                with patch.object(sys, "argv", argv + flags.split()), self.assertRaises(SystemExit):
                    cli.arguments()
            with patch.object(sys, "argv", argv + ["--suite", "probe"]):
                args = cli.arguments()
                self.assertEqual((args.profiles, args.repeats), (["probe"], 1))

    def test_windows_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            source = root / "source"
            (source / "attention").mkdir(parents=True)
            (source / runtime.SFA).write_text(
                "class AscendSFAImpl:\n    def __init__(self):\n"
                "        self.enable_sparse_sfa_turboquant = False\n"
                "        self.enable_sparse_sfa_c8 = True\n"
            )
            data = root / "local.jsonl"
            samples = list(prepare.windows("agent", 0, [3] * 20, [9] * 256, [10, 20], [("user", 0, 20)]))
            data.write_text("".join(json.dumps(row) + "\n" for row in samples))
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = str(sock.getsockname()[1])
            out = root / "test"
            argv = [
                "lab.py",
                "run",
                "--suite",
                "windows",
                "--data",
                str(data),
                "--out",
                str(out),
                "--model",
                tmp,
                "--port",
                port,
                "--start-timeout",
                "12",
                "--profiles",
                "bf16",
                "fake",
                "real",
                "restore-0",
                "keep-user",
                "mix-g",
                "c8",
                "mix-tq4",
            ]
            stub = [sys.executable, str(runtime.KIT / "tests/stub_server.py"), port]
            with (
                patch.object(runtime, "inspect_runtime", return_value=(source, {runtime.SFA: b"patch"}, {})),
                patch("layerlab.server.command", return_value=stub),
                patch.object(sys, "argv", argv),
            ):
                cli.main()
                argv.append("--resume")
                cli.main()
            dest = root / "stats"
            analyze.analyze(out, dest)
            with (out / "summary.csv").open() as f:
                scores = list(csv.DictReader(f))
            self.assertEqual(len(scores), 16)
            with (out / "mixed.csv").open() as f:
                mixed = list(csv.DictReader(f))
            self.assertEqual(len(mixed), 4)
            for row in mixed:
                is_g = row["profile"] == "mix-g"
                self.assertEqual(int(row["sfa_bytes_per_token"]), 33618 if is_g else 30108)
                self.assertEqual(float(row["c8_gap_closed_pct"]), 50 if is_g else 0)
            staged = next((out / "mix-g").glob("session-*/runtime/vllm_ascend/attention/sfa_v1.py"))
            self.assertIn("in HIGH_LAYERS", staged.read_text())
            self.assertNotIn("in HIGH_LAYERS", (source / runtime.SFA).read_text())
            with (out / "recovery.csv").open() as f:
                recovery = list(csv.DictReader(f))
            self.assertEqual(len(recovery), 4)
            self.assertTrue(all(float(row["recovery_pct"]) == 0 for row in recovery))
            self.assertTrue(all(s["tokens"] == "256" for s in scores))
            self.assertAlmostEqual(float(scores[0]["ppl"]), math.e)
            with (dest / "confidence.csv").open() as f:
                bands = list(csv.DictReader(f))
            self.assertEqual(len(bands), 4)
            self.assertEqual(float(bands[0]["mean_delta_nll"]), 1)
            path = out / "real" / "rep-1" / "items" / "agent_h10-0.json"
            item = json.loads(path.read_text())
            item["input_sha256"] = "wrong"
            path.write_text(json.dumps(item))
            with self.assertRaisesRegex(ValueError, "identity"):
                analyze.analyze(out, dest)
