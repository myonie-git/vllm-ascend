import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import review_mech
from layerlab import cli, dynamic, joint, policy, ppl, runtime


def ranking(seed):
    top = [[(seed + i + j) % 128 for j in range(32)] for i in range(policy.N)]
    return dict(
        top=top,
        top_sha=runtime.fingerprint(top),
        mass8=[0.9] * policy.N,
        replay_max_rel_l2=0.001,
        elapsed=0.5,
        seconds=0.2,
    )


def small_rows():
    return [ppl.Sample(f"doc{i}", [1] * 128 + [2] * 256, 128, "test") for i in range(4)]


class TestDynamic(unittest.TestCase):
    def test_masks_freeze_and_shuffle(self):
        rows = small_rows()
        bank = {r.key: ranking(2 + i) for i, r in enumerate(rows)}
        make = dynamic.planner_for(rows, bank)
        plans = {a.name: make(a, rows[0], 1) for a in dynamic.MAIN + dynamic.WIDE}
        self.assertEqual(plans["static1"]["slots"], [0])
        self.assertEqual(plans["recent8"]["slots"], [0, *range(121, 128)])
        self.assertEqual(plans["dynamic8"]["layer_slots"][0], list(range(2, 10)))
        self.assertEqual(plans["dynamic1"]["layer_slots"][1], [3])
        self.assertEqual(plans["hybrid8"]["layer_slots"][0], [0, *range(2, 9)])
        donor = dynamic.donors(rows)[rows[0].key]
        other = next(r for r in rows if r.key == donor)
        hybrid = next(a for a in dynamic.MAIN if a.name == "hybrid8")
        self.assertEqual(plans["shuffle8"]["layer_slots"], make(hybrid, other, 2)["layer_slots"])
        for arm in (*dynamic.MAIN[2:], *dynamic.WIDE):
            plan = plans[arm.name]
            k = 32 if arm.name.endswith("32") else 8 if arm.name.endswith("8") else 1
            self.assertEqual(plan["mode"], "c8")
            self.assertEqual(joint.cells(plan), policy.N * k)
            self.assertEqual(dict(plan, rep=3), make(arm, rows[0], 3))
            for hits in plan.get("layer_slots", [plan["slots"]]):
                self.assertEqual(len(set(hits)), k)
                self.assertTrue(all(0 <= p < 128 for p in hits))
        with self.assertRaisesRegex(ValueError, "distinct"):
            dynamic.donors(rows[:1])

    def test_third_pass_csv_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = [
                dict(id="a", rep=str(i), arm=a, corpus="test", nll=v, tail256=v)
                for i in range(1, 4)
                for a, v in (("static8", "1.5"), ("hybrid8", "1.25"))
            ]
            joint.paired(root, records, "paired3", cluster=True)
            self.assertIn("hybrid8 minus static8,1,-0.25", (root / "contrasts.csv").read_text())

    def test_history_only_and_tp_audit(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            args = Obj(tp=2, port=9999, timeout=20, split_until=2e10)
            row = small_rows()[0]
            disagree = False

            def fetch(port, route, request, timeout):
                self.assertEqual(request["prompt"], [1] * 128)
                self.assertNotIn("prompt_logprobs", request)
                plan = json.loads((root / "active.json").read_text())
                self.assertEqual((plan["n"], plan["queries"]), (128, 64))
                chunks = [dict(selected=64, count=64, touched=list(policy.ALL))] * 2
                for i in range(2):
                    info = ranking(i if disagree else 0)
                    runtime.write_json(
                        root / f"probe-{i}.json", dict(plan=plan, layers=78, chunks=chunks, observation=info)
                    )
                return dict(usage=dict(prompt_tokens=128))

            with patch("layerlab.ppl.fetch", side_effect=fetch) as f:
                bank = {}
                params = ([row], root / "cache", "model", args, root)
                self.assertTrue(dynamic.collect_bank(*params, bank, allow_probe=True))
                row.ids[-1] = 42
                self.assertTrue(dynamic.collect_bank(*params, {}, allow_probe=False))
                self.assertEqual(f.call_count, 1)
                disagree = True
                with self.assertRaisesRegex(ValueError, "disagree"):
                    dynamic.observe(row, "model", args, root)
                row.ids[0] = 0
                with self.assertRaisesRegex(ValueError, "Changed history"):
                    dynamic.collect_bank(*params, {}, allow_probe=True)
            broken = bank[row.key]
            broken["top"][0][-1] = row.start
            with self.assertRaisesRegex(ValueError, "distinct"):
                dynamic.validate(broken, row.start)

    def test_only_aggregate_review(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "main2").mkdir()
            for name in ("summary.csv", "selection.csv", "by_doc.csv", "active.json", "server.log"):
                (root / "main2" / name).touch()
            review_mech.review_dawn(root, root / "review", dynamic=True)
            self.assertEqual({p.name for p in (root / "review").rglob("*.*")}, {"summary.csv", "selection.csv"})

    def test_cli(self):
        for suite in policy.DYNAMIC:
            args = [
                "lab.py",
                "run",
                "--suite",
                suite,
                "--data",
                "d",
                "--model",
                "m",
                "--out",
                "out",
                "--agent-data",
                "a",
                "--until",
                "2026-12-18T09:00+08:00",
            ]
            with patch.object(sys, "argv", args):
                options = cli.arguments()
            self.assertEqual(options.profiles, [suite])
            self.assertTrue(policy.make_case(suite)["fake"])
            for flags in (args[:-2], args + ["--graph"], args + ["--repeats", "2"]):
                with (
                    patch.object(sys, "argv", flags),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    cli.arguments()
