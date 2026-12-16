import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import overnight
import review_mech
from layerlab import cli, joint, policy, ppl, runtime


class TestJoint(unittest.TestCase):
    def test_review_only_joint_csv(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            results = root / "joint-wiki"
            results.mkdir()
            for name in ("summary.csv", "private.csv", "active.json", "server.log"):
                (results / name).touch()
            review_mech.review(root, None, root / "review", joint=True)
            self.assertEqual(list((root / "review").rglob("*.*")), [root / "review/joint-wiki/summary.csv"])

    def test_scope_and_budget(self):
        self.assertEqual([len(a) for a in joint.ARMS.values()], [16, 30, 8, 10, 7])
        for name, arms in joint.ARMS.items():
            self.assertEqual(len({a.name for a in arms}), len(arms))
            case = policy.make_case(name)
            self.assertTrue(case["fake"] and case["instrument"])
            self.assertEqual(case["sfa_int8"], [])
        sample = ppl.Sample("wiki", list(range(2048)))
        plans = {a.name: joint.plan_for(a, sample, 1) for a in joint.WIKI}
        self.assertEqual(plans["core-first8"]["layers"], [10, 11, 12])
        self.assertEqual(joint.cells(plans["core-first8"]), 24)
        self.assertEqual(joint.cells(plans["all-first8"]), 78 * 8)
        self.assertEqual(joint.cells(plans["fake"]), 0)
        self.assertEqual(joint.cells(plans["clean"]), 78 * 2048)
        self.assertEqual(plans["all-random8"]["slots"], plans["core-random8"]["slots"])
        window = ppl.Sample("a", [1] * 384, 128, "wiki")
        random = joint.plan_for(joint.CONTROLS[0], window, 1)["slots"]
        self.assertEqual(len(set(random)), 8)
        self.assertLess(max(random), 128)
        self.assertEqual({a.positions for a in joint.SCAN if a.name.startswith("core-pos")}, {(i,) for i in range(8)})

    def test_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = joint.plan_for(joint.KEY[1], ppl.Sample("x", [1] * 2048), 1)
            first = dict(count=1024, selected=8, touched=[10, 11, 12])
            rest = dict(count=1024, selected=0, touched=[])
            receipt = dict(plan=plan, layers=78, chunks=[first, rest])
            runtime.write_json(root / "probe-0.json", receipt)
            with self.assertRaises(FileNotFoundError):
                joint.check_receipts(root, plan, 2)
            joint.check_receipts(root, plan, 1)
            receipt["chunks"] = [first, first]
            runtime.write_json(root / "probe-0.json", receipt)
            with self.assertRaisesRegex(RuntimeError, "Wrong joint mask"):
                joint.check_receipts(root, plan, 1)

    def test_queue(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args = Obj(
                out=Path(tmp),
                stages=["joint-night"],
                model="model",
                data="data",
                previous=None,
                dry_run=False,
                hours=9,
                reserve_minutes=30,
            )

            def launch(cmd, **_):
                name = cmd[cmd.index("--suite") + 1]
                self.assertIn("--split-until", cmd)
                self.assertEqual(cmd[cmd.index("--profiles") + 1], name)
                self.assertEqual(cmd[cmd.index("--repeats") + 1], "2" if name == "joint-wiki" else "1")
                folder = args.out / name / name
                folder.mkdir(parents=True)
                (folder / "done.json").touch()

            with patch("overnight.subprocess.run", side_effect=launch) as run:
                overnight.queue(args)
                overnight.queue(args)
                self.assertEqual(run.call_count, 4)
                self.assertFalse((args.out / "joint-smoke").exists())
            argv = ["lab.py", "run", "--data", "d", "--model", "m", "--out", "o", "--suite", "joint-wiki"]
            with patch.object(sys, "argv", argv + ["--repeats", "2"]):
                self.assertEqual(cli.arguments().profiles, ["joint-wiki"])
            with (
                contextlib.redirect_stderr(io.StringIO()),
                patch.object(sys, "argv", argv + ["--graph"]),
                self.assertRaises(SystemExit),
            ):
                cli.arguments()

    def test_report_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            args = Obj(tp=1, port=123, timeout=10, repeats=1, split_until=None)
            rows = [ppl.Sample(k, [1] * 384, 128, "c4") for k in ("a", "b")]
            call = ("joint-smoke", root / "joint-smoke", "model", rows, args, root)
            seen = []

            def fetch(*_):
                plan = json.loads((root / "active.json").read_text())
                seen.append(plan["arm"])
                if len(seen) == 3:
                    args.split_until = 0
                slots = plan["slots"]
                selected = plan["n"] if slots is None else len(slots)
                receipt = dict(count=plan["n"], selected=selected, touched=plan["layers"])
                runtime.write_json(root / "probe-0.json", dict(plan=plan, layers=78, chunks=[receipt]))
                value = {"clean": -1, "fake": -3}.get(plan["arm"], -1.5)
                lp = [None] * 128 + [{"1": dict(logprob=value, rank=1)}] * 256
                return dict(usage=dict(prompt_tokens=384), choices=[dict(prompt_logprobs=lp)])

            with patch("layerlab.ppl.fetch", side_effect=fetch):
                self.assertFalse(joint.measure(*call))
                self.assertEqual(len(seen), 3)
                self.assertEqual(len((root / "summary.csv").read_text().splitlines()), 2)
                args.split_until = None
                self.assertTrue(joint.measure(*call))
                self.assertEqual(len(seen), len(rows) * len(joint.SMOKE))
                with (root / "summary.csv").open() as f:
                    results = {item["arm"]: item for item in csv.DictReader(f)}
                self.assertEqual(float(results["core-first8"]["gap_closed_pct"]), 75)
                self.assertEqual(float(results["only-core-first8"]["gap_lost_pct"]), 25)
                self.assertIn("core-c8-first8 minus core-first8", (root / "contrasts.csv").read_text())
                rows[0].ids[1] = 4
                with self.assertRaisesRegex(ValueError, "changed"):
                    joint.measure(*call)
