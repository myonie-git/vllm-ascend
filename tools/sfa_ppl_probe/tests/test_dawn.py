import contextlib
import csv
import gzip
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import review_mech
from layerlab import cli, dawn, joint, policy, ppl


class TestDawn(unittest.TestCase):
    def test_resume_cluster_and_review(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            args = SimpleNamespace(repeats=1, split_until=None)
            rows = [ppl.Sample(f"pg19_h1792-d0-w{i}", [i] * 2048, 1792, "pg19_h1792") for i in range(2)]
            calls = []

            def score(sample, plan, *_):
                calls.append(plan)
                if len(calls) == 3:
                    args.split_until = 0
                nll = 1 if plan["arm"] == "clean" else 2
                return dict(
                    id=sample.key,
                    corpus=sample.cohort,
                    arm=plan["arm"],
                    rep=1,
                    n=2048,
                    mode=plan["mode"],
                    scored=256,
                    nll=nll,
                    tail256=nll,
                    selected_cells=joint.cells(plan),
                )

            case = (policy.DAWN, root / policy.DAWN, "model", rows, args, root)
            with patch("layerlab.joint.score", side_effect=score):
                self.assertFalse(dawn.measure(*case))
                self.assertFalse((root / "long2" / "done.json").exists())
                args.split_until = None
                self.assertTrue(dawn.measure(*case))
                self.assertTrue(dawn.measure(*case))
                self.assertEqual(len(calls), 2 * 2 * len(dawn.PUBLIC))
            review_mech.review_dawn(root, root / "review")
            self.assertFalse(list((root / "review").rglob("by_doc.csv")))
            with (root / "review" / "long2" / "contrasts.csv").open() as f:
                self.assertEqual({r["docs"] for r in csv.DictReader(f)}, {"1"})

    def test_book_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frozen.gz"
            ids = list(range(180000))
            with gzip.open(path, "wt") as dst:
                for corpus in ("pg19", "code"):
                    dst.write(json.dumps(dict(id=f"ppl-{corpus}-a", prompt_token_ids=ids)) + "\n")
            rows = list(dawn.books(path))
            self.assertEqual(len(rows), 20)
            self.assertEqual(len({row.key for row in rows}), len(rows))
            self.assertEqual({len(row.ids) - row.start for row in rows}, {256})
            self.assertEqual({tuple(row.ids[-256:]) for row in rows[:4]}, {tuple(ids[45000 - 256 : 45000])})
            self.assertEqual([r.ids[-1] for r in rows[:10] if len(r.ids) == 2048], [44999, 89999, 134999, 179999])
            self.assertEqual(
                [name for name, _, _ in dawn.batches(rows)], ["long2", "long8", "repeat", "long16", "long32"]
            )

    def test_location_not_content(self):
        original = list(range(1792))
        donor = list(range(2000, 2032))
        variants = dict(dawn.shifted(original, donor, donor[:8]))
        for n in (8, 32):
            insert, placebo = variants[f"insert{n}"], variants[f"placebo{n}"]
            self.assertCountEqual(insert, placebo)
            self.assertEqual(insert[n : n + 8], original[:8])
            self.assertEqual(placebo[:8], original[:8])
        for history in variants.values():
            self.assertEqual(len(history), len(original))
            self.assertEqual(history[-1024:], original[-1024:])

    def test_agent_scoring_and_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.jsonl"
            spans = [["assistant", 0, 8180], ["user", 8180, 8192]]
            data = dict(
                id="discard",
                prompt_token_ids=list(range(8448)),
                meta=dict(cohort="custom", score_from=8192, spans=spans),
            )
            path.write_text(json.dumps(data))
            short, long = dawn.agents(path)
            self.assertNotIn("discard", short.key)
            self.assertEqual(short.ids, long.ids[-2304:])
            for sample in (short, long):
                for arm in dawn.AGENT[2:]:
                    slots = joint.plan_for(arm, sample, 1)["slots"]
                    self.assertEqual(len(set(slots)), 8)
                    self.assertTrue(all(0 <= pos < sample.start for pos in slots))
            self.assertEqual(joint.history_slots(short, "user"), list(range(2040, 2048)))
            self.assertEqual(joint.history_slots(short, "turn"), [*range(4), *range(2036, 2040)])
            spans[-1][-1] += 1
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "contiguous"):
                list(dawn.agents(path))

    def test_deadline_and_previous_run(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            old = Path(tmp) / "old"
            argv = [
                "lab.py",
                "run",
                "--suite",
                policy.DAWN,
                "--model",
                "x",
                "--out",
                tmp,
                "--data",
                "d",
                "--after-joint",
                str(old),
                "--until",
                "2026-12-17T09:00:00+08:00",
            ]
            with patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
                cli.arguments()
            for stage in policy.JOINT[:-1]:
                dest = old / stage / stage
                dest.mkdir(parents=True)
                (dest / "done.json").touch()
            with patch.object(sys, "argv", argv):
                args = cli.arguments()
                self.assertEqual(args.split_until, args.until.timestamp() - 1800)
                self.assertEqual(args.profiles, [policy.DAWN])
            with patch.object(sys, "argv", argv[:-1] + ["2026-12-17T09:00"]), self.assertRaises(SystemExit):
                cli.arguments()

    def test_expired_wait_does_not_start_model(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            old = Path(tmp) / "old"
            old.mkdir()
            (old / "joint-night.json").touch()
            argv = [
                "lab.py",
                "run",
                "--suite",
                policy.DAWN,
                "--data",
                "d",
                "--model",
                "m",
                "--out",
                str(Path(tmp) / "new"),
                "--after-joint",
                str(old),
                "--wait-joint",
                "--until",
                "2026-12-17T09:00:00+08:00",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("layerlab.cli.dawn.samples", return_value=[ppl.Sample("x", [1, 2])]),
                patch("layerlab.cli.time.time", side_effect=[1, 2e9, 2e9]),
                patch("layerlab.cli.time.sleep") as sleep,
                patch("layerlab.cli.runtime.inspect_runtime") as load,
            ):
                cli.main()
                sleep.assert_called_once_with(30)
                load.assert_not_called()
                self.assertFalse((Path(tmp) / "new").exists())

    def test_paired_overlapping_docs(self):
        with tempfile.TemporaryDirectory() as tmp:

            def mock_rows(count, length, effect):
                return [
                    dict(corpus=f"agent_h{length}", id=f"agent_h{length}-d{doc}", arm=arm, nll=value)
                    for doc in range(count)
                    for arm, value in (("clean", length), ("fake", length + effect))
                ]

            root = Path(tmp)
            dawn.matched(root, {"agent2": mock_rows(5, 2048, 1), "agent8": mock_rows(2, 8192, 3)})
            with (root / "matched.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(int(row["docs"]), 2)
            self.assertEqual(float(row["mean"]), 2)
