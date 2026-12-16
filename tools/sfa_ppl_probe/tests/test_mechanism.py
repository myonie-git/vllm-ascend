import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import overnight
import review_mech
from layerlab import policy, ppl, probe, runtime, split


class TestMechanism(unittest.TestCase):
    def test_review(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            stage = root / "m-wiki"
            stage.mkdir()
            records = [
                dict(id=doc, corpus="wiki", rep=rep, profile=name, nll=value)
                for doc in ("one", "two")
                for rep in (1, 2)
                for name, value in (("c8", 1), ("mix-rev-10", 1 + rep))
            ]
            ppl.export(stage / "by_doc.csv", records)
            (stage / "not-a-report.csv").touch()
            (stage / "server.log").touch()
            old = root / "old" / "d-wiki"
            old.mkdir(parents=True)
            (old / "d_effects.csv").touch()
            out = root / "review"
            review_mech.review(root, old.parent, out)
            self.assertEqual(list((out / "m-wiki").iterdir()), [out / "m-wiki/by_doc.csv"])
            self.assertTrue((out / "d-wiki/d_effects.csv").is_file())
            with (out / "contrasts.csv").open() as f:
                [row] = list(csv.DictReader(f))
                self.assertEqual((row["docs"], row["mean"], row["lo95"], row["hi95"]), ("2", "1.5", "1.5", "1.5"))
            ppl.export(stage / "by_doc.csv", records[:-1])
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                list(review_mech.paired("m-wiki", stage / "by_doc.csv"))

    def test_frozen_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Obj(out=Path(tmp), data="paired")
            rows = [{"id": f"{name}-{i}"} for name in ("wiki", "c4") for i in range(24)]
            with patch("overnight.prepare.frozen", return_value=rows):
                path = overnight.make_windows(args, matched=True)
                self.assertEqual([json.loads(s)["id"] for s in path.read_text().splitlines()[:2]], ["wiki-0", "c4-0"])
                rows[3]["id"] = "changed"
                with self.assertRaisesRegex(ValueError, "Matched input changed"):
                    overnight.make_windows(args, matched=True)

    def test_reverse(self):
        for name in (*policy.REVERSE_MORE, "mix-rev-9-12"):
            case = policy.make_case(name)
            bounds = list(map(int, name.split("-")[2:]))
            self.assertEqual(case["sfa_tq4"], list(range(bounds[0], bounds[-1] + 1)))
            self.assertFalse(case["instrument"] or case["fake"])
            self.assertEqual(case["sfa_bytes_per_token"], 51168 - len(case["sfa_tq4"]) * 270)

    def test_queue(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args = Obj(
                out=Path(tmp),
                previous=None,
                stages=["mech-night"],
                dry_run=False,
                hours=9,
                reserve_minutes=30,
                model="m",
                data="d",
            )
            with patch("overnight.subprocess.run") as run, patch("overnight.make_windows", return_value="matched"):
                overnight.queue(args)
                cmds = [call.args[0] for call in run.call_args_list]
                self.assertEqual(len(cmds), 21)
                for ix, cmd in enumerate(cmds):
                    self.assertEqual(cmd[cmd.index("--data") + 1], "d" if ix < 12 else "matched")
                    self.assertEqual(
                        cmd[cmd.index("--suite") + 1], "wiki" if ix < 12 else "windows" if ix < 20 else "split"
                    )
                    self.assertEqual("--split-until" in cmd, ix == 20)
                    self.assertIn("--resume", cmd)
                self.assertTrue((args.out / "mech-night.json").exists())
                self.assertFalse((args.out / "d-night.json").exists())

    def test_prefix(self):
        mass = [0.0] * split.HISTORY
        mass[20:28] = [1.0] * 8
        strategies = split.protection("x", mass)
        self.assertEqual(strategies["prefix"], list(range(20, 28)))
        self.assertEqual(strategies["recent"], list(range(760, 768)))
        for values in strategies.values():
            self.assertEqual(len(set(values)), 8)
            self.assertLess(max(values), split.HISTORY)
        with self.assertRaises(ValueError):
            split.protection("x", [0] * split.HISTORY)

    def test_matched_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            sample = dict(
                id="a", prompt_token_ids=[2] * probe.TOKENS, meta={"cohort": "c4", "score_from": split.HISTORY}
            )
            path.write_text(json.dumps(sample))
            self.assertEqual(split.samples(path)[0].start, 768)
            sample["meta"]["score_from"] -= 1
            path.write_text(json.dumps(sample))
            with self.assertRaises(ValueError):
                split.samples(path)

    def test_scoring_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            folder = root / "split"
            folder.mkdir()
            args = Obj(port=1, timeout=1, tp=2, split_until=0)
            sample = ppl.Sample("test", [2] * 1024, 768, "wiki")
            args_measure = ("split", folder, "model", [sample], args, root)
            self.assertFalse(split.measure(*args_measure))
            args.split_until = None

            def fetch(*_):
                plan = json.loads((root / "active.json").read_text())
                clean = plan["phase"] == "clean"
                for rank in range(2):
                    ids = (policy.ALL if not rank else split.ALL_RANKS) if clean else split.WATCH
                    rows = [dict(layer=i, score=rank) for i in ids]
                    if clean:
                        rows[ids.index(10)]["mass"] = [1.0] * 768
                    receipt = dict(plan=plan, layers=policy.N, stats=rows)
                    runtime.write_json(root / f"probe-{rank}.json", receipt)
                logprobs = [
                    {"2": dict(logprob=-2.0 if t >= 768 and t % 16 == 15 else -1.0, rank=1)} for t in range(1024)
                ]
                return dict(usage=dict(prompt_tokens=1024), choices=[dict(prompt_logprobs=logprobs)])

            with patch("layerlab.ppl.fetch", side_effect=fetch) as run:
                self.assertTrue(split.measure(*args_measure))
                self.assertTrue(split.measure(*args_measure))
                self.assertEqual(run.call_count, 18)
                with (root / "scores.csv").open() as f:
                    scores = list(csv.DictReader(f))
                self.assertEqual(len(scores), 18)
                self.assertEqual(float(scores[0]["nll_sampled"]), 2)
                self.assertEqual(float(scores[0]["nll_window"]), 1 + 1 / 16)
                with (root / "local.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 78)
                self.assertEqual(float(rows[10]["score"]), 0.5)
                self.assertEqual(float(rows[0]["score"]), 0)
                diffs = list(review_mech.paired("m-split", root / "scores.csv"))
                self.assertTrue(any(x["contrast"] == "K minus V at 10" for x in diffs))
                self.assertTrue(all(x["mean"] == 0 for x in diffs))
                sample.ids[0] = 1
                with self.assertRaises(ValueError):
                    split.measure(*args_measure)
