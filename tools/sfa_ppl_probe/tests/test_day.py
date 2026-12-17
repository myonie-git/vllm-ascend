import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import prepare
import review_mech
from layerlab import cli, day, joint, policy, ppl


def synthetic_agents(path):
    """Shape-only stand-in for yesterday's conversations, with a distinct target per session."""
    with path.open("x") as f:
        for i in range(24):
            n = 8192 if i < 16 else 2048
            spans = [("assistant", 0, n - 128), ("user", n - 128, n)]
            row = next(prepare.windows("agent", i, [1] * n, [i + 2] * 256, [n], spans))
            f.write(json.dumps(row) + "\n")


class TestDay(unittest.TestCase):
    def test_masks(self):
        row = ppl.Sample("wiki", list(range(2048)), 1792, "wikitext2_h1792")
        plans = [joint.plan_for(a, row, 1) for a in day.MAIN]
        self.assertEqual([joint.cells(p) for p in plans], [78 * 2048, 0, 78, 624, 78, 624])
        self.assertEqual([p["mode"] for p in plans[-2:]], ["c8", "c8"])
        for i, arm in enumerate(day.REVERSE):
            plan = joint.plan_for(arm, row, 1)
            self.assertEqual((plan["slots"], plan["mode"]), ([i], "reverse"))
        skip = joint.plan_for(day.INTERACTION[-1], row, 1)
        self.assertEqual(skip["layers"], [10, 11])
        self.assertEqual(skip["slots"], list(range(1, 2048)))
        self.assertEqual(joint.cells(skip), 4094)

    def test_schedule(self):
        def frozen(*_):
            for corpus in ("wikitext2", "c4"):
                for i in range(48):
                    yield from prepare.windows(corpus, str(i), [i] * 1792, [i + 50] * 256, [1792])

        def books(*_):
            for corpus, count in (("pg19", 13), ("code", 16)):
                for doc in range(count):
                    for w in range(4):
                        for n in (2048, 8192):
                            cohort = f"{corpus}_h{n - 256}"
                            yield ppl.Sample(f"{cohort}-d{doc}-w{w}", [doc + w] * n, n - 256, cohort)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("prepare.frozen", side_effect=frozen),
            patch("layerlab.dawn.books", side_effect=books),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path = Path(tmp) / "agent.jsonl"
            synthetic_agents(path)
            rows = day.samples(SimpleNamespace(data=None, agent_data=path))
            self.assertEqual(len({r.key for r in rows}), 449)
            self.assertEqual({len(r.ids) - r.start for r in rows}, {256})
            batches = list(day.batches(rows))
            self.assertEqual(tuple(s[0] for s in batches), day.STAGES)
            self.assertEqual([len(g) * len(a) * rep for _, g, a, rep in batches], [2832, 270, 472, 672, 504])
            self.assertEqual(batches[0][1], batches[2][1])
            self.assertEqual([r.ids[0] for r in batches[3][1][::2]], list(range(0, 48, 2)))
            self.assertTrue(all(r.key.endswith("-w0") for r in batches[1][1] if not r.cohort.startswith("agent")))

    def test_shift32(self):
        prefix = list(range(1792))
        donor = list(range(2048, 2080))
        variants = dict(day.variants(prefix, donor))
        self.assertEqual(len(variants), 7)
        for cut in (512, 768):
            front = variants[f"front{cut}"]
            after = variants[f"after8_{cut}"]
            replace = variants[f"replace{cut}"]
            self.assertEqual(front[:32], donor)
            self.assertEqual(after[:40], prefix[:8] + donor)
            self.assertEqual(replace[:cut], prefix[:cut])
            self.assertEqual(replace[cut : cut + 32], donor)
            for changed in (front, after, replace):
                self.assertCountEqual(changed, prefix[:cut] + donor + prefix[cut + 32 :])
                self.assertEqual(changed[cut + 32 :], prefix[cut + 32 :])

    def test_interaction(self):
        rows = [
            dict(id="a", rep="1", corpus="wiki", arm=arm.name, nll=nll)
            for arm, nll in zip(day.INTERACTION, [1, 2, 3, 5, 2, 3, 4], strict=True)
        ]
        means = {c["contrast"]: c["mean"] for c in day.effects("interaction", rows)}
        self.assertEqual(means, {"I_full": 1, "I_skip0": 0, "I_full minus I_skip0": 1})
        with self.assertRaisesRegex(ValueError, "Missing arm"):
            list(day.effects("interaction", rows[:-1]))

    def test_reverse_endpoints_and_privacy(self):
        row = ppl.Sample("a", [1] * 2048, 1792, "wikitext2_h1792")
        prev = [
            dict(id=row.key, rep=rep, corpus=row.cohort, arm=arm, nll=value, tail256=value)
            for rep in ("1", "2")
            for arm, value in (("clean", "1"), ("fake", "3" if rep == "1" else "7"))
        ]
        refs = day.endpoints(prev, [row])
        with self.assertRaises(ValueError):
            day.endpoints(prev[1:], [row])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            target = root / "reverse"
            target.mkdir()
            value = dict(
                id="a",
                corpus=row.cohort,
                rep=1,
                n=2048,
                arm="only-pos0",
                mode="reverse",
                nll=2,
                tail256=2,
                scored=256,
                selected_cells=78,
            )
            joint.report(target, [value], refs)
            with (target / "summary.csv").open() as f:
                self.assertEqual(float(next(csv.DictReader(f))["gap_lost_pct"]), 50)
            (target / "server.log").touch()
            review_mech.review_dawn(root, root / "review", day=True)
            self.assertEqual([p.name for p in (root / "review").rglob("*.*")], ["summary.csv"])

    def test_deadline_and_inputs(self):
        args = ["lab.py", "run", "--suite", "joint-day", "--model", "model", "--data", "main", "--out", "run"]
        options = ["--agent-data", "agent", "--until", "2026-12-17T18:30:00+08:00"]
        with patch.object(sys, "argv", args + options):
            parsed = cli.arguments()
            self.assertEqual(parsed.profiles, [policy.DAY])
            self.assertEqual(parsed.split_until, parsed.until.timestamp() - 1800)
        for extra in (options[:2], options[2:], options + ["--graph"], options + ["--repeats", "2"]):
            with (
                patch.object(sys, "argv", args + extra),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                cli.arguments()
