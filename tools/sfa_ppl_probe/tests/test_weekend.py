import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import weekend_photo
from layerlab import cli, day, dynamic, factor, joint, policy, ppl, runtime, share, weekend
from layerlab import weekend_plan as wp
from layerlab import weekend_stats as stats


def row(c, index=0, suffix=""):
    n = int(c.split("_h")[1])
    return ppl.Sample(f"{c}-d{index:03}{suffix}", [index] * (n + 256), n, c)


def population():
    for c, n in (day.SHORT | day.LONG).items():
        width = 4 if n in (52, 64) else 1
        for i in range(n // width):
            for j in range(width):
                yield row(c, i, f"-w{j}")
            if c in ("code_h7936", "pg19_h7936"):
                yield row(c, i, "-wX")
    for i in range(48):
        yield row("c4_h1792", 48 + i, "-wX")
    for c in ("c4_h1792", "wikitext2_h1792"):
        for i in range(80):
            yield row(c, 100 + i, "-fresh")


class TestWeekend(unittest.TestCase):
    def test_share_validation_coverage(self):
        rows = list(population())
        old = {s.name: s for s in wp.stages(rows)}
        fresh, long, confirm = share.stages(rows)
        self.assertEqual([s.count for s in (fresh, long, confirm)], [5920, 1924, 960])
        self.assertEqual([s.probes for s in (fresh, long, confirm)], [160, 0, 0])
        self.assertEqual({r.key for r in old["fresh"].rows}, {r.key for r in fresh.rows})
        self.assertEqual({r.cohort for r in fresh.rows[:2]}, {"c4_h1792", "wikitext2_h1792"})
        self.assertEqual({r.key for r in old["validate"].rows}, {r.key for r in long.rows + confirm.rows})
        self.assertTrue(all(r.start > 2048 for r in long.rows))
        for s in (fresh, long, confirm):
            self.assertEqual(len(set(s.arms)), len(s.arms))
            self.assertTrue(set(wp.VALIDATE) <= set(s.arms))

    def test_plan(self):
        rows = list(population())
        stages = list(wp.stages(rows))
        self.assertEqual([s.count for s in stages], [36, 480, 3304, 8344, 7080, 4720, 2440, 3360, 3068] + [930] * 8)
        self.assertEqual(sum(s.probes for s in stages), 396)
        self.assertEqual(len({factor.source(r) for r in stages[3].rows}), 149)
        self.assertEqual(len({factor.source(r) for s in stages[-8:] for r in s.rows}), 40)
        for s in stages[-8:]:
            self.assertEqual(set(day.SHORT), {r.cohort for r in s.rows})
        folds = wp.held_out(rows)
        self.assertEqual(folds[row("code_h1792", 7, "-w2").key], folds[row("code_h7936", 7, "-wX").key])
        self.assertEqual(folds[row("c4_h1792", 72, "-wX").key], -1)
        self.assertTrue(all(folds[r.key] == -1 for r in stages[7].rows))

    def test_isolation(self):
        rows = [row("c4_h128", i) for i in range(8)]
        v = {r.key: dict.fromkeys(wp.SCAN, 1.0) for r in rows}
        folds = wp.held_out(rows)
        fold = str(folds[rows[0].key])
        learned = wp.learn(rows, v, folds)
        v[rows[0].key]["drop-12"] = 11.0
        updated = wp.learn(rows, v, folds)
        self.assertEqual(updated[fold], learned[fold])
        self.assertNotEqual(updated["-1"], learned["-1"])
        self.assertIn(12, wp.selected("both", 6, updated["-1"]))
        self.assertEqual(wp.selected("single", 6, updated["-1"]), set(range(6)))

    def test_budget_and_swap(self):
        r = row("c4_h128")
        top = [[0, 121, 124, 127, *range(i + 1, i + 29)] for i in policy.ALL]
        scores = dict(cost=list(wp.GROUPS), gain=list(wp.GROUPS))
        for arms in (wp.SWAP, wp.SCAN, wp.SHARE, wp.ALLOCATE, wp.VALIDATE, wp.PAIR_ARMS):
            masks = wp.masks(r, top, arms, scores)
            for a, mask in masks.items():
                self.assertEqual(joint.cells(factor.plan_for(a, r, 1, {r.key: masks})), 624)
                for cell in mask if isinstance(mask[0], list) else [mask]:
                    self.assertEqual(cell, sorted(set(cell)))
                    self.assertTrue(len(cell) == 8 and cell[0] == 0 and cell[-1] < 128)
        masks = wp.masks(r, top, wp.SWAP)
        for i in policy.ALL:
            for a, b in ((wp.H, "keep-end"), ("keep-far", "match-count")):
                self.assertEqual(masks[a][i][-3:], masks[b][i][-3:])
            for a, b in ((wp.H, "keep-far"), ("keep-end", "match-count")):
                self.assertEqual(masks[a][i][:5], masks[b][i][:5])
        masks = wp.masks(r, top, wp.ALLOCATE, scores)
        for n in wp.BUDGETS:
            for op in wp.METHODS:
                self.assertEqual(sum(x != masks[wp.S] for x in masks[f"{op}-{n}"]), 6 * n)
        self.assertEqual(wp.masks(r, top, wp.SHARE)["lead-6"][:6], [masks[wp.H][0]] * 6)

    def test_pair_choice(self):
        data = []
        for k in (0, 1):
            v = dict.fromkeys(wp.PAIR_ARMS, 1.0)
            v[f"pair-{k}-{k + 1}"] = 0.5
            data.append(([], {str(k): v}))
            self.assertEqual(stats.pair_effect(v, k, k + 1), -0.5)
        result = [r for r in stats.regret(data) if r["method"] == "full"]
        self.assertEqual([(r["i"], r["regret"]) for r in result], [(1, 0.5), (0, 0.5)])
        table = [{"p": p} for p in (0.03, 0.01, 0.03)]
        stats.adjust(table)
        self.assertTrue(all(r["q"] == 0.03 for r in table))

    def test_cli(self):
        argv = [
            "lab.py",
            "run",
            "--model",
            "m",
            "--data",
            "d",
            "--agent-data",
            "a",
            "--out",
            "r",
            "--dynamic-run",
            "old",
            "--suite",
            "joint-weekend",
        ]
        with patch.object(sys, "argv", argv + ["--factor-run", "f"]):
            self.assertEqual(cli.arguments().split_until, float("inf"))
        with patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.arguments()

    def test_stop_and_resume(self):
        r = row("c4_h128")
        stage = wp.Stage("smoke", [r], wp.BASE, 1)
        args = SimpleNamespace(split_until=0, prior=SimpleNamespace(bank={r.key: {"top": [list(range(32))] * 78}}))

        def score(sample, plan, *_):
            return dict(
                id=sample.key,
                arm=plan["arm"],
                rep=1,
                corpus=sample.cohort,
                selected_cells=joint.cells(plan),
                nll=1.0,
                request_s=0.1,
                scored=256,
                n=384,
                tail256=1.0,
                mode=plan["mode"],
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(wp, "stages", return_value=[stage]),
            patch.object(joint, "score", side_effect=score) as call,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            folder = root / policy.WEEKEND
            folder.mkdir()
            runtime.write_json(
                root / "protocol.json", dict(suite=policy.WEEKEND, weekend_audit=dict(queue={"smoke": dict(count=3)}))
            )
            self.assertFalse(weekend.measure(policy.WEEKEND, folder, None, [r], args, None))
            self.assertEqual(weekend_photo.status(root), [])
            args.split_until = float("inf")
            for _ in range(2):
                self.assertTrue(weekend.measure(policy.WEEKEND, folder, None, [r], args, None))
                self.assertEqual(weekend_photo.status(root), ["smoke"])
            self.assertEqual(call.call_count, 3)

    def test_control_bank(self):
        r = row("c4_h128")
        top = [list(range(32))] * 78
        controls = dict.fromkeys(policy.SCORE_CONTROLS, top)
        item = dict(
            top=top,
            top_sha=runtime.fingerprint(top),
            mass8=[0.5] * 78,
            controls=controls,
            controls_sha=runtime.fingerprint(controls),
            replay_max_rel_l2=0.004,
            seconds=1.0,
            elapsed=2.0,
        )
        args = SimpleNamespace(split_until=float("inf"), tp=16)
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(dynamic, "observe", return_value=item) as obs,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(temp)
            for _ in range(2):
                self.assertTrue(dynamic.collect_bank([r], root, None, args, None, {}, allow_probe=True, controls=True))
            obs.assert_called_once_with(r, None, args, None, controls=True)
            with self.assertRaisesRegex(ValueError, "Changed history"):
                dynamic.collect_bank([r], root, None, args, None, {}, allow_probe=True)
            runtime.write_json(root / (r.key + ".json"), dict(item, controls_sha="changed"))
            with self.assertRaisesRegex(ValueError, "control rankings"):
                dynamic.collect_bank([r], root, None, args, None, {}, allow_probe=True, controls=True)

    def test_source_weight_and_new_failure(self):
        rows = [row("code_h128", 0, f"-w{i}") for i in range(3)] + [row("code_h128", 1)]
        stage = wp.Stage("fresh", rows, (*wp.BASE, "both-6", "single-6"))
        values = {r.key: dict.fromkeys(stage.arms, 1.0) for r in rows}
        values[rows[-1].key]["both-6"] = 1.06
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stats.summarize(root, stage, values, {}, draws=200)
            contrast = next(
                r for r in weekend_photo.table(root / "contrasts.csv") if r["contrast"] == "both-6 minus hybrid8"
            )
            self.assertEqual(contrast["units"], "2")
            self.assertAlmostEqual(float(contrast["mean"]), 0.03)
            x = next(r for r in weekend_photo.table(root / "tails.csv") if r["arm"] == "both-6")
            self.assertEqual((x["new_vs_H"], x["screen"]), ("1", "False"))
