import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import review_mech
from layerlab import cli, dynamic, factor, factor_stats, joint, policy, ppl, runtime


def sample(index, history=128, window=0, corpus="code"):
    cohort = f"{corpus}_h{history}"
    return ppl.Sample(f"{cohort}-d{index:03}-w{window}", [index] * history + [42] * 256, history, cohort)


def rank(i):
    return {"top": [[(i + layer + j) % 128 for j in range(32)] for layer in policy.ALL]}


class FactorTest(unittest.TestCase):
    def test_fold_and_target_isolation(self):
        short = [sample(i) for i in range(8)]
        long = [sample(i, 256) for i in range(8)]
        target = sample(0, 256, "X")
        rows = [*short, *long, target]
        bank = {row.key: rank(i * 3) for i, row in enumerate(rows)}
        folds = factor.make_folds(rows)
        self.assertEqual(folds, factor.make_folds(rows[::-1]))
        self.assertEqual(factor.source(target), factor.source(short[0]))
        self.assertEqual(len(folds), 8)
        self.assertEqual(set(folds.values()), set(range(4)))
        original = factor.masks_for(rows, [target], bank)[target.key]
        for r in rows:
            if r.start == 128 or folds[factor.source(r)] == folds[factor.source(target)]:
                bank[r.key] = rank(87)
        changed = factor.masks_for(rows, [target], bank)[target.key]
        for name in (factor_stats.G, factor_stats.L):
            self.assertEqual(changed[name], original[name])
        self.assertNotEqual(changed["hybrid8"], original["hybrid8"])
        with self.assertRaisesRegex(ValueError, "Empty calibration"):
            factor.masks_for([target], [target], bank)

    def test_source_weight_and_ties(self):
        rows = [sample(1), sample(1, window=1), sample(2)]
        hits = {r.key: [list(range(11, 18) if i < 2 else range(1, 8)) for _ in policy.ALL] for i, r in enumerate(rows)}
        shared, layers = factor.template(rows, hits)
        self.assertEqual(shared, list(range(8)))
        self.assertEqual(layers, [shared] * policy.N)

    def test_masks_match_dynamic(self):
        rows = [sample(i) for i in range(8)]
        bank = {r.key: rank(i) for i, r in enumerate(rows)}
        masks = factor.masks_for(rows, rows, bank)
        make = dynamic.planner_for(rows, bank)
        h = next(a for a in dynamic.MAIN if a.name == "hybrid8")
        for r in rows:
            self.assertEqual(make(h, r, 1), factor.plan_for(h.name, r, 1, masks))
            for name in (*factor.MAIN[1:], *factor.CORE):
                plan = factor.plan_for(name, r, 1, masks)
                self.assertEqual(joint.cells(plan), 78 * 8)
                for pos in plan.get("layer_slots", [plan["slots"]]):
                    self.assertTrue(0 in pos and max(pos) < r.start and len(set(pos)) == 8)
            sets = masks[r.key]
            for i in policy.ALL:
                self.assertEqual(sets["core-only"][i], sets["hybrid8" if i in joint.CORE else "template-layer"][i])

    def test_schedule(self):
        rows = [sample(i) for i in range(7)]
        order = list(factor.schedule(rows, factor.MAIN, 2))
        self.assertEqual(len(order), 7 * 12)
        for i in range(7):
            arms = [name for r, name, _ in order if r is rows[i]]
            self.assertEqual(arms[:6], arms[6:][::-1])
            self.assertEqual(arms[0], factor.MAIN[i % 6])

    def test_cli(self):
        flags = [
            "lab.py",
            "run",
            "--suite",
            "joint-factor",
            "--data",
            "d",
            "--agent-data",
            "a",
            "--model",
            "m",
            "--out",
            "run",
            "--until",
            "2030-01-01T12:00:00+08:00",
        ]
        good = [*flags, "--dynamic-run", "old"]
        with patch.object(sys, "argv", good):
            self.assertEqual(cli.arguments().profiles, ["joint-factor"])
        for args in (flags, good + ["--graph"], good + ["--chunk", "2048"], good + ["--repeats", "2"]):
            with (
                patch.object(sys, "argv", args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                cli.arguments()

    def test_reject_duplicate_old_scores_and_changed_masks(self):
        r = sample(0)
        arm = next(a for a in dynamic.MAIN if a.name == "hybrid8")
        bank = {r.key: rank(1)}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(dynamic, "batches", return_value=[("main2", [r], (arm,), 1, True)]),
        ):
            root = Path(tmp)
            p = root / "main2"
            folder = p / "scores" / arm.name / "rep-1"
            folder.mkdir(parents=True)
            runtime.write_json(p / "done.json", dict(requests=1))
            old = dynamic.planner_for([r, sample(1)], bank)(arm, r, 1)
            rec = dict(id=r.key, corpus=r.cohort, arm=arm.name, rep=1, n=len(r.ids), scored=256, nll=1.2)
            runtime.write_json(
                folder / (r.key + ".json"), dict(identity=runtime.fingerprint((r.manifest(), old)), score=rec)
            )
            ppl.export(p / "by_doc.csv", [rec])
            self.assertEqual(factor.prior_scores(root, [r], bank), {(r.key, arm.name, 1): 1.2})
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                factor.prior_scores(root, [r], {r.key: rank(5)})
            ppl.export(p / "by_doc.csv", [rec, rec])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                factor.prior_scores(root, [r], bank)

    def test_transfer_is_disjoint_across_lengths(self):
        rows = [sample(i, h) for i in range(5) for h in (128, 4096)]
        scores = {}
        for row in rows:
            for rep in (1, 2, 3):
                for arm, loss in (("static8", 1), ("hybrid8", 0.5), ("dynamic8", 2)):
                    if row.start == 4096 and rep == 2:
                        continue
                    scores[row.key, arm, rep] = loss
        result = factor_stats.transfer(rows, scores, splits=5, budget=2)
        self.assertTrue(any(r["history"] == "2K" and r["target"] == "code_h4096" for r in result))
        self.assertTrue(
            all(r["hybrid8"] == 1 and r["vs_static8"] == -0.5 and r["vs_target_calibration"] == 0 for r in result)
        )

    def test_interaction_transitions_and_export(self):
        rows = [sample(i) for i in range(4)]
        data = []
        for row in rows:
            for arm, x in zip(factor.MAIN, (1, 1.10, 1.08, 1.04, 1.03, 1.01), strict=True):
                data.append(dict(arm=arm, id=row.key, corpus=row.cohort, nll=x, request_s=1))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            stage = root / "confirm"
            stage.mkdir()
            masks = factor.masks_for(rows, rows, {r.key: rank(i) for i, r in enumerate(rows)})
            factor_stats.summarize(stage, rows, factor.MAIN, data, masks, {})
            with (stage / "contrasts.csv").open() as f:
                contrasts = {r["contrast"]: float(r["mean"]) for r in csv.DictReader(f)}
            self.assertAlmostEqual(contrasts["interaction"], 0.02)
            with (stage / "tails.csv").open() as f:
                table = {r["arm"]: r for r in csv.DictReader(f)}
            self.assertEqual(table["hybrid8"]["fixed_vs_static"], "4")
            self.assertEqual(table["template-global"]["new_vs_H"], "4")
            for name in ("done.json", "summary.csv", "by_doc.csv", "masks.json"):
                (stage / name).touch()
            review_mech.review_dawn(root, root / "review", factor=True)
            self.assertEqual(
                {p.name for p in (root / "review" / "confirm").iterdir()}, {"summary.csv", "contrasts.csv", "tails.csv"}
            )
