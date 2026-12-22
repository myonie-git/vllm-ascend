import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import weekend_analysis as wa
import weekend_report as report
from layerlab import factor, joint, ppl, runtime
from layerlab import weekend_plan as wp
from layerlab.policy import WEEKEND


class ReportTest(unittest.TestCase):
    def test_gate_needs_precision_and_no_new_bad_window(self):
        c = "c4_h1792"
        stage = wp.Stage("fresh", [], wp.VALIDATE)
        values = {str(i): {"clean": 1.0, wp.H: 1.0, "both-6": 1.001} for i in range(8)}
        data = wa.Results(stage, values, {c: list(values)}, [], [])
        self.assertEqual(report.screen(data, c)[0], "通过")
        values["0"]["both-6"] = 1.04
        self.assertEqual(report.screen(data, c)[0], "未决")
        values["0"]["both-6"] = 1.06
        self.assertEqual(report.screen(data, c)[0], "未通过")
        snap = wa.Snapshot(None, [stage], {"fresh": data}, "", False, True, {})
        self.assertIn("样本不足", " ".join(report.overview(snap)))

    def test_ties_and_ranks(self):
        self.assertEqual(wa.correlations([1, 1, 1], [3, 2, 1]), (None, None))
        rho, tau = wa.correlations([1, 2, 2], [3, 2, 1])
        self.assertAlmostEqual(rho, -((3 / 4) ** 0.5))
        self.assertAlmostEqual(tau, -((2 / 3) ** 0.5))
        self.assertEqual(wa.order([1, 2, 2]), [1, 2, 0])
        self.assertEqual(wa.overlap([1, 2, 2], [3, 2, 1], 2), 1)

    def test_paired_unit_weight_and_tails(self):
        values = {}
        for key, delta in (("book-w0", -0.02), ("book-w1", -0.04), ("other-w0", 0.09), ("code-w1", 0.0)):
            values[key] = {"clean": 1.0, wp.H: 1.0, "both-6": 1.0 + delta}
        data = wa.Results(
            wp.Stage("allocate", [], ()), values, {"books": list(values)[:3], "code": ["code-w1"]}, [], []
        )
        result = wa.contrast(data, "both-6", wp.H, draws=100)
        self.assertEqual(result["units"], 3)
        self.assertAlmostEqual(result["mean"], 0.015)
        self.assertEqual(result["win"], 0.25)
        tail = wa.tails(data, "both-6")
        self.assertEqual((tail["n"], tail["new"], tail["fixed"]), (4, 1, 0))

    def test_resume_and_bad_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = ppl.Sample("private-id", [2] * 2048, 1792, "c4_h1792")
            items = [sample]
            stage = wp.Stage("smoke", items, wp.BASE, 1)
            plan = runtime.fingerprint(([sample.key], stage.arms, stage.repeats))
            queue = {stage.name: dict(count=3, probes=0, plan=plan)}
            runtime.write_json(
                root / "protocol.json",
                dict(
                    suite=WEEKEND,
                    samples=ppl.manifest(items),
                    weekend_audit=dict(queue=queue),
                    runtime=dict(model="sim"),
                ),
            )
            (root / WEEKEND).mkdir()
            runtime.write_json(root / WEEKEND / "folds.json", wp.held_out(items))
            path = root / stage.name
            path.mkdir()
            records = []
            for r, arm, rep in factor.schedule(items, stage.arms, stage.repeats):
                records.append(
                    dict(
                        corpus=r.cohort,
                        id=r.key,
                        arm=arm,
                        rep=rep,
                        n=2048,
                        scored=256,
                        nll=1.0,
                        tail256=1.0,
                        replay_max_rel_l2=None,
                        request_s=0.12,
                        selected_cells=78 * 2048 if arm == "clean" else 624,
                        mode="bf16" if arm == "clean" else "c8",
                    )
                )
            joint.report(path, records)
            with patch.object(wp, "stages", return_value=[stage]):
                snap = wa.snapshot(root)
                self.assertFalse(snap.done)
                self.assertIn("smoke", snap.pending)
                runtime.write_json(
                    path / "done.json",
                    dict(requests=3, windows=1, repeats=1, probes=0, digest=runtime.fingerprint(records)),
                )
                snap = wa.snapshot(root)
                self.assertIn("smoke", snap.done)
                self.assertFalse(snap.stopped)
                doc = report.document(report.render(snap))
                self.assertNotIn(sample.key, doc)
                self.assertNotIn(tmp, doc)
                records[0]["nll"] = 1.5
                joint.report(path, records)
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    wa.snapshot(root)
                records[0]["arm"] = wp.H
                joint.report(path, records)
                with self.assertRaisesRegex(ValueError, "wrong sample"):
                    wa.snapshot(root)

    def test_atomic_save_and_navigation(self):
        pages = [("01/02 | 第一章", ["第一页"]), ("02/02 | 第二章", ["尾页"])]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            report.save(path, pages)
            first = path.read_text()
            self.assertEqual(report.reopen(path), pages)
            self.assertEqual(first.count("## "), 2)
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            with patch.object(report, "document", side_effect=ValueError("test")), self.assertRaises(ValueError):
                report.save(path, pages)
            self.assertEqual(path.read_text(), first)
            other = Path(tmp) / "other.md"
            other.write_text("other")
            with self.assertRaises(ValueError):
                report.save(other, pages)
            self.assertEqual(other.read_text(), "other")
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            patch("builtins.input", side_effect=["", "b", "2", "q"]),
        ):
            report.view(pages)
        self.assertEqual(output.getvalue().count("尾页"), 2)
