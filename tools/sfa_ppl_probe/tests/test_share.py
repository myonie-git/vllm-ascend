import contextlib
import io
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import share_report
from layerlab import cli, factor, joint, policy, ppl, share
from layerlab import weekend_plan as wp


def scores(groups):
    return dict(gain=[float(i in groups) for i in wp.GROUPS], cost=[0.0] * len(wp.GROUPS))


def ranking():
    return [[0, *range(100 + i, 131 + i)] for i in policy.ALL]


class TestShare(unittest.TestCase):
    def test_donors(self):
        r = ppl.Sample("one", list(range(2048)), 1792, "c4_h1792")
        stats = scores(share.GLOBAL)
        base = wp.masks(r, ranking(), wp.VALIDATE, stats)
        for arms in (share.FRESH, share.PAIRED, wp.VALIDATE):
            m = share.masks(r, ranking(), arms, stats)
            self.assertEqual(set(arms) - {"clean"}, set(m))
            self.assertEqual(base, {a: m[a] for a in base})
            for a in m:
                self.assertEqual(joint.cells(factor.plan_for(a, r, 1, {r.key: m})), 624)
        m = share.masks(r, ranking(), share.FRESH, stats)
        own = m[wp.H]
        self.assertEqual(Counter(map(tuple, m["lead-2"])), Counter(map(tuple, m["far-2"])))
        for i in policy.ALL:
            even = i - i % 2
            self.assertEqual(m["lead-2"][i], own[even])
            self.assertEqual(m["far-2"][i], own[(even + 38) % 78 if i % 2 else i])
            self.assertEqual(m["half-S"][i], m[wp.S] if i % 2 else own[i])
            for a, groups in (("global-share", share.GLOBAL), ("swap-share", share.SWAPPED)):
                nearest = min(share.COMMON, key=lambda j, i=i: (abs(j - i), j))
                self.assertEqual(m[a][i], own[i] if i // 6 in groups else own[nearest])
        for a, b in (("both-6", "swap-6"), ("global-share", "swap-share")):
            self.assertEqual({i // 6 for i in policy.ALL if m[a][i] != m[b][i]}, {2, 11})
        self.assertEqual(len(share.COMMON), 30)

    def test_contrast_of_contrasts(self):
        domains = {share_report.WIKI: ["wiki"], share_report.WEB: ["web"]}
        values = {name: dict.fromkeys(share.FRESH, 1.0) for name in ("wiki", "web")}
        values["wiki"].update({"swap-6": 0.98, "swap-share": 0.995})
        values["web"].update({"swap-6": 1.01, "swap-share": 1.001})
        data = SimpleNamespace(stage=wp.Stage("fresh", [], share.FRESH), domains=domains, values=values)
        result = list(share_report.differences(data, draws=100))
        for item, expected in zip(result, (-0.03, -0.006, 0.024, 0.0), strict=True):
            self.assertAlmostEqual(item["mean"], expected)
            self.assertAlmostEqual(item["lo95"], expected)

    def test_prior_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            args = SimpleNamespace(cmd="run", weekend_run=path, out=path / "test")
            with self.assertRaisesRegex(ValueError, "outside"):
                share.prepare(args)

    def test_groups_must_match(self):
        pooled = {"-1": share.wa.scores(scores(share.GLOBAL))}
        domains = {
            share_report.WIKI: share.wa.scores(scores(share.WIKI)),
            share_report.WEB: share.wa.scores(scores(share.C4)),
        }
        with patch.object(share.wa, "discovery", return_value=(pooled, domains)):
            self.assertEqual(share.frozen_groups(None)["-1"], scores(share.GLOBAL))
            domains[share_report.WIKI] = domains[share_report.WEB]
            with self.assertRaisesRegex(ValueError, "Wiki scan Top6"):
                share.frozen_groups(None)

    def test_cli(self):
        args = [
            "lab.py",
            "run",
            "--suite",
            "joint-share",
            "--model",
            "m",
            "--data",
            "d",
            "--agent-data",
            "a",
            "--out",
            "o",
            "--dynamic-run",
            "dyn",
        ]
        prev = ["--weekend-run", "old"]
        with patch.object(sys, "argv", args + prev):
            command = cli.arguments()
            self.assertEqual(command.profiles, ["joint-share"])
            self.assertEqual(command.split_until, float("inf"))
            self.assertTrue(policy.make_case(command.suite)["fake"])
        for extra in (
            [],
            prev + ["--graph"],
            prev + ["--chunk", "2048"],
            prev + ["--reprobe-missing"],
            prev + ["--factor-run", "f"],
        ):
            with (
                patch.object(sys, "argv", args + extra),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                cli.arguments()
