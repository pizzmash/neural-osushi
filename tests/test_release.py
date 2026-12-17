"""Integrity and smoke tests for the numerical research release."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "worker"))
from evaluate import evaluate
from phase4_eval import protocol
from oracle_audit import read

RESULTS = ROOT / "results"


class ReleaseTests(unittest.TestCase):
    def test_integrity(self):
        manifest = read(RESULTS / "checksums.json")
        for name, expected in manifest.items():
            path = RESULTS / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, name)
        self.assertEqual(protocol()["parameters"], 98146)

    def test_cpu_reference(self):
        torch.set_num_threads(1)
        self.assertEqual(evaluate("expanded-phase4", 317200344, 1, mode="legacy"),
                         [dict(seed=317200344, score=8200, deliveries=80, wrong=0)])
        self.assertEqual(evaluate("expanded-phase4", 317200344, 1, mode="unity"),
                         [dict(seed=317200344, score=7750, deliveries=75, wrong=0)])

    def test_native_seed_and_scene(self):
        torch.set_num_threads(1)
        options = dict(mode="unity", scene_start_frame=5004)
        row, = evaluate("expanded-phase4", 325358340, 1, steps=50, **options)
        self.assertEqual((row["frame"], row["score"], row["legal_actions"]), (3719, 2860, [32, 33]))
        self.assertEqual(row["observation"]["orders"], ((6, 1, 0), (2, 2, 6), (0, 5, 2), (1, 6, 1)))
        self.assertEqual(evaluate("expanded-phase4", 325358340, 1, **options),
                         [dict(seed=325358340, score=8440, deliveries=82, wrong=0)])

    def test_paired_results(self):
        folder = RESULTS / "expanded-strategy/oracle/test"
        rows = read(folder / "audit.json")
        summary = read(folder / "summary.json")
        self.assertEqual([r["seed"] for r in rows], list(range(317200000,317200384)))
        diff = []
        for row in rows:
            for arm in ("base", "blind", "oracle", "refined"):
                m = row[arm]
                self.assertEqual(m["wrong"], 0)
                self.assertEqual(m["score"], 70*m["paid"] + m["bonus_points"])
            self.assertGreaterEqual(row["refined"]["score"],row["oracle"]["score"])
            self.assertGreaterEqual(row["oracle"]["score"],row["base"]["score"])
            diff.append(row["refined"]["score"]-row["base"]["score"])
        self.assertAlmostEqual(np.mean(diff),summary["pairs"]["refined-base"]["delta"])


if __name__ == "__main__":
    unittest.main()
