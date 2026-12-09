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
        self.assertEqual(evaluate("expanded-phase4", 317200344, 1),
                         [dict(seed=317200344, score=8200, deliveries=80, wrong=0)])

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
