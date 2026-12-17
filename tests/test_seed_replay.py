"""Run the fast stream tests and exercise the released replay tools without private captures."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "worker"))

from offline_player import locked_models
from planning_eval import INDEX, NAMES, given, tickets
from test_planning_seed import OrderTests  # Include the fast stream and clone tests in discovery.


def replay(*args):
    result = subprocess.run([sys.executable, str(ROOT / "worker/planning_seed.py"), *args],
                            capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


class ReplayTests(unittest.TestCase):
    def test_log_recomputes_the_position(self):
        # No inventory, orders, score or RNG states are supplied to the CLI.
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "player.log"
            lines = ["SUSHI start seed=9500", "SUSHI scene-start 4824"]
            lines.extend(f"SUSHI event {action}|" for action in (20, 0, 32, 4, 32))
            log.write_text("\n".join(lines), encoding="utf-8")
            row = replay("--log", str(log))
            self.assertEqual(replay("--log", str(log), "--steps", "0"),
                             replay("--seed", "9500", "--scene-start-frame", "4824"))
        self.assertEqual((row["steps"], row["frame"], row["observation"]["score"]), (5, 538, 140))
        self.assertEqual(row["observation"]["given"], [[5, 0, 1], [], [], []])
        self.assertFalse(row["estimated_clock"])

    def test_whole_uniform_game(self):
        row = replay("--seed", "9300124", "--scene-start-frame", "4944", "--policy", "uniform")
        self.assertEqual((row["policy_seed"], row["frame"], row["observation"]["score"]),
                         (9393124, 10800, 5930))
        self.assertEqual(row["legal_actions"], [])

    def test_observation_layout(self):
        self.assertEqual((len(NAMES), len(INDEX)), (94, 94))
        row = [-1] * len(NAMES)
        for p in range(4):
            row[42 + p * 13] = int(p == 2)
        row[69:81:4] = [2, 1, 6]
        row[71] = 1
        self.assertEqual(tickets(row), [None, None, (2, 1, 6), None])
        self.assertEqual(given(row), [[], [], [1], []])

    def test_recording_checkpoint(self):
        self.assertEqual(locked_models()[1][0], "results/offline-policy-v2/trajectory/best.pt")


if __name__ == "__main__":
    unittest.main()
