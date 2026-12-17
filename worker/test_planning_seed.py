"""Fast seed, event-ordering and snapshot regressions. No player or model required."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from order_rng import CUTS, FISH_BY_ROLL, OrderStream
from planning_env import CAP, END_FRAME, NORI, PlanningEnv, RICE
from planning_seed import action_draws, choose_action


class OrderTests(unittest.TestCase):
    def test_default_and_explicit_modes(self):
        with patch.dict(os.environ):
            os.environ.pop("SUSHI_SIMULATOR_MODE", None)
            first = PlanningEnv()
            self.assertEqual(first.reset(9500)[0]["orders"],
                             ((5, 0, 1), (2, 2, 5), (0, 1, 2), (6, 6, 2)))
            os.environ["SUSHI_SIMULATOR_MODE"] = "legacy"
            self.assertTrue(PlanningEnv().legacy)
            self.assertEqual(PlanningEnv(mode="unity").reset(9500), first.reset(9500))

    def test_native_rejections_and_state(self):
        # Unity snapshots at InitState and the first input, including three retries.
        self.assertEqual(OrderStream.initial_state(441), (441, 419147518, 2095314999, 1128750260))
        env = PlanningEnv(mode="unity")
        obs, _ = env.reset(441)
        self.assertEqual(obs["orders"], ((0, 2, 0), (2, 2, 1), (2, 2, 0), (0, 3, 1)))
        self.assertEqual(env.rng.state, (904008050, 1632447071, 1329303614, 764295176))
        self.assertEqual(env.rng.draws, 30)
        self.assertNotIn("rng", obs)
        self.assertNotIn("seed", obs)

    def test_seven_opening_retries(self):
        env = PlanningEnv(mode="unity")
        obs, _ = env.reset(9300124)
        self.assertEqual(obs["orders"], ((2, 2, 1), (5, 6, 2), (3, 1, 4), (6, 4, 2)))
        self.assertEqual(env.rng.draws, 15 + 12 + 7)

    def test_roll_boundaries_and_caps(self):
        self.assertEqual(CUTS, (21, 41, 51, 61, 86, 111))
        self.assertEqual(len(FISH_BY_ROLL), 135)
        for i, cut in enumerate(CUTS):
            self.assertEqual(FISH_BY_ROLL[cut-1:cut+1], (6-i, 5-i))
        rng = OrderStream(0)
        rng.draw = iter([135, 20, 0, 21]).__next__
        self.assertEqual(rng.order([0]*7), (6, 6, 5))
        rng.draw = iter([0, 20, 21, 41]).__next__
        self.assertEqual(rng.order([0]*6 + [4]), (6, 5, 4))

    def test_signed_seeds_and_screening(self):
        seeds = [-(2**31), -1, 0, 1, 2**31-1]
        streams = [OrderStream(seed) for seed in seeds]
        batch = OrderStream(np.asarray(seeds, dtype=np.int32).view(np.uint32))
        for _ in range(180):
            self.assertEqual(batch.draw().tolist(), [r.draw() for r in streams])
        self.assertEqual(OrderStream(-1).getstate(), OrderStream(0xffffffff).getstate())
        self.assertNotEqual(OrderStream(-1).getstate(), OrderStream(1).getstate())

    def test_policy_seed_is_independent(self):
        env = PlanningEnv(mode="unity")
        env.reset(441)
        before = env.rng.getstate()
        for seed, expected in [(1, [534011718, 237820880, 1002897798]),
                               (-2**31, [1559595546, 1755192844, 1649316172])]:
            draws = action_draws(seed)
            self.assertEqual([round(next(draws) * (2**31-1)) for _ in expected], expected)
        network = np.zeros((39, 1))
        for policy in ("sampled", "uniform"):
            self.assertIn(choose_action(env, network, policy, draws), env.actions())
        self.assertEqual(env.rng.getstate(), before)

    def test_rice_only_on_arrival(self):
        env = PlanningEnv(mode="unity")
        env.reset(9500)
        probe = OrderStream(0)
        probe.setstate(env.rng.getstate())
        for fish in (5, NORI, RICE):
            env.stock[fish] = 1
            env.consume(fish)
        due = env.due_frame[RICE]
        env._advance_to(due - 1)
        self.assertEqual(env.rng.getstate(), probe.getstate())
        env._advance_to(due)
        self.assertTrue(env.refilling[RICE])
        probe.skip(CAP[RICE])
        self.assertEqual(env.rng.getstate(), probe.getstate())
        env.advance(20)
        self.assertEqual(env.rng.getstate(), probe.getstate())

    def test_restore_across_order_and_refill(self):
        env = PlanningEnv(mode="unity")
        env.reset(9500)
        env.stock[RICE] = 3
        for fish in (5, 0, 1):
            if fish < 3:
                env.cut(fish)
            env.make(fish)
            env.deliver(0)
        saved = env.clone()
        before = saved.rng.getstate()
        env.advance(12)
        expected = env.observe(), env.rng.getstate()
        self.assertNotEqual(before, expected[1])
        env.restore(saved)
        for _ in range(12):
            env.advance(1)
        self.assertEqual((env.observe(), env.rng.getstate()), expected)
        self.assertEqual(saved.rng.getstate(), before)

    def test_last_input_can_take_a_slice(self):
        # The second movement needs a release frame. Confirm then lands
        # exactly on the last active input, with no time left for assembly.
        for remaining, expected in [(4, -1), (3, 1)]:
            env = PlanningEnv(mode="unity")
            env.reset(9500)
            env.station = "tray"
            env.tray_cursor = 2
            env.fillets[4] = 1
            env._advance_to(END_FRAME - remaining)
            before = env.rng.getstate()
            obs, _, done, _, _ = env.step(4)
            self.assertTrue(done)
            self.assertEqual((env.frame, env.tray_cursor), (END_FRAME, 4))
            self.assertEqual(obs["fillets"][4], expected)
            self.assertEqual((env.stock[RICE], env.held), (CAP[RICE], -1))
            self.assertEqual(env.rng.getstate(), before)

    def test_overrides_and_scene_clock(self):
        a = PlanningEnv(mode="unity")
        b = PlanningEnv(mode="unity", record_events=True, trim_decisions=True)
        a.reset(441, scene_start_frame=5000)
        b.reset(441, initial=a.orders, scene_start_frame=4000)
        self.assertEqual(a.rng.getstate(), b.rng.getstate())
        self.assertEqual(a._order(1), b._order(1))
        fixed = (0, 1, 5)
        b.reset(441, initial=a.orders, replacements=[[], [fixed], [], []])
        state = b.rng.getstate()
        self.assertEqual(b._order(1), fixed)
        self.assertIsNone(b._order(1))
        self.assertEqual(b.external_exhaustions, 1)
        self.assertEqual(b.rng.getstate(), state)


if __name__ == "__main__":
    unittest.main()
