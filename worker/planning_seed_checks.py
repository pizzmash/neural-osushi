"""Compare the simulator to local, numeric Unity captures without supplying tickets."""
import argparse
from collections import Counter
import json

import numpy as np

from order_rng import OrderStream, STARTUP_DRAWS
from planning_env import AFTER_INPUT, CAP, END_FRAME, OUT, PlanningEnv, REMAINING, RICE
from planning_eval import INDEX, given, raw, tickets, write
from planning_seed import action_draws, choose_action, default_policy_seed


class Probe(PlanningEnv):
    """Record the first input frame on which a change is visible."""

    def reset(self, seed=0, **kwargs):
        self.changes = []
        result = super().reset(seed, **kwargs)
        self.states = [(0, *OrderStream.initial_state(seed)), (1, *self.rng.state)]
        return result

    def record(self, kind, item):
        if kind == "open":
            self.changes.append((self.frame + 1, kind, item, self.orders[item]))
        elif kind == "close" or (kind == "refill" and item == RICE):
            self.changes.append((self.frame, kind, item, None))
        if kind == "open" or (kind == "refill" and item == RICE):
            tick = self.frame + int(kind == "open")
            if self.states[-1][0] == tick:
                self.states.pop()  # One Unity snapshot per input frame.
            self.states.append((tick, *self.rng.state))


def reference_changes(frames):
    changes = []
    for plate in range(4):
        delta = np.diff(frames[:, INDEX[f"open_{plate}"]])
        for i in np.flatnonzero(delta) + 1:
            order = tickets(frames[i])[plate]
            changes.append((int(i + 1), "open" if order else "close", plate, order))
    for i in np.flatnonzero(np.diff(frames[:, INDEX["rice"]]) > 0) + 1:
        changes.append((int(i + 1), "refill", RICE, None))
    return sorted(changes)


def compare_changes(env, expected):
    actual = sorted(env.changes)
    if actual != expected:
        for i, (a, b) in enumerate(zip(actual, expected)):
            if a != b:
                raise AssertionError(f"Change {i}: got {a}, expected {b}")
        raise AssertionError(f"Got {len(actual)} changes, expected {len(expected)}")


def check_openings():
    # Many local player logs have a decision trace but no per-frame capture.
    env = PlanningEnv(mode="unity")
    with np.load(OUT / "native-seed-openings.npz", allow_pickle=False) as rows:
        seeds, orders, counts = rows["seeds"], rows["orders"], rows["counts"]
        if not len(seeds) or len(set(seeds)) != len(seeds) or np.any(counts < 1):
            raise ValueError("Invalid native opening data")
        for seed, expected, _ in zip(seeds, orders, counts, strict=True):
            env.reset(int(seed))
            if env.orders != list(map(tuple, expected)):
                raise AssertionError(f"Initial orders differ for native seed {seed}")
    return dict(distinct_seeds=len(seeds), games=int(counts.sum()), initial=4 * int(counts.sum()))


def check_stream(seed, frames, expected):
    # Supply event times only. Neither the opening nor any replacement is
    # copied into the simulator, even after a rejected roll or a rice refill.
    env = Probe(mode="unity")
    env.reset(seed)
    if env.orders != tickets(frames[0]):
        raise AssertionError(f"Opening: got {env.orders}, expected {tickets(frames[0])}")
    for frame, kind, plate, _ in expected:
        if kind == "open":
            env._schedule(frame - 1, "order", plate, AFTER_INPUT)
        elif kind == "close":
            env._schedule(frame, kind, plate)
    for i in np.flatnonzero(np.diff(frames[:, INDEX["rice_refill"]]) == 1) + 1:
        env._schedule(int(i + 1), "refill_start", RICE)
    env._advance_to(END_FRAME)
    compare_changes(env, expected)
    counts = Counter(kind for _, kind, _, _ in expected)
    consumed = env.rng.draws - STARTUP_DRAWS - CAP[RICE] * counts["refill"]
    return Counter(games=1, initial=4, replacements=counts["open"], rice_refills=counts["refill"],
                   rejected_rolls=consumed - 3 * (counts["open"] + 4))


def check_position(env, row):
    actual = dict(stock=env.stock, fillets=env.fillets, orders=env.orders, given=env.given,
                  score=env.points, cursors=[env.raw_cursor, env.tray_cursor, env.plate_cursor],
                  refilling=env.refilling, locked=env.frame < env.blocked_until_frame)
    expected = dict(stock=raw(row), fillets=row[32:42].tolist(), orders=tickets(row), given=given(row),
                    score=int(row[1]), cursors=row[3:6].tolist(),
                    refilling=[*row[19:32:2], row[9], row[11]], locked=bool(row[12]))
    actual.update(time_ms=round(float(REMAINING[env.frame]) * 1000), held=env.held)
    expected.update(time_ms=int(row[0]), held=int(row[15]) if row[2] == 0 else -1)
    if env.frame < END_FRAME:
        # At a decision the machine is either cutting or at one of the three stations.
        phase = 3 if env.board >= 0 else {"make": 1, "case": 2, "tray": 4}[env.station]
        actual.update(phase=phase, board=env.last_fish if phase == 1 else env.board)
        expected.update(phase=int(row[2]), board=int(row[13]))
    for field, value in actual.items():
        if value != expected[field]:
            raise AssertionError(f"Frame {env.frame}, {field}: got {value}, expected {expected[field]}")


def check_actions(run, frames, expected, archive, key, trim_model=None):
    # Compute decisions independently when the policy is available.
    # No future orders, scores, observed inventory or event times enter step().
    env = Probe(mode="unity", trim_decisions=run.get("trim_decisions", False))
    env.reset(run["seed"], scene_start_frame=int(archive[key + "scene_start_frame"]))
    policy = run.get("policy")
    stochastic = policy in ("uniform", "sampled")
    autonomous = stochastic or policy in ("greedy", "basic", "stock", "logistics")
    position = None
    if trim_model is not None and policy == "expanded-phase4":
        from search_core import ObservationHistory, Position
        position = Position(env, ObservationHistory(True))
    draws = None
    if autonomous:
        weights = np.loadtxt(OUT / run["network"], delimiter=",")
    if stochastic:
        seed = run.get("sample_seed", default_policy_seed(run["seed"]))
        draws = action_draws(seed)
        recorded = archive[key + "draws"]
        np.testing.assert_array_equal(np.fromiter(action_draws(seed), float, len(recorded)), recorded)
    obs, actions, masks = (archive[key + field] for field in ("obs", "acts", "masks"))
    times = np.searchsorted(-frames[:, 0], -obs[:, 0]) + 1
    for row, action, mask, time in zip(obs, actions, masks, times, strict=True):
        if env.frame != time or sum(1 << a for a in env.actions()) != int(mask):
            raise AssertionError(f"Decision frame or legal actions differ at frame {time}")
        check_position(env, row)
        if position is not None:
            _, ids, logits, _ = trim_model.observe([position])
            choice = int(ids[0, logits[0].argmax()])
        elif autonomous:
            choice = choose_action(env, weights, policy, draws)
        else:
            choice = int(action)
        if choice != action:
            raise AssertionError(f"Frame {time}: chose {choice}, expected {action}")
        env.step(choice)
    if env.frame != END_FRAME:
        raise AssertionError(f"Action stream ended at frame {env.frame}")
    check_position(env, frames[-1])
    compare_changes(env, expected)
    counts = Counter(action_replays=1, decisions=len(actions), autonomous=int(autonomous or position is not None))
    if stochastic:
        counts.update(policy_draws=len(actions))
    if key + "rng_states" in archive:
        # The engine only records changes, including InitState at frame zero.
        reference = archive[key + "rng_states"]
        np.testing.assert_array_equal(np.asarray(env.states, dtype=np.uint32), reference)
        counts.update(rng_games=1, rng_snapshots=len(reference))
    return counts


def verify(*, with_trim_model=False):
    if not (OUT / "native-seed-openings.npz").is_file():
        raise ValueError("Capture a game with planning_capture.py --seed-trim or --seed-native, "
                         "then run planning_capture.py --seed-openings")
    trim_model = None
    if with_trim_model:
        from fresh_trim_self import StudentInference
        from search_core import digest
        model = OUT / "expanded-strategy/phase4/candidate.pt"
        expected = json.loads((OUT / "planning-seed-trim.json").read_text(encoding="utf-8"))
        if digest(model) != expected["model_sha256"]:
            raise ValueError("The trim policy differs from the recorded player")
        trim_model = StudentInference(model)
    datasets = {}
    total = Counter()
    seeds = set()
    for pattern in ("planning-*.npz", "transfer-*.npz"):
        for path in sorted(OUT.glob(pattern)):
            if path.stem.endswith("-motor"):
                continue
            manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            counts = Counter()
            with np.load(path, allow_pickle=False) as archive:
                for run in manifest["runs"]:
                    seed = run["seed"]
                    seeds.add(seed)
                    case = run.get("case_id", seed)
                    key = f"{case}_"
                    frames = np.vstack((archive[key + "frames"], archive[key + "terminal"]))
                    expected = reference_changes(frames)
                    try:
                        counts.update(check_stream(seed, frames, expected))
                        # Terminal probes intentionally hold an input outside the policy.
                        if key + "scene_start_frame" in archive and "release_frame" not in run:
                            counts.update(check_actions(run, frames, expected, archive, key, trim_model))
                    except (ValueError, AssertionError) as exc:
                        raise AssertionError(f"{path.stem} {case} seed={seed}: {exc}") from exc
            datasets[path.stem] = dict(counts)
            total.update(counts)
    if not total["games"] or not total["action_replays"] or not total["rng_snapshots"]:
        raise ValueError("Missing native reference captures")
    return dict(build=18604436, with_trim_model=with_trim_model, openings=check_openings(), distinct_seeds=len(seeds),
                matched=dict(total), datasets=datasets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Write results/planning-seed-parity.json")
    parser.add_argument("--with-trim-model", action="store_true", help="Recompute the trim policy actions with PyTorch/CUDA")
    args = parser.parse_args()
    try:
        report = verify(with_trim_model=args.with_trim_model)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if args.save:
        write("planning-seed-parity.json", report)
    print("Openings:", report["openings"])
    print(report["distinct_seeds"], "seeds,", report["matched"])
