"""Reproduce a score-attack position from a native seed and optional strategic actions."""
import argparse
import json
from pathlib import Path

import numpy as np

from planning_env import HZ, OUT, PlanningEnv


NETWORKS = {"greedy": "strategy-generation-1.csv", "stock": "strategy-input-stock.csv",
            "uniform": "strategy-generation-1.csv", "sampled": "strategy-generation-1.csv",
            "stage-4": "sim-ppo-v1/stage-4.csv"}


def network_path(policy):
    """Use the released PPO checkpoint when earlier study weights aren't installed."""
    path = OUT / NETWORKS[policy]
    return path if path.is_file() else OUT / NETWORKS["stage-4"]


def default_policy_seed(seed):
    # planning_capture uses seed + 93000. ReadInt falls back to 1 on overflow.
    return seed + 93000 if seed + 93000 < 2**31 else 1


def action_draws(seed):
    """System.Random.NextDouble of the C# research agent, independent of Unity."""
    # The seeded Mono implementation uses the subtractive generator on a
    # 55-element ring. Its array indices are one-based (zero is unused).
    modulus = 2**31 - 1
    if not -(2**31) <= seed <= modulus:
        raise ValueError("The policy seed must be a signed 32-bit integer")

    def subtract(a, b):
        # The first mixing pass can overflow a signed int for large seeds.
        value = ((a - b + 2**31) & 0xffffffff) - 2**31
        return value + modulus if value < 0 else value

    values = [0] * 56
    values[55] = previous = 161803398 - min(abs(seed), modulus)
    current = 1
    for i in range(1, 55):
        slot = (21 * i) % 55
        values[slot] = current
        current, previous = subtract(previous, current), current
    for _ in range(4):
        for i in range(1, 56):
            values[i] = subtract(values[i], values[1 + (i + 30) % 55])
    i, j = 0, 21
    while True:
        i, j = i % 55 + 1, j % 55 + 1
        values[i] = min(subtract(values[i], values[j]), modulus - 1)
        yield values[i] * (1.0 / modulus)


def choose_action(env, network, policy, draws=None):
    ids, features = env.candidates(len(network) - 1)
    if policy == "uniform":
        return ids[int(next(draws) * len(ids))]
    logits = np.tanh(features @ network[:-1]) @ network[-1]
    if policy == "sampled":
        weights = np.exp((logits - logits.max()) / .85)
        threshold = next(draws) * weights.sum()
        index = np.searchsorted(np.cumsum(weights), threshold, side="right")
        return ids[min(int(index), len(ids) - 1)]
    return ids[int(logits.argmax())]


def read_log(path):
    seed = origin = None
    actions = []
    trim = False
    with path.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            if line.startswith("SUSHI start seed="):
                seed = int(line.split("=", 1)[1])
            elif line.startswith("SUSHI scene-start "):
                origin = int(line.split()[-1])
            elif origin is None and line.startswith("SUSHI scene "):
                origin = round(float(line.split()[-1]) * HZ)
            elif line.startswith("SUSHI event "):
                actions.append(int(line[12:].split("|", 1)[0]))
            elif line.startswith("SUSHI first-cut "):
                trim = True
    if seed is None:
        raise ValueError("No SUSHI start seed in the log")
    return seed, origin, actions, trim


def read_case(dataset, case):
    manifest = json.loads((OUT / (dataset + ".json")).read_text(encoding="utf-8"))
    run = next((r for r in manifest["runs"] if str(r.get("case_id", r["seed"])) == case), None)
    if run is None:
        raise ValueError(f"Unknown case {case} in {dataset}")
    with np.load(OUT / (dataset + ".npz"), allow_pickle=False) as archive:
        origin = archive.get(case + "_scene_start_frame", run.get("scene_start_frame"))
        actions = archive[case + "_acts"].tolist()
        return run["seed"], None if origin is None else int(origin), actions, run.get("trim_decisions", False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed", type=int, help="Signed 32-bit player seed")
    source.add_argument("--log", type=Path, help="Native player.log containing SUSHI event lines")
    source.add_argument("--case", nargs=2, metavar=("DATASET", "CASE_ID"), help="Use a numeric capture in results/")
    play = parser.add_mutually_exclusive_group()
    play.add_argument("--actions", type=int, nargs="+", help="Strategic action IDs for --seed")
    play.add_argument("--policy", choices=NETWORKS, help="Choose actions with a native reference policy")
    parser.add_argument("--policy-seed", type=int, help="C# actor seed for uniform/sampled (default: seed + 93000)")
    parser.add_argument("--steps", type=int, help="Stop after this many actions (default: all supplied)")
    parser.add_argument("--scene-start-frame", type=int, help="Scene clock at the first input, in 60 Hz ticks")
    parser.add_argument("--trim-decisions", action="store_true", help="Enable the extra pre-first-cut decision")
    args = parser.parse_args()
    if (args.actions or args.policy) and args.seed is None:
        parser.error("--actions and --policy require --seed")
    if args.policy_seed is not None and args.policy not in ("uniform", "sampled"):
        parser.error("--policy-seed requires --policy uniform or sampled")
    if args.steps is not None and args.steps < 0:
        parser.error("--steps must be nonnegative")
    try:
        if args.log:
            seed, clock, actions, trim = read_log(args.log)
            if not actions and args.steps != 0:
                parser.error("No SUSHI event lines. Use --steps 0 for the opening only.")
        elif args.case:
            seed, clock, actions, trim = read_case(*args.case)
        else:
            seed, clock, actions, trim = args.seed, None, args.actions or [], False
        if not -(2**31) <= seed < 2**31:
            parser.error("The native seed must be a signed 32-bit integer")
        if args.scene_start_frame is not None:
            clock = args.scene_start_frame
        env = PlanningEnv(mode="unity", trim_decisions=trim or args.trim_decisions)
        env.reset(seed, scene_start_frame=clock)
        metadata = {}
        if args.policy:
            metadata["policy"] = args.policy
            path = network_path(args.policy)
            metadata["network"] = path.relative_to(OUT).as_posix()
            network = np.loadtxt(path, delimiter=",")
            draws = None
            if args.policy in ("uniform", "sampled"):
                actor_seed = args.policy_seed if args.policy_seed is not None else default_policy_seed(seed)
                if not -(2**31) <= actor_seed < 2**31:
                    parser.error("The policy seed must be a signed 32-bit integer")
                metadata["policy_seed"] = actor_seed
                draws = action_draws(actor_seed)
            while env.actions() and (args.steps is None or len(actions) < args.steps):
                action = choose_action(env, network, args.policy, draws)
                env.step(action)
                actions.append(action)
        else:
            actions = actions[:args.steps]
            for i, action in enumerate(actions):
                if action not in env.actions():
                    parser.error(f"Action {i + 1} ({action}) unavailable on frame {env.frame}. "
                                 f"Check the scene clock and input timing. Legal actions: {env.actions()}")
                env.step(action)
        if args.steps is not None and args.steps > len(actions):
            parser.error(f"--steps must be between 0 and {len(actions)}")
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(seed=seed, scene_start_frame=env.scene_start_frame,
                          estimated_clock=clock is None, steps=len(actions), frame=env.frame,
                          observation=env.observe(), legal_actions=env.actions(), **metadata), ensure_ascii=False))


if __name__ == "__main__":
    main()
