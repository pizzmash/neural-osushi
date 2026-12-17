"""Capture bounded, local real-game references without changing policy weights."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from planning_eval import pack, pack_openings
from planning_seed import default_policy_seed, network_path
from strategy_experiment import OUT, game, working_player, selected_network, save


def capture_trim():
    from token_native import Predictor, run_player
    name = "planning-seed-trim"
    seeds = [9500, 325358340, 142797831, 13184800]
    model = OUT / "expanded-strategy/phase4/candidate.pt"
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if digest != json.loads(model.with_name("result.json").read_text())["sha256"]:
        raise ValueError("Changed expanded-phase4 checkpoint")
    worker = working_player()
    predictor = Predictor()

    def sample(seed):
        row = run_player(worker, seed, "../expanded-strategy/phase4/candidate.pt", predictor, rng_probe=True)
        fields = ("seed", "score", "served", "incorrect", "seconds", "audio", "path", "scene_start_frame")
        return dict({k: row[k] for k in fields}, policy="expanded-phase4", trim_decisions=True)

    try:
        with ThreadPoolExecutor(2) as pool:
            rows = list(pool.map(sample, seeds))
    finally:
        predictor.close()
    save(OUT / (name+".json"), dict(test=seeds, runs=rows, model_sha256=digest))
    pack(name)


def capture(name):
    if name == "planning-seed-openings":
        return pack_openings()
    if name == "planning-seed-trim":
        return capture_trim()
    ranges = {"planning-seed-policies": [9300124, 31004, 9500, 441],
              "planning-seed-native": [441, 9500, 0, -1, 2**31-1, -(2**31), 42, 13184800],
              "planning-tick-repeat": [30240], "planning-reference": range(29510, 29518), "planning-fresh": range(29730, 29736),
              "planning-holdout": range(29840, 29844), "planning-policies": range(30120, 30132),
              "planning-paired": range(30240, 30243), "planning-tick-cal": [30240, 30242],
              "planning-tick-test": range(30400, 30406), "planning-tick-confirm": range(30580, 30586)}
    seeds = list(ranges[name])
    policies = ("greedy", "logistics", "uniform", "sampled")
    crossed = name in ("planning-paired", "planning-tick-cal", "planning-tick-test", "planning-tick-confirm")
    if name == "planning-seed-policies":
        crossed = True
        cases = list(product(seeds, ("uniform", "sampled")))
    elif name == "planning-tick-repeat":
        # Interleave both instrument settings within each repeat and strategy.
        cases = [(30240, policy, rep, flag) for rep in range(3) for policy in ("sampled", "logistics")
                 for flag in ((True, False) if rep % 2 == 0 else (False, True))]
    elif name == "planning-seed-native":
        cases = [(seed, "greedy") for seed in seeds]
    elif crossed:
        cases = list(product(seeds, policies))
    elif name == "planning-policies":
        cases = [(s, policies[s % 4]) for s in seeds]
    else:
        cases = [(s, "sampled" if s % 2 else "greedy") for s in seeds]
    if name.startswith("planning-seed-") and not (OUT / "strategy-selection.json").is_file():
        model = network_path("greedy")
    else:
        model = selected_network()
    worker = working_player()

    def sample(case):
        seed, policy = case[:2]
        settings = {"SUSHI_EVENTS": "1", "SUSHI_PARITY": "1"}
        if name.startswith("planning-seed-"):
            settings.update(SUSHI_RNG_PROBE="1", SUSHI_FAST_START="1", SUSHI_LEAN="1")
        if name.startswith("planning-tick-") and (len(case) == 2 or case[3]):
            settings["SUSHI_FRAME_PROBE"] = "1"
        network = OUT / "strategy-input-stock.csv" if policy == "logistics" else model
        if policy in ("uniform", "sampled"):
            settings.update(SUSHI_RL_TEMP="85", SUSHI_SAMPLE_SEED=str(default_policy_seed(seed)))
        if policy == "uniform":
            settings["SUSHI_PROBE_UNIFORM"] = "1"
        row = dict(game(worker, seed, network, settings=settings), policy=policy, network=network.relative_to(OUT).as_posix())
        if policy in ("uniform", "sampled"):
            row["sample_seed"] = default_policy_seed(seed)
        if name == "planning-tick-repeat":
            row.update(case_id=f"{seed}-{policy}-{case[2]}-{int(case[3])}", repeat=case[2], frame_probe=case[3])
        elif crossed:
            row["case_id"] = f"{seed}-{policy}"
        return row

    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(sample, cases))
    calibration = seeds[:4] if name == "planning-reference" else []
    save(OUT / (name+".json"), dict(calibration=calibration, test=seeds[len(calibration):],
                                     runs=rows, model=model.relative_to(OUT).as_posix()))
    if name.startswith("planning-seed-"):
        pack(name)
    print(name, [(r["seed"],r["policy"],r["score"]) for r in rows], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    for flag in ("seed-native","seed-trim","seed-policies","seed-openings","fresh","holdout","policies","paired","tick-cal","tick-test","tick-repeat","tick-confirm"):
        group.add_argument("--"+flag, dest="name", action="store_const", const="planning-"+flag)
    capture(parser.parse_args().name or "planning-reference")
