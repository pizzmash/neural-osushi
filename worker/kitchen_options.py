"""Reward-based policy search over inventory targets, using the learned fish/customer policy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import statistics
import time
from kitchen_actor import GUIDE, OUT
from kitchen_pilot import rollout
from experiment import save
import json

# (minimum prep, coefficient for outstanding pieces, end-of-round cutoff in seconds)
CANDIDATES = [(1,0,0),(2,0,0),(3,0,0),(1,1,18),(1,.5,35),(2,.5,25)]


def choose(s, guide, params):
    fish = s["board_raw"]
    if s["phase"] != 3 or fish < 0 or s["board_raw_count"] <= 0:
        return guide
    inventory = [s[f"fillet_{i}"] for i in range(10)]
    if -1 not in inventory:
        return guide
    outstanding = 0
    for box in range(4):
        wanted = [s[f"want_{box}_{i}"] for i in range(3)]
        served = [s[f"served_{box}_{i}"] for i in range(3)]
        outstanding += max(0, wanted.count(fish) - served.count(fish))
    base, slope, cutoff = params
    target = min(5, base + int(slope * outstanding))
    if s["time_ms"] < cutoff * 1000:
        target = 1
    return 5 if inventory.count(fish) < target else guide


def play(worker, seed, params, visible=False, paired=False, record=False):
    def policy(state, info):
        return choose(state, info["guide"], params), None
    return rollout(worker, seed, policy, visible, paired, GUIDE, record)[0]


def measure(worker, candidates, seeds, parallel):
    jobs = [(candidate,seed) for seed in seeds for candidate in candidates]
    start = time.perf_counter()
    with ThreadPoolExecutor(parallel) as pool:
        runs = list(pool.map(lambda job: play(worker,job[1],job[0]),jobs))
    return dict(seconds=time.perf_counter()-start, candidates=candidates, seeds=list(seeds),
                means=[statistics.mean(r["score"] for r in runs[j::len(candidates)]) for j in range(len(candidates))],
                runs=runs)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["train","dev","evaluate"])
    parser.add_argument("worker",type=Path)
    parser.add_argument("--parallel",type=int,default=4)
    args=parser.parse_args()
    if args.mode=="train":
        report=measure(args.worker,CANDIDATES,range(4200,4204),args.parallel)
        order=sorted(range(len(CANDIDATES)),key=lambda i:-report["means"][i])
        report["finalists"]=[CANDIDATES[i] for i in order[:2]]
    elif args.mode=="dev":
        finalists=json.loads((OUT/"options-train.json").read_text())["finalists"]
        report=measure(args.worker,finalists,range(6700,6706),args.parallel)
        best=report["means"].index(max(report["means"]))
        save(OUT/"options-model.json",dict(parameters=finalists[best],development_mean=report["means"][best]))
    else:
        winner=json.loads((OUT/"options-model.json").read_text())["parameters"]
        report=measure(args.worker,[winner],range(8500,8516),args.parallel)
    save(OUT/f"options-{args.mode}.json",report)
    print(report["candidates"],report["means"],flush=True)
