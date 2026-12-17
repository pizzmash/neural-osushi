"""Regression checks at event boundaries, plus measured timing evidence from calibration games."""
from collections import Counter, defaultdict
import json
import math

import numpy as np

from planning_env import CAP, NORI, OUT, PlanningEnv, RICE
from planning_eval import INDEX, data, raw, write


def boundary_checks():
    env = PlanningEnv(record_events=True)
    env.reset(1, [(3, 5, 6), (1, 1, 0), (4, 2, 2), (6, 3, 5)])
    env.stock[RICE] = env.stock[NORI] = 1
    env.step(12)
    used = {item:t for t,kind,item in env.journal if kind == "use"}
    placed = next(t for t,kind,_ in env.journal if kind == "placed")
    assert math.isclose(used[NORI] - used[RICE], 72/60)
    assert math.isclose(placed - used[RICE], 112/60)
    filled = env.due[RICE]
    env.advance(filled-env.now)
    assert env.stock[RICE] == CAP[RICE] and env.refilling[RICE]
    try:
        env.make(5)
    except ValueError:
        pass
    else:
        raise AssertionError("Assembly accepted during the restock lock")
    env.advance(.5)
    assert not env.refilling[RICE]

    env.reset(2)
    for item in (5, 6):
        env.stock[item] = 1
        env.consume(item)
    env.advance(2)
    assert math.isclose(env.due[6] - env.due[5], .3)
    first = env.due[5]
    env.advance(first-env.now)
    assert env.input_blocked_until > env.now
    env._event(env.now+.1, "points", 70)
    env.advance(.11)
    assert env.points == 70 and env.input_blocked_until > env.now

    env.reset(3, [(5, 6, 5)]*4)
    for fish in (5, 6, 5):
        env.make(fish)
        env.deliver(0)
    env.advance(env.params["close_delay"]+.001)
    assert env.orders[0] is None and len(env.given[0]) == 3
    env.advance(121/60)
    assert env.orders[0] is None and env.given[0] == [] and env.points == 310
    snapshot = env.clone()
    env.advance(1)
    refreshed = env.observe()
    assert refreshed["orders"][0] is not None
    env.restore(snapshot)
    env.advance(1)
    assert refreshed == env.observe()


def timing_evidence(name):
    samples = defaultdict(Counter)
    manifest = json.loads((OUT/(name+".json")).read_text())
    seeds = manifest["calibration"] or manifest["test"]
    with np.load(OUT/(name+".npz"), allow_pickle=False) as archive:
        for case in manifest["runs"]:
            if case["seed"] not in seeds:
                continue
            frames = data(archive,case.get("case_id",case["seed"]))["frames"]
            qty = np.array([raw(v) for v in frames])
            for f in range(9):
                flag = ("rice_refill","nori_refill")[f-7] if f >= 7 else f"raw_refill_{f}"
                active = frames[:,INDEX[flag]]
                for start in np.flatnonzero(np.diff(active)==1)+1:
                    filled = np.flatnonzero((qty[start:-1,f]==0)&(qty[start+1:,f]==CAP[f]))+start+1
                    end = np.flatnonzero(np.diff(active[start:])==-1)+start+1
                    if not len(filled) or not len(end):
                        continue
                    full = filled[0]
                    if f < 7:
                        others = int(frames[start,19:32:2].sum())-1
                        samples[f"raw_refill_with_{others}_others"][int(full-start)]+=1
                    else:
                        samples[f"{flag}_to_count"][int(full-start)]+=1
                        samples[f"{flag}_count_to_release"][int(end[0]-full)]+=1
            rice_used = np.flatnonzero(np.diff(qty[:,RICE])==-1)+1
            credit = np.flatnonzero(np.diff(frames[:,1])==70)+1
            for p in range(4):
                for slot in range(3):
                    placed = frames[:,INDEX[f"served_{p}_{slot}"]]
                    for idx in np.flatnonzero((placed[:-1]<0) & (placed[1:]>=0))+1:
                        serving = int(placed[idx])
                        take = rice_used[rice_used<=idx]
                        if len(take):
                            wrapped = serving in (3,4)
                            nominal = int(take[-1]) + (112 if wrapped else 78)
                            if nominal < len(frames):
                                predicted = nominal
                                if frames[nominal,12]:
                                    end = np.flatnonzero(frames[nominal:,12] == 0)
                                    if len(end):
                                        predicted += int(end[0])+1
                                samples["placement_error_from_rice_and_input_lock"][int(idx-predicted)] += 1
                        if idx+46 < len(frames):
                            later = credit[credit>=idx]
                            lag = int(later[0]-idx) if len(later) else -1
                            samples["placement_to_credit"][lag] += 1
                opened = frames[:,INDEX[f"open_{p}"]]
                first = frames[:,INDEX[f"served_{p}_0"]]
                for closed in np.flatnonzero(np.diff(opened)==-1)+1:
                    clear = np.flatnonzero(first[closed:]<0)
                    next_order = np.flatnonzero(opened[closed:]>0)
                    if len(clear): samples["closed_to_clear"][int(clear[0])]+=1
                    if len(next_order): samples["closed_to_open"][int(next_order[0])]+=1
            nori_used = np.flatnonzero(np.diff(qty[:,NORI])==-1)+1
            for idx in nori_used:
                preceding = rice_used[rice_used<=idx]
                if len(preceding): samples["rice_to_seaweed"][int(idx-preceding[-1])]+=1
    return dict(seeds=seeds, units="reference frames", histograms={k:dict(v) for k,v in samples.items()})


if __name__ == "__main__":
    boundary_checks()
    write("planning-clock-evidence.json", dict(calibration=timing_evidence("planning-reference"),
                                              paired=timing_evidence("planning-paired")))
    print("Event boundary checks passed")
