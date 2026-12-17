"""Compare clock changes on identical trajectories and audit observed within-frame order."""
import argparse
from collections import Counter, defaultdict
from functools import partial
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from planning_env import AFTER_INPUT, END_FRAME, OUT, PlanningEnv, REMAINING, WAIT_UNTIL, scene_duration_extra
from planning_eval import INDEX, PROBE_EVENTS, data, orders, write
from planning_fidelity import closed_loop, paired_initial_states, replay


def revision_factory(revision, folder):
    root = OUT.parent
    source = subprocess.check_output(["git", "-c", "safe.directory="+root.as_posix(), "-C", str(root),
                                      "show", revision+":worker/planning_env.py"])
    path = folder / (revision+".py")
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("clock_"+revision, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return partial(module.PlanningEnv, parameters=json.loads((OUT/"planning-parameters.json").read_text()))


def boundary_checks():
    e = PlanningEnv()
    for release in (10738,10739,10740,10753,10754,10755,10798,10799,10800):
        for extra in (0,1):
            e.reset(1,[(5,6,5)]*4)
            e.given[0] = [5,6]
            e.held = 5
            e.frame = release
            e.scene_start_frame = next(origin for origin in range(4800,4900)
                          if scene_duration_extra(origin,release,3) == extra)
            accepted = e._submit(0)
            e._advance_to(END_FRAME)
            assert accepted == (release < END_FRAME)
            assert len(e.given[0]) == 2+int(accepted)
            credit = release+1+45+extra
            assert e.points == (70*int(credit<=END_FRAME)+100*int(credit+15<=END_FRAME))
            assert not e.actions()

    # A ticket posted after input in frame f is first eligible on f+1.
    e.reset(2, [(5,6,5)]*4, [[(3,4,3)],[],[],[]])
    e.orders[0] = None
    e._schedule(101,"order",0,AFTER_INPUT)
    e._schedule(101,"points",70)
    e._advance_to(101)
    assert e.points == 70 and 12 not in e.actions()
    e._advance_to(102)
    assert 12 in e.actions()
    # Segmenting a public seconds-based wait leaves the same physical frame.
    n = e.frame
    for _ in range(10): e.advance(.0017)
    assert e.frame == n+1

    # Rice appearing before a new cut was accepted permits a clean cancellation.
    e.reset(3)
    e.board = 1
    e.cut(1)
    e.stock[7] = 0
    e.due_frame[7] = e.frame + 8
    e.usable_frame[7] = e.due_frame[7]+30
    e._schedule(e.due_frame[7], "refill", 7)
    e.step(33)
    assert e.cut_frame is None
    e.step(32)
    assert e.stock[1] == 9 and e.fillets.count(1) == 1

    def take_frame(refill=None):
        env = PlanningEnv(record_events=True)
        env.reset(7, [(5,6,5)]*4)
        if refill is not None:
            env.usable_frame[0] = refill
            env._schedule(refill, "refill", 0)
        env.step(20)
        return round(next(t for t,k,v in env.journal if k=="use" and v==7)*60)

    take = take_frame()
    assert take_frame(take) == take
    assert take_frame(take-1) > take


def inspect_probes(g, probe):
    previous_mask = None
    phases, same_frame, terminal = Counter(), Counter(), {}
    decisions = {int(f):int(seq) for f,seq,k,_,_ in probe if PROBE_EVENTS[k]=="decision"}
    score_calls = []
    for f,seq,k,v,us in probe:
        f,seq,v = int(f),int(seq),int(v)
        label = PROBE_EVENTS[k]
        if label.endswith("_orders"):
            if previous_mask is not None:
                for p in range(4):
                    bit = 1 << p
                    if (v ^ previous_mask) & bit:
                        name = ("open_" if v & bit else "close_")+label.split("_")[0]
                        phases[name] += 1
                        if f in decisions:
                            same_frame[name+("_before_decision" if seq<decisions[f] else "_after_decision")] += 1
            previous_mask = v
        if label == "credit_call":
            score_calls.append((f,v))
        elif label == "end":
            terminal = dict(frame=f, controls=v, clock_us=int(us))
    assert terminal["frame"] == END_FRAME and terminal["controls"]==len(g["frames"])==END_FRAME-1
    last_score = int(g["frames"][-1,1])
    assert last_score + sum(v for f,v in score_calls if f==END_FRAME) == int(g["terminal"][1])
    errors = np.abs(REMAINING[1:END_FRAME].astype(float) - g["frames"][:,0]/1000)
    fr = g["frames"]
    indices = np.searchsorted(-fr[:,0], -g["obs"][:,0]) + 1
    waits = Counter()
    for i in np.flatnonzero(g["acts"][:-1]==31):
        predicted = int(WAIT_UNTIL[indices[i]] - indices[i])
        actual = int(indices[i+1] - indices[i])
        waits[f"{predicted}/{actual}"] += 1
    deltas = Counter()
    paid = np.array([f for f,v in score_calls if v==70])
    for p in range(4):
        for slot in range(3):
            items = fr[:,INDEX[f"served_{p}_{slot}"]]
            for placed in np.flatnonzero((items[:-1] < 0) & (items[1:] >= 0)) + 2:
                if placed+46 > len(fr):
                    continue
                free = np.flatnonzero(fr[placed-1:,2] != 6)
                awarded = paid[paid > placed]
                if len(free) and len(awarded):
                    deltas[int(awarded[0] - placed - free[0])] += 1
    return dict(updates=dict(phases), simultaneous=dict(same_frame), terminal=terminal,
                wait_frames=dict(waits), credit_frames_after_return=dict(deltas),
                max_clock_display_error_ms=float(errors.max()*1000))


def fixed_input_study():
    name = "planning-tick-repeat"
    manifest = json.loads((OUT/(name+".json")).read_text())
    rows = []
    with np.load(OUT/(name+".npz")) as archive:
        for policy in ("logistics","sampled"):
            for probe_enabled in (False,True):
                group = [r for r in manifest["runs"] if r["policy"]==policy and r["frame_probe"]==probe_enabled]
                runs = [data(archive,r["case_id"]) for r in group]
                n = min(len(g["acts"]) for g in runs)
                prefix = next((i for i in range(n) if len({int(g["acts"][i]) for g in runs})>1),n)
                times = [int(np.searchsorted(-g["frames"][:,0],-g["obs"][prefix-1,0])+1) for g in runs]
                clocks = [np.searchsorted(-g["frames"][:,0],-g["obs"][:prefix,0])+1 for g in runs]
                low = int(np.argmin([r["score"] for r in group]))
                high = int(np.argmax([r["score"] for r in group]))
                gap = np.diff(clocks[low]) - np.diff(clocks[high])
                interval = int(np.abs(gap).argmax())
                stages = []
                for sample in (low,high):
                    beg,end = clocks[sample][interval:interval+2]-1
                    fr = runs[sample]["frames"][beg:end+1]
                    stages.append(dict(score=group[sample]["score"], interval_frames=int(end-beg),
                                       restock_changes=(np.flatnonzero(np.diff(fr[:,12])!=0)+1).tolist(),
                                       rice_consumed=(np.flatnonzero(np.diff(fr[:,8])==-1)+1).tolist()))
                rows.append(dict(policy=policy, probe=probe_enabled, scores=[r["score"] for r in group],
                                 largest_interval_at=interval, interval_comparison=stages,
                                 lengths=[len(g["acts"]) for g in runs], shared_prefix=prefix,
                                 final_common_input_frames=times))
    return rows


def variant_summary(rows):
    complete = [r for r in rows if r["model_score"] is not None]
    diffs = [r["model_score"]-r["real_score"] for r in complete]
    count = sum(r["compared"] for r in rows)
    closed_errors = [r["closed_score"]-r["real_score"] for r in rows if r["closed_score"] is not None]
    return dict(games=len(rows), complete=len(complete), score_equal=diffs.count(0),
                score_mae_complete=float(np.mean(np.abs(diffs))) if diffs else None,
                score_max_complete=max(map(abs,diffs),default=None),
                mean_frame_error=sum(r["frame_mae"]*r["compared"] for r in rows)/count,
                recorded=sum(r["total"] for r in rows), executed=sum(r["executed"] for r in rows),
                closed_exact_actions=sum(r["closed_actions_equal"] for r in rows),
                closed_score_equal=closed_errors.count(0), closed_scores=len(closed_errors),
                closed_mae=float(np.mean(np.abs(closed_errors))) if closed_errors else None,
                closed_max=max(map(abs,closed_errors),default=None),
                external_exhaustions=sum(r["external_exhaustions"] for r in rows))


def compare(name):
    manifest = json.loads((OUT/(name+".json")).read_text())
    rows, probes = defaultdict(list), []
    models = {}
    with tempfile.TemporaryDirectory() as temp, np.load(OUT/(name+".npz")) as ar:
        candidates = {"old":revision_factory("473ae63",Path(temp)),
                      "frames_only":revision_factory("97de851",Path(temp)), "current":PlanningEnv}
        paired = paired_initial_states(ar,manifest)
        for r in manifest["runs"]:
            key,seed,policy = r["case_id"],r["seed"],r["policy"]
            g=data(ar,key)
            if r["network"] not in models:
                models[r["network"]] = np.loadtxt(OUT/r["network"],delimiter=",")
            if key+"_probe" in ar:
                probes.append(inspect_probes(g,ar[key+"_probe"]))
            for tag,factory in candidates.items():
                fixed=replay(g,seed,factory)
                closed=closed_loop(g,seed,policy,models[r["network"]],ar.get(key+"_draws"),factory)
                rows[tag].append(dict(case=key, seed=seed, policy=policy, real_score=fixed["real_score"],
                                      executed=fixed["executed"],total=fixed["total"],model_score=fixed["model_score"],
                                      compared=fixed["executed"]+int(fixed["mismatch"] is not None),
                                      mismatch=fixed["mismatch"],frame_mae=fixed["mean_frame_error"],
                                      closed_score=closed["score"], first_different_choice=closed["first_different_choice"],
                                      closed_actions_equal=closed["episode_complete"] and
                                      closed["model_decisions"]==closed["common_prefix"]==fixed["total"],
                                      external_exhaustions=closed["external_order_exhaustions"]))
    stats = {name:variant_summary(cases) for name,cases in rows.items()}
    pair_deltas = []
    for seed in manifest["test"]:
        per = {r["policy"]:r for r in rows["current"] if r["seed"]==seed}
        a,b=per["logistics"],per["greedy"]
        pair_deltas.append(dict(seed=seed, real=a["real_score"]-b["real_score"],
                                model=a["closed_score"]-b["closed_score"],
                                exhaustions=a["external_exhaustions"]+b["external_exhaustions"]))
    write(name+"-clock-study.json",dict(summary=stats, cases=rows, input_pairs=paired, probes=probes,
                                        logistics_minus_basic=pair_deltas))
    print(name,stats,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("datasets",nargs="*")
    args=parser.parse_args()
    boundary_checks()
    for name in args.datasets: compare(name)
    if (OUT/"planning-tick-repeat.npz").exists():
        write("planning-clock-repeats.json",dict(runs=fixed_input_study()))
