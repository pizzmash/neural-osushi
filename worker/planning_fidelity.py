"""Differential checks against recorded play, including closed-loop policy choices."""
import argparse
from collections import Counter, defaultdict
import json

import numpy as np

from planning_env import OUT, PlanningEnv
from planning_eval import INDEX, CAP, data, orders, raw, tickets, compare_state, write


def observed_events(frames):
    times = (180000 - frames[:, 0]) / 1000
    inventory = np.array([raw(frame) for frame in frames])
    events = []

    def emit(indices, kind, item):
        events.extend((float(times[i]), kind, item(i) if callable(item) else item) for i in indices)

    for f in range(9):
        delta = np.diff(inventory[:, f])
        emit(np.flatnonzero(delta == -1) + 1, "use", f)
        emit(np.flatnonzero(delta == CAP[f]) + 1, "refill", f)
        flag = ("rice_refill", "nori_refill")[f - 7] if f >= 7 else f"raw_refill_{f}"
        change = np.diff(frames[:, INDEX[flag]])
        emit(np.flatnonzero(change == 1) + 1, "refill_start", f)
        emit(np.flatnonzero(change == -1) + 1, "refill_end", f)
    for f in range(3):
        count = (frames[:, 32:42] == f).sum(axis=1)
        emit(np.flatnonzero(np.diff(count) == 1) + 1, "cut", f)
    for p in range(4):
        delta = np.diff(frames[:, INDEX[f"open_{p}"]])
        emit(np.flatnonzero(delta == 1) + 1, "open", p)
        emit(np.flatnonzero(delta == -1) + 1, "close", p)
        first = frames[:, INDEX[f"served_{p}_0"]]
        emit(np.flatnonzero((first[:-1] >= 0) & (first[1:] < 0)) + 1, "clear", p)
        for slot in range(3):
            fish = frames[:, INDEX[f"served_{p}_{slot}"]]
            emit(np.flatnonzero((fish[:-1] < 0) & (fish[1:] >= 0)) + 1,
                 "placed", lambda i: (p, int(fish[i])))
    changes = np.diff(frames[:, 1], prepend=0)
    emit(np.flatnonzero(changes), "points", lambda i: int(changes[i]))
    return sorted(events, key=lambda event: event[0])


def event_errors(real, model):
    # Match the nth occurrence of each typed event and keep missing/extra counts.
    def indexed(events):
        counts = Counter()
        result = {}
        for when, kind, item in events:
            key = (kind, item)
            result[(kind, item, counts[key])] = when
            counts[key] += 1
        return result

    actual, simulated = indexed(real), indexed(model)
    by_kind = defaultdict(lambda: dict(missing=0, extra=0, errors=[]))
    common = []
    for key in actual.keys() | simulated.keys():
        row = by_kind[key[0]]
        if key not in actual:
            row["extra"] += 1
        elif key not in simulated:
            row["missing"] += 1
        else:
            row["errors"].append(abs(actual[key] - simulated[key]))
            common.append((actual[key], simulated[key]))
    output = {}
    for kind, row in by_kind.items():
        errors = row.pop("errors")
        output[kind] = dict(row, matched=len(errors),
                            mae_s=float(np.mean(errors)) if errors else None,
                            p95_s=float(np.quantile(errors, .95)) if errors else None)
    # Only compare nearby distinguishable events. Reference ties carry no order information.
    common.sort()
    reversals = comparable = 0
    for i, (t, s) in enumerate(common):
        for next_t, next_s in common[i + 1:]:
            if next_t - t > 1:
                break
            if next_t - t > .018:
                comparable += 1
                reversals += int(next_s < s - .018)
    return dict(by_event=output, comparable_pairs=comparable, reversed_pairs=reversals)


def new_env(g, seed, trace=False, factory=PlanningEnv):
    env = factory(record_events=trace)
    metadata = {"scene_start_frame":g["scene_start_frame"]} if "scene_start_frame" in g and hasattr(env,"scene_start_frame") else {}
    env.reset(seed, *orders(g["frames"]), **metadata)
    env.now = (180000 - int(g["obs"][0, 0])) / 1000
    return env


def replay(g, seed, factory=PlanningEnv):
    env = new_env(g, seed, True, factory)
    input_frames = np.searchsorted(-g["frames"][:,0], -g["obs"][:,0]) + 1
    frame_errors = []
    metrics = []
    mismatch = None
    for i, (x, a) in enumerate(zip(g["obs"], g["acts"])):
        a = int(a)
        legal = env.actions()
        frame_errors.append(abs(env.now * 60 - input_frames[i]))
        metrics.append(dict(compare_state(env, x), mask=sum(1 << k for k in legal) == int(g["masks"][i])))
        if a not in legal:
            mismatch = dict(decision=i, requested=a, legal=legal, model_s=env.now,
                            reference_s=(180000-int(x[0]))/1000)
            break
        env.step(a)
    if mismatch is None:
        env.advance(180 - env.now)
    ref_end = mismatch["reference_s"] if mismatch else 180.
    frame_slice = g["frames"][g["frames"][:, 0] >= 180000 - round(ref_end * 1000)]
    if mismatch is None:
        frame_slice = np.vstack([frame_slice, g["terminal"]])
    events = event_errors(observed_events(frame_slice),
                          [v for v in env.journal if v[1] != "accepted"])
    elapsed = [r["time_error_s"] for r in metrics]
    return dict(total=len(g["acts"]), executed=len(metrics)-int(mismatch is not None),
                mismatch=mismatch, real_score=int(g["terminal"][1]),
                model_score=env.points if mismatch is None else None,
                mean_frame_error=float(np.mean(frame_errors)),
                mean_time_error_s=float(np.mean(elapsed)), p95_time_error_s=float(np.quantile(elapsed,.95)),
                exact={k:float(np.mean([v[k] for v in metrics])) for k in metrics[0] if k != "time_error_s"},
                events=events)


def closed_loop(g, seed, policy, network, draws, factory=PlanningEnv):
    env = new_env(g, seed, factory=factory)
    prefix = 0
    mismatch = None
    n = 0
    while env.now < 180:
        ids, features = env.candidates(len(network)-1)
        if policy in ("uniform", "sampled"):
            if draws is None or n >= len(draws):
                break
            if policy == "uniform":
                j = min(len(ids)-1, int(draws[n] * len(ids)))
            else:
                logits = np.tanh(features @ network[:-1]) @ network[-1]
                weights = np.exp((logits - logits.max()) / .85)
                j = min(len(ids)-1, int(np.searchsorted(np.cumsum(weights), draws[n] * weights.sum(), side="right")))
        else:
            j = int((np.tanh(features @ network[:-1]) @ network[-1]).argmax())
        action = ids[j]
        if n < len(g["acts"]) and mismatch is None:
            reference = int(g["acts"][n])
            if action == reference:
                prefix += 1
            else:
                state = g["obs"][n]
                ref_frame = int(np.searchsorted(-g["frames"][:,0], -state[0])) + 1
                ref_ids = {k for k in range(34) if int(g["masks"][n]) & (1 << k)}
                mismatch = dict(decision=n, model=action, reference=reference,
                                model_frame=env.now*60, reference_frame=ref_frame,
                                same_legal_mask=set(ids)==ref_ids,
                                reference_only=sorted(ref_ids-set(ids)), model_only=sorted(set(ids)-ref_ids),
                                differing_orders=[p for p,t in enumerate(tickets(state)) if t!=env.orders[p]],
                                differing_stock=[(f,env.stock[f],actual) for f,actual in enumerate(raw(state))
                                                 if env.stock[f]!=actual])
        env.step(action)
        n += 1
    return dict(common_prefix=prefix, first_different_choice=mismatch, model_decisions=n,
                episode_complete=env.now>=180, score=env.points if env.now>=180 else None,
                external_order_exhaustions=env.external_exhaustions)


def summarize(reports):
    episodes = [row["replay"] for row in reports]
    sizes = [r["executed"] + int(r["mismatch"] is not None) for r in episodes]
    total = sum(sizes)
    loops = [row for row in reports if "closed_loop" in row]
    return dict(
        games=len(episodes),
        actions_executed=sum(r["executed"] for r in episodes),
        actions_recorded=sum(r["total"] for r in episodes),
        replay_complete=sum(r["mismatch"] is None for r in episodes),
        replay_score_equal=sum(r["model_score"] == r["real_score"] for r in episodes),
        time_mae_s=sum(n*r["mean_time_error_s"] for r,n in zip(episodes,sizes))/total,
        state_exact={k:sum(n*r["exact"][k] for r,n in zip(episodes,sizes))/total for k in episodes[0]["exact"]},
        compared_closed_loop=len(loops),
        closed_loop_entire_stream_equal=sum(
            row["closed_loop"]["episode_complete"] and
            row["closed_loop"]["model_decisions"] == row["closed_loop"]["common_prefix"] == row["replay"]["total"]
            for row in loops),
        closed_loop_score_equal=sum(
            row["closed_loop"]["episode_complete"] and row["closed_loop"]["score"] == row["replay"]["real_score"]
            for row in loops),
        nearby_pairs=sum(r["events"]["comparable_pairs"] for r in episodes),
        reversed_pairs=sum(r["events"]["reversed_pairs"] for r in episodes))


def paired_initial_states(archive, manifest):
    checked = []
    for seed in manifest["test"]:
        group = [r for r in manifest["runs"] if r["seed"] == seed]
        first = archive[f"{group[0]['case_id']}_frames"][0]
        for r in group[1:]:
            assert np.array_equal(first, archive[f"{r['case_id']}_frames"][0])
        uniform = archive[f"{seed}-uniform_draws"]
        sampled = archive[f"{seed}-sampled_draws"]
        end = min(len(uniform),len(sampled))
        assert np.array_equal(uniform[:end],sampled[:end])
        checked.append(dict(seed=seed, matching_initial_fields=len(first), matching_policy_draws=end))
    return checked


def evaluate(name, report_name=None):
    manifest = json.loads((OUT / (name + ".json")).read_text())
    reports = []
    with np.load(OUT / (name + ".npz"), allow_pickle=False) as archive:
        for record in manifest["runs"]:
            seed = record["seed"]
            if seed not in manifest["test"]:
                continue
            case = record.get("case_id", seed)
            g = data(archive, case)
            policy = record.get("policy", "sampled" if seed % 2 else "greedy")
            row = dict(seed=seed, policy=policy, replay=replay(g, seed))
            draws = archive.get(f"{case}_draws")
            if draws is not None or policy not in ("sampled", "uniform"):
                network = np.loadtxt(OUT / record.get("network", manifest["model"]), delimiter=",")
                row["closed_loop"] = closed_loop(g, seed, policy, network, draws)
            reports.append(row)
        paired = paired_initial_states(archive, manifest) if name in ("planning-paired", "planning-tick-cal", "planning-tick-test", "planning-tick-confirm") else []
    write((report_name or name) + "-fidelity.json", dict(dataset=name, summary=summarize(reports), paired=paired, runs=reports))
    for row in reports:
        r = row["replay"]
        print(row["seed"], row["policy"], r["executed"], r["total"], r["real_score"],
              r["model_score"], round(r["mean_time_error_s"],3), row.get("closed_loop",{}).get("common_prefix"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["planning-reference", "planning-fresh", "planning-holdout", "planning-policies", "planning-paired", "planning-tick-cal", "planning-tick-test", "planning-tick-confirm"])
    evaluate(parser.parse_args().dataset)
