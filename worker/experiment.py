"""Train and evaluate a plate-selection policy using completed episodes in the Unity player."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import uuid

from trial import run

N = 6
ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "results" / "plate-policy.json"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    # The WSL share can briefly deny a Windows rename while a progress reader has
    # the previous file open. Keep the old JSON intact until the rename succeeds.
    for attempt in range(8):
        try:
            temp.replace(path)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or attempt == 7:
                raise
            time.sleep(min(.05 * 2 ** attempt, 1.))


def batch(worker, jobs, parallel):
    start = time.perf_counter()

    def execute(job):
        seed, policy, weights, explore, visible = job
        out = ROOT / "captures" / "episodes" / uuid.uuid4().hex
        config = dict(SUSHI_POLICY=policy, SUSHI_WEIGHTS=",".join(map(str, weights)),
                      SUSHI_POLICY_SEED=str(seed + 90001), SUSHI_EXPLORE=str(int(explore)),
                      SUSHI_PERIOD_MS="600")
        result = run(worker, out, seed, 0, visible=visible, extra_env=config)
        result.update(policy=policy, path=str(out.relative_to(ROOT).as_posix()))
        return result

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        outcomes = list(pool.map(execute, jobs))
    return outcomes, time.perf_counter() - start


def gradient(episode, weights):
    path = ROOT / episode["path"] / "player.log"
    decisions = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("SUSHI choice "):
            remaining, score, pick, matrix = line[13:].split("|")
            features = [[float(v) for v in row.split(",")] for row in matrix.split(";")]
            decisions.append((float(remaining), int(score), int(pick), features))
    if not decisions:
        raise ValueError(f"No recorded choices in {path}")
    # Reward is the change in the actual score. Subtract a time cost at a fixed
    # rate to account for cursor travel. With a fixed episode length this is a
    # constant shift in undiscounted episode return.
    score_after, time_after, future = episode["score"], 0.0, 0.0
    observations = []
    for left, before, action, rows in reversed(decisions):
        reward = (score_after - before - 3.0 * (left-time_after)) / 100.0
        future = reward + 0.90 * future
        logits = [sum(w*x for w,x in zip(weights,row)) for row in rows]
        mass = [math.exp(v-max(logits)) for v in logits]
        probs = [p/sum(mass) for p in mass]
        grad_log = [rows[action][k] - sum(p*row[k] for p,row in zip(probs,rows)) for k in range(N)]
        observations.append((future, grad_log))
        score_after, time_after = before, left
    return observations


def train(worker, epochs, parallel):
    fingerprint = hashlib.sha256((worker / "Make_it_Sushi_Data/Managed/SushiResearchAgent.dll").read_bytes()).hexdigest()
    if MODEL.exists():
        state = json.loads(MODEL.read_text(encoding="utf-8"))
        if state["agent"] != fingerprint:
            raise ValueError("Checkpoint belongs to another agent build")
    else:
        state = dict(agent=fingerprint, weights=[0.]*N, first=[0.]*N, second=[0.]*N,
                     gamma=0.90, batch_size=4, learning_rate=0.30, curve=[])
    for epoch in range(len(state["curve"]), epochs):
        w = state["weights"]
        jobs = [(1000+4*epoch+i, "learned", w, True, False) for i in range(4)]
        runs, seconds = batch(worker, jobs, parallel)
        data = [pair for r in runs for pair in gradient(r,w)]
        baseline = statistics.mean(target for target,g in data)
        for k in range(N):
            g = statistics.mean((target-baseline)*d[k] for target,d in data)
            state["first"][k] = .9*state["first"][k] + .1*g
            state["second"][k] = .999*state["second"][k] + .001*g*g
            m = state["first"][k]/(1-.9**(epoch+1))
            v = state["second"][k]/(1-.999**(epoch+1))
            w[k] += state["learning_rate"]*m/(math.sqrt(v)+1e-8)
        state["curve"].append(dict(epoch=epoch+1, seconds=seconds, decisions=len(data), runs=runs, weights=list(w)))
        save(MODEL, state)
        print(f"Epoch {epoch+1}: mean {statistics.mean(r['score'] for r in runs):.1f}", flush=True)


def evaluate(worker, parallel, count):
    state = json.loads(MODEL.read_text(encoding="utf-8"))
    jobs = [(8000+i, p, state["weights"], False, False)
            for i in range(count) for p in ("fixed","random","rule","learned")]
    results, seconds = batch(worker, jobs, parallel)
    stats = {}
    for policy in ("fixed","random","rule","learned"):
        scores = [r["score"] for r in results if r["policy"]==policy]
        stats[policy] = dict(mean=statistics.mean(scores), median=statistics.median(scores),
                             min=min(scores), max=max(scores), scores=scores)
    save(ROOT/"results"/"held-out.json", dict(seconds=seconds, runs=results, stats=stats))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train","evaluate","watch"])
    p.add_argument("worker", type=Path)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--seed", type=int, default=9200)
    a = p.parse_args()
    if a.mode == "train":
        train(a.worker,a.epochs,a.parallel)
    elif a.mode == "evaluate":
        evaluate(a.worker,a.parallel,a.count)
    else:
        w = json.loads(MODEL.read_text(encoding="utf-8"))["weights"]
        runs, sec = batch(a.worker, [(a.seed,"learned",w,False,True)],1)
        save(ROOT/"results"/f"visible-{a.seed}.json",runs[0])
        print(json.dumps(runs[0]))
