"""Evaluate a released policy on complete episodes without a game process."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fresh_trim_policy import FreshPolicy
from planning_env import END_FRAME, OUT, PlanningEnv
from token_policy import Policy
from token_state import ObservationHistory, pack, simulation_state


MODELS = {
    "expanded-phase4": "expanded-strategy/phase4/candidate.pt",
    "expanded-paired": "expanded-strategy/paired/candidate.pt",
    "expanded-mc": "expanded-strategy/mc/best.pt",
    "expanded-ppo": "expanded-strategy/ppo-final/best.pt",
    "trajectory": "offline-policy-v2/trajectory/best.pt",
}


def evaluate(model, first, count, device="cpu"):
    path = OUT / MODELS[model]
    manifest = json.loads((OUT / "checksums.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[MODELS[model]]:
        raise ValueError(f"Checkpoint checksum mismatch: {path.name}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    expanded = ck["arch"] == "fresh-trim"
    prior = np.loadtxt(OUT / "sim-ppo-v1/stage-4.csv", delimiter=",")
    net = FreshPolicy(prior.shape) if expanded else Policy(ck["arch"], prior)
    net.load_state_dict(ck["state"])
    net.to(device).eval()
    results = []
    for start in range(first, first + count, 128):
        seeds = range(start, min(start + 128, first + count))
        envs = [PlanningEnv(trim_decisions=expanded) for _ in seeds]
        histories = [ObservationHistory(expanded) for _ in seeds]
        for env, seed in zip(envs, seeds):
            env.reset(seed)
        live = list(range(len(envs)))
        with torch.inference_mode():
            while live:
                observations, rows, ids = [], [], []
                for idx in live:
                    env = envs[idx]
                    observations.append(simulation_state(env, histories[idx], ck["forecast"]))
                    choices, features = env.candidates(44)
                    x, a = pack(features, choices)
                    rows.append(x)
                    ids.append(a)
                tensors = [torch.as_tensor(np.stack(t), device=device) for t in (observations, rows, ids)]
                logits, _ = net(*tensors)
                for i, column in enumerate(logits.argmax(1).tolist()):
                    envs[live[i]].step(int(ids[i][column]))
                live = [i for i in live if envs[i].frame < END_FRAME]
        results.extend(dict(seed=s, score=e.points, deliveries=e.deliveries, wrong=e.wrong)
                       for s,e in zip(seeds,envs))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="expanded-phase4")
    parser.add_argument("--seed", type=int, default=317200344)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    torch.set_num_threads(1)
    rows = evaluate(args.model,args.seed,args.count,args.device)
    scores = np.array([row["score"] for row in rows])
    print(json.dumps(dict(model=args.model, count=len(rows), mean=float(scores.mean()),
                          minimum=int(scores.min()), maximum=int(scores.max()), games=rows), indent=2))
