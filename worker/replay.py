"""Replay an identical primitive input tape on the fixed-clock visible and headless player."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
from kitchen_env import ACTIONS, KitchenEnv
from experiment import ROOT,save
from check_kitchen import compare


def execute(worker, seed, tape, visible):
    with KitchenEnv(worker,visible=visible,period_ms=600,paired=True) as env:
        obs,info=env.reset(seed)
        frames=[]
        rewards=[]
        for action in tape:
            frames.append(dict(state=obs,guide=info["guide"],action=action))
            obs,reward,done,_,info=env.step(action)
            rewards.append(reward)
            if done: break
        if not done or len(rewards)!=len(tape) or sum(rewards)!=env.result["score"]:
            raise ValueError("Tape and episode length or reward differ.")
        save(env.out/"decisions.json",frames)
        meta=dict(env.result,trace_path=str(env.out))
        save(env.out/"kitchen-result.json",meta)
        return env.out/"kitchen-result.json"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("worker",type=Path)
    p.add_argument("--tape",type=Path,default=ROOT/"results/replay-seed78.json")
    a=p.parse_args()
    data=json.loads(a.tape.read_text())
    if data["actions_schema"]!=list(ACTIONS): raise ValueError("Controller version changed")
    with ThreadPoolExecutor(2) as pool:
        outputs=list(pool.map(lambda v:execute(a.worker,data["seed"],data["tape"],v),(False,True)))
    report=compare(*outputs)
    save(ROOT/"results/open-loop-replay.json",report)
    print(report)
    if not report["exact"]: raise SystemExit(1)
