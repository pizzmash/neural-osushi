"""Check whether a last-20-second completion preference realizes actual extra bonuses."""
import argparse
import hashlib
from collections import Counter
from finish_eval import model, OUT, working_player, save
from kitchen_env import KitchenEnv

def remaining(s,i):
    if not s[f"open_{i}"]: return Counter()
    wanted=Counter(s[f"want_{i}_{j}"] for j in range(3))
    served=Counter(s[f"served_{i}_{j}"] for j in range(3))
    return Counter({k:v for k,v in (wanted-served).items() if k>=0})

def play(worker,seed,window):
    config=model((0,window,0))
    actions=hashlib.sha256()
    fork=None
    deliveries=[]
    with KitchenEnv(worker,menu=config,period_ms=config["period_ms"],paired=True) as env:
        s,info=env.reset(seed)
        while True:
            action=info["guide"]
            if s["time_ms"]<=20000 and fork is None: fork=dict(s)
            if fork is None: actions.update(bytes([action]))
            nxt,_,done,_,info=env.step(action)
            if fork is not None and s["phase"]==0 and nxt["phase"]==6:
                plate=s["plate_cursor"]
                left=[sum(remaining(s,i).values()) for i in range(4)]
                deliveries.append(dict(remaining_ms=s["time_ms"],plate=plate,fish=s["board_piece"],
                                       left_on_each_ticket=left,completes_ticket=left[plate]==1))
            s=nxt
            if done: break
        log=(env.out/"player.log").read_text(encoding="utf-8",errors="replace")
        fields=next(k for k in log.splitlines() if k.startswith("SUSHI endgame ")).split(" ",2)[2].split("|")
        return dict(prefix=actions.hexdigest(),at_20s=fork,deliveries=deliveries,late_bonuses=int(fields[1]),
                    late_points=int(fields[2]),score=env.result["score"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",default=16104,type=int)
    args=p.parse_args()
    worker=working_player()
    baseline=play(worker,args.seed,0)
    finish=play(worker,args.seed,20)
    same=baseline["at_20s"]==finish["at_20s"]
    save(OUT/"closing-probe.json",dict(seed=args.seed,same_observation=same,
         same_prefix=baseline["prefix"]==finish["prefix"],baseline=baseline,completion=finish))
    print(same,baseline["score"],finish["score"],baseline["late_bonuses"],finish["late_bonuses"])
