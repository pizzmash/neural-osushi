"""Classify idle refill time using the actual input opportunity and visible tray capacity."""
import argparse
from collections import Counter
import json
from scheduling_probe import remaining_orders
from kitchen_env import KitchenEnv
from finish_eval import model, OUT, save, working_player

def probe(worker,seed,config):
    seconds=Counter()
    extra=Counter()
    examples=[]
    with KitchenEnv(worker,period_ms=17,menu=model(config)) as env:
        s,info=env.reset(seed)
        empty_at=None
        while True:
            action=info["guide"]
            nxt,_,done,_,info=env.step(action)
            if s["rice_refill"] and s["rice"]==0:
                if empty_at is None: empty_at=s["time_ms"]
                dt=(s["time_ms"]-nxt["time_ms"])/1000
                before=Counter(s[f"fillet_{j}"] for j in range(10))
                after=Counter(nxt[f"fillet_{j}"] for j in range(10))
                for f in range(3):
                    if after[f]<=before[f]: continue
                    wanted=remaining_orders(s)
                    if before[f]<wanted[f]: continue
                    extra[f]+=1
                    if len(examples)<12:
                        examples.append(dict(time_ms=s["time_ms"],fish=f,ready_before=[before[j] for j in range(3)],
                                             needed_now=[wanted[j] for j in range(3)],
                                             ready_after=after[f],all_slice_orders_covered=all(before[j]>=wanted[j] for j in range(3))))
                if s["phase"]==1 or (s["phase"] in (2,4) and action==0):
                    free=sum(s[f"fillet_{j}"]==-1 for j in range(10))
                    if s["board_making"] or s["busy"] or s["board_moving"]: label="animation"
                    elif s["time_ms"]<=10000: label="last_ten"
                    elif free<=2: label="tray_two_or_fewer_free"
                    elif empty_at-s["time_ms"]>=6500: label="last_1_5_refill"
                    else: label="spare_capacity"
                    seconds[label]+=dt
            else: empty_at=None
            s=nxt
            if done: break
        return dict(seed=seed,config=config,score=env.result["score"],seconds=seconds,surplus_cuts=extra,examples=examples)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=16100)
    p.add_argument("--selected",action="store_true")
    p.add_argument("--batch",action="store_true")
    args=p.parse_args()
    if args.selected or args.batch:
        dev=json.loads((OUT/("batch-dev.json" if args.batch else "finish-refine.json")).read_text())
        config=dev["cases"][dev["selected"]]
        seeds=[args.seed,args.seed+1] if args.batch else [args.seed]
        worker=working_player()
        rows=[probe(worker,seed,config) for seed in seeds]
        save(OUT/("refill-batch-probe.json" if args.batch else "refill-selected-probe.json"),rows)
        print([(r["seconds"],r["surplus_cuts"]) for r in rows])
        raise SystemExit()
    rows=[probe(working_player(),args.seed,case) for case in [(0,0,0),(2,20,1)]]
    save(OUT/"refill-diagnosis.json",rows)
    print(rows,flush=True)
