"""Score complete games to select the cost of another cut and how to use raw-stock downtime."""
import argparse
import json
import random
import statistics
from concurrent.futures import ThreadPoolExecutor
from finish_eval import OUT, model, save, working_player
from inventory import play_model

# Each case sets the cost of another slice, prep during stockouts, ticket turnover, and input cadence.
# Refinement optionally adds the last-slice value and two menu-weight offsets (all in hundredths).
PARENT=(0,0,0,17)
CANDIDATES={
    "incumbent":PARENT, "demand":(80,1,0,17), "foresight":(32,1,0,17),
    "turnover":(65,1,2,17), "fast_demand":(80,1,0,12),
    "fast_foresight":(32,1,0,12), "fast_turnover":(65,1,2,12),
    "fast_finish":(95,1,4,12),
}
METRICS=("score","incorrect","served","late_bonuses","late_points","long_visits","longest_visit",
         "shortage_windows","shortage_seconds","shortage_cuts","shortage_wait_s",
         "make_without_rice_s","make_plus_staged_s","terminal_fillets","repeat_after_single")
LIVE_SEEDS=[19220,19221]

def read(name):
    return json.loads((OUT/f"prep-{name}.json").read_text(encoding="utf-8"))

def policy(parent,name,params):
    cut,blocked,turnover,period=params[:4]
    empty,ready,direct=params[4:] if len(params)>4 else (0,0,0)
    weights=list(parent["weights"])
    weights[2]+=ready/100
    weights[8]+=direct/100
    return dict(parent,weights=weights,variant=name,period_ms=period,schedule=dict(parent["schedule"],slice_cost=cut,
                stockout_prep=blocked,turnover=turnover,empty_slab=empty))

def evaluate(worker,parent,cases,seeds,visible=False):
    def play(job):
        n,s=job
        row=play_model(worker,s,policy(parent,n,cases[n]),visible=visible)
        if row.get("audio")!="muted": raise RuntimeError("Expected muted episode")
        return row
    with ThreadPoolExecutor(1 if visible else 4) as pool:
        rows=list(pool.map(play,[(n,s) for s in seeds for n in cases]))
    means={n:{k:statistics.mean(r[k] for r in rows if r["variant"]==n) for k in METRICS} for n in cases}
    return dict(parent=parent,cases=cases,seeds=seeds,means=means,runs=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["train","refine","test","confirm","visible-base","visible","promote"])
    args=p.parse_args()
    mode=args.mode
    base=dict(model((4,20,1,3)),variant="up_to_three")
    if mode=="train":
        result=evaluate(working_player(),base,CANDIDATES,list(range(19010,19016)))
        eligible=[n for n in CANDIDATES if n!="incumbent" and result["means"][n]["incorrect"]==0]
        result["selected"]=max(eligible,key=lambda n:result["means"][n]["score"])
    elif mode=="refine":
        first=read("train")
        label=first["selected"]
        chosen=tuple(first["cases"][label])
        cases={label:chosen}
        # Offsets in hundredths to the learned ready-slice and direct-ingredient coefficients.
        for n,extra in {"slab":(85,0,0),"finish_slab":(155,0,0),"ready":(100,100,-65),
                        "direct":(100,-55,110),"balanced":(155,55,65)}.items():
            cases[n]=chosen+extra
        result=evaluate(working_player(),first["parent"],cases,list(range(19410,19416)))
        eligible=[n for n in cases if result["means"][n]["incorrect"]==0]
        result["selected"]=max(eligible,key=lambda n:result["means"][n]["score"])
    elif mode=="visible-base":
        result=evaluate(working_player(),base,{"incumbent":PARENT},LIVE_SEEDS,True)
    else:
        dev=read("train" if mode=="test" else "refine")
        name=dev["selected"]
        base=dev["parent"]
        config=dev["cases"][name]
        if mode=="test":
            cost,blocked,turnover,period=config
            cases={"incumbent":PARENT,name:config,"without_prep_changes":(0,0,turnover,period),
                   "without_stockout_prep":(cost,0,turnover,period)}
            seeds=random.Random(19107).sample(range(3000000,5000000),20)
            result=evaluate(working_player(),base,cases,seeds)
        elif mode=="confirm":
            initial=read("train")
            first=initial["selected"]
            controls={"incumbent":PARENT,first:initial["cases"][first],name:config,
                      "matched_three":(0,0,config[2],config[3])+tuple(config[4:])}
            seeds=random.Random(19561).sample(range(5000000,8000000),16)
            result=evaluate(working_player(),base,controls,seeds)
        elif mode=="visible":
            reference=read("visible-base")
            result=evaluate(working_player(),base,{name:config},LIVE_SEEDS,True)
            if reference["seeds"]!=LIVE_SEEDS or reference["parent"]!=base:
                raise ValueError("Visible control has different seeds or parent")
            for k in ("means","cases"): result[k].update(reference[k])
            result["runs"]+=reference["runs"]
        else:
            for stage in ("confirm","visible"):
                sample=read(stage)
                if sample["selected"]!=name or sample["cases"][name]!=config or sample["parent"]!=base:
                    raise ValueError("Evaluation used a different candidate: "+stage)
                new,old=sample["means"][name],sample["means"]["incumbent"]
                if new["incorrect"] or new["score"]<=old["score"]:
                    raise SystemExit("No promotion: "+stage)
            production=policy(base,name,config)
            production["training"]="cross-entropy + whole-game grid search"
            save(OUT/"production-model.json",production)
            print(name)
            raise SystemExit()
        result["selected"]=name
    save(OUT/f"prep-{mode}.json",result)
    print({n:[round(v[k],2) for k in ("score","long_visits","shortage_seconds","shortage_cuts","late_bonuses")] for n,v in result["means"].items()},flush=True)
