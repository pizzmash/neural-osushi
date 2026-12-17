"""Learn how many slices to cut per visit, then verify on unused seeds and in a visible game."""
import argparse
import json
import random
from finish_eval import OUT, evaluate, model, save, working_player

def read(name):
    return json.loads((OUT/name).read_text())

def choose(dev):
    parent=dev["means"]["single"]
    candidates=[k for k,v in dev["means"].items() if k!="single" and v["incorrect"]==0 and
                v["repeat_after_single"]<parent["repeat_after_single"] and v["wet_batch_visits"]>parent["wet_batch_visits"]]
    return max(candidates,key=lambda k:dev["means"][k]["score"],default="single")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["dev","heldout","visible","bonus","visible-bonus","promote"])
    args=p.parse_args()
    refine=read("finish-refine.json")
    parent=refine["cases"][refine["selected"]]
    if args.mode=="dev":
        cases={"single":(*parent,0),"up_to_two":(*parent,2),"up_to_three":(*parent,3),"reserve_last_rice":(*parent,4)}
        data=evaluate(working_player(),cases,list(range(16410,16415)),workers=3)
        data["selected"]=choose(data)
    else:
        dev=read("batch-dev.json")
        winner=dev["selected"]
        if winner=="single": raise SystemExit("No candidate reduced repeat trips.")
        case=dev["cases"][winner]
        if args.mode=="heldout":
            seeds=random.Random(16519).sample(range(1000000,2000000),16)
            data=evaluate(working_player(),{"previous":(0,0,0,0),"single":(*parent,0),winner:case},seeds)
        elif args.mode in ("bonus","visible-bonus"):
            disabled=list(case)
            disabled[1]=0
            source=read("batch-visible.json" if args.mode=="visible-bonus" else "batch-heldout.json")
            data=evaluate(working_player(),{"without_endgame":disabled},source["seeds"],visible=args.mode=="visible-bonus")
            data["means"][winner]=source["means"][winner]
            data["cases"][winner]=case
            data["runs"] += [r for r in source["runs"] if r["variant"]==winner]
        elif args.mode=="visible":
            old=read("finish-visible-base.json")
            data=evaluate(working_player(),{winner:case},old["seeds"],visible=True)
            data["means"]["previous"]=old["means"]["previous"]
            data["cases"]["previous"]=old["cases"]["previous"]
            data["runs"]+=old["runs"]
        else:
            for stage in ("heldout","visible"):
                test=read("batch-"+stage+".json")
                v,old=test["means"][winner],test["means"]["previous"]
                if v["incorrect"] or v["score"]<old["score"] or v["make_without_rice_s"]>=old["make_without_rice_s"]:
                    raise SystemExit("Candidate did not pass "+stage)
                if stage=="heldout" and v["repeat_after_single"]>=test["means"]["single"]["repeat_after_single"]:
                    raise SystemExit("Repeat trips did not decrease.")
            # Isolate finish priority with the same batching policy: batching changes the
            # stock and points at the start of the final 20 seconds.
            direct=read("batch-bonus.json")["means"]
            if direct[winner]["late_bonuses"]<=direct["without_endgame"]["late_bonuses"] or direct[winner]["score"]<direct["without_endgame"]["score"]:
                raise SystemExit("No benefit from endgame priority on the matched holdout.")
            live=read("batch-visible-bonus.json")["means"]
            if live[winner]["score"]<live["without_endgame"]["score"]:
                raise SystemExit("Check the visible endgame comparison.")
            save(OUT/"production-model.json",dict(model(case),variant=winner))
            print(winner)
            raise SystemExit()
        data["selected"]=winner
    save(OUT/("batch-"+args.mode+".json"),data)
    print({name:{k:round(v[k],2) for k in ("score","repeat_after_single","wet_batch_visits","make_plus_staged_s","late_bonuses") if k in v} for name,v in data["means"].items()},flush=True)
