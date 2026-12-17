"""Paired factorial test of per-ticket replacement distributions and present cooking costs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json

from strategy_experiment import ROOT,OUT,TRAIN,VALID,working_player,game,load_examples,fit,evaluate,np,save
from order_distribution import WEIGHTS

CONFIGS={"basic":range(38),"order":range(54),"stock":list(range(38))+list(range(54,60)),"both":range(60)}

def independent_distribution(active):
    answer=np.zeros((7,2))
    for sequence in product(range(7),repeat=3):
        count=[0]*7; probability=1.
        for f in sequence:
            eligible=[i for i in range(7) if active[i]+count[i]<5 and count[i]<2]
            if f not in eligible: break
            probability*=WEIGHTS[f]/sum(WEIGHTS[i] for i in eligible)
            count[f]+=1
        else:
            for i,n in enumerate(count):
                if n: answer[i,0]+=probability
                if n==2: answer[i,1]+=probability
    return answer.ravel()

def gather(worker):
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(lambda s:game(worker,s,collect=True,inputs="both"),TRAIN+VALID))
    manifest=dict(runs=rows,train=TRAIN,validation=VALID)
    original=json.loads((OUT/"strategy-demonstrations.json").read_text())
    teacher_scores={row["seed"]:row["score"] for row in original["runs"]}
    matched=sum(r["score"]==teacher_scores[r["seed"]] for r in rows)
    checks=0; max_error=0.; sample=[]; distributions={}
    for row in rows:
        log=(ROOT/row["path"]/"player.log").read_text(encoding="utf-8",errors="replace").splitlines()
        for line in log:
            if not line.startswith("SUSHI replacement "): continue
            p,hist,values=line.removeprefix("SUSHI replacement ").split("|")
            active=tuple(map(int,hist.split(",")))
            if active not in distributions: distributions[active]=independent_distribution(active)
            recorded=np.fromstring(values,sep=",")
            max_error=max(max_error,float(abs(recorded-distributions[active]).max()))
            assert np.isclose(recorded.sum(),3.) and np.all(recorded[::2]>=recorded[1::2])
            if row["seed"]==TRAIN[0]:
                sample.append(dict(plate=int(p),other_tickets=active,probabilities=recorded.tolist()))
            checks+=1
    assert checks>0 and max_error<1.e-9
    manifest.update(matched_teacher_scores=matched,probability_checks=checks,largest_probability_error=max_error,
                    probability_example=dict(seed=TRAIN[0],slots=sample))
    arrays={}
    with np.load(OUT/"strategy-demonstrations.npz",allow_pickle=False) as previous:
        same={}
        for split in ("train","validation"):
            data=load_examples(manifest,manifest[split])
            same[split]=all(np.array_equal(a,b) for a,b in zip(
                [data[0][:,:,:38],*data[1:]], [previous[split+"_"+k] for k in ("features","mask","labels","kinds","unsupported")]))
            for k,v in zip(("features","mask","labels","kinds","unsupported"),data): arrays[split+"_"+k]=v
    np.savez_compressed(OUT/"strategy-inputs-demos.npz",**arrays)
    manifest["original_observation_and_labels_identical"]=same
    save(OUT/"strategy-input-demos.json",manifest)
    print("Input checks",checks,max_error,"original match",matched,same,flush=True)

def train():
    with np.load(OUT/"strategy-inputs-demos.npz",allow_pickle=False) as data:
        for variant,columns in CONFIGS.items():
            values={k:data[k][:,:,list(columns)] if k.endswith("_features") else data[k] for k in data.files}
            np.savez_compressed(ROOT/"captures"/f"strategy-input-{variant}.npz",**values)
            fit(variant=variant)

def compare(worker):
    cases={name:OUT/f"strategy-input-{name}.csv" for name in CONFIGS}
    dev=evaluate(worker,cases,list(range(29101,29109)))
    dev["selected"]=max(dev["means"],key=dev["means"].get)
    save(OUT/"strategy-input-dev.json",dev)
    print("INPUT BATCH",dev["selected"],dev["means"],flush=True)
    test_seeds=np.random.default_rng(29151).choice(850_000_000,16,replace=False).tolist()
    result=evaluate(worker,dict(teacher=None,**cases),test_seeds)
    result["selected"]=dev["selected"]
    save(OUT/"strategy-input-test.json",result)
    print("INPUT HELDOUT",result["means"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["gather","fit","compare","watch"])
    args=p.parse_args()
    if args.mode=="gather": gather(working_player())
    elif args.mode=="fit": train()
    elif args.mode=="compare": compare(working_player())
    else:
        winner=json.loads((OUT/"strategy-input-dev.json").read_text())["selected"]
        row=game(working_player(),19220,OUT/f"strategy-input-{winner}.csv",visible=True,audio=True)
        save(OUT/"strategy-input-watch.json",dict(row,batch="features",winner=winner))
        print("Input watch",winner,row["score"],flush=True)
