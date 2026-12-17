"""Experiments with strategic decisions in the purchased score-attack engine."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np

from cadence import play
from experiment import ROOT, save
from menu_learn import menu_settings
from watch import working_player

OUT=ROOT/"results"
TEACHER_PATH = OUT / "seed-sweep-256.json"
TEACHER = json.loads(TEACHER_PATH.read_text())["settings"]["model"] if TEACHER_PATH.is_file() else None
PERIOD_MS = TEACHER["period_ms"] if TEACHER else 12


def controller_settings():
    """Use the network for all decisions when the historical teacher isn't installed."""
    if TEACHER:
        return menu_settings(TEACHER["weights"], True, TEACHER["stocks"],
                             TEACHER["reserve_slots"], TEACHER["schedule"])
    # Quick return and the rice staging window are motor timing rules, independent of logits.
    return dict(SUSHI_POLICY="menu", SUSHI_STRICT="1", SUSHI_QUICK_RETURN="1", SUSHI_REFILL_WORK="4")


TRAIN=list(range(28101,28125))
VALID=list(range(28201,28207))

def game(worker, seed, network=None, collect=False, visible=False, audio=False, board_only=False, corrections=False, inputs=None, settings=None):
    if TEACHER is None and (network is None or board_only or corrections):
        raise FileNotFoundError("Teacher decisions require the local seed-sweep-256.json study")
    conf = controller_settings()
    if network is not None:
        conf["SUSHI_STRATEGY_MODEL"]=str(network.resolve())
        if inputs is None:
            dimensions=len(network.read_text().splitlines())-1
            inputs={38:"basic",54:"order",44:"stock",60:"both"}[dimensions]
    if inputs is not None: conf["SUSHI_STRATEGY_INPUTS"]=inputs
    if corrections: conf["SUSHI_STRATEGY_CORRECT"]="1"
    if board_only: conf["SUSHI_STRATEGY_HEADS"]="board"
    if collect: conf["SUSHI_STRATEGY_DATA"]="1"
    conf.update(settings or {})
    run=play(worker,seed,PERIOD_MS,visible=visible,conf=conf,audio=audio)
    log=(ROOT/run["path"]/"player.log").read_text(encoding="utf-8",errors="replace").splitlines()
    serves=[line.split("|") for line in log if line.startswith("SUSHI served ")]
    return dict(seed=seed,score=run["score"],served=len(serves),incorrect=sum(int(parts[-1])<=0 for parts in serves),
                seconds=run["elapsed_seconds"],audio=run.get("audio","game settings"),path=run["path"],
                **({"scene_start_frame":run["scene_start_frame"]} if "scene_start_frame" in run else {}),
                **({"timings_s":run["timings_s"],"cpu_seconds":run["cpu_seconds"],"frames":run["actions"]} if "timings_s" in run else {}))

def gather(worker):
    seeds=TRAIN+VALID+[9500]
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(lambda seed:game(worker,seed,collect=True),seeds))
    save(OUT/"strategy-demonstrations.json",dict(train=TRAIN,validation=VALID,runs=rows))
    pack_examples()
    print("demonstrations",len(rows),statistics.mean(r["score"] for r in rows),"regression",rows[-1],flush=True)

def load_examples(manifest, seeds, prefix="SUSHI strategy "):
    xs, choices, kinds = [], [], []
    missing = 0
    requested=set(seeds)
    for row in manifest["runs"]:
        if row["seed"] not in requested: continue
        lines=(ROOT/row["path"]/"player.log").read_text(encoding="utf-8",errors="replace").splitlines()
        for line in lines:
            if not line.startswith(prefix): continue
            _, label, encoded=line.removeprefix(prefix).split("|")
            label=int(label)
            opts=[s.split(":",1) for s in encoded.split(";")]
            ids=[int(i) for i,_ in opts]
            if label not in ids:
                missing+=1
                continue
            if len(ids)==1: continue
            xs.append([np.fromstring(values,sep=",",dtype=np.float32) for _,values in opts])
            choices.append(ids.index(label))
            kinds.append("board" if label>=32 else "wait" if label==31 else "prep" if label>=28 else "serve")
    count=len(xs)
    features=np.zeros((count,max(map(len,xs)),len(xs[0][0])),np.float32)
    mask=np.zeros(features.shape[:2],bool)
    for i,rows in enumerate(xs):
        features[i,:len(rows)]=rows
        mask[i,:len(rows)]=True
    return features,mask,np.array(choices),np.array(kinds),missing

def pack_examples():
    manifest=json.loads((OUT/"strategy-demonstrations.json").read_text())
    arrays={}
    for split in ("train","validation"):
        dataset=load_examples(manifest,manifest[split])
        for key,value in zip(("features","mask","labels","kinds","unsupported"),dataset):
            arrays[split+"_"+key]=value
    np.savez_compressed(OUT/"strategy-demonstrations.npz",**arrays)

def forward(x,mask,network):
    h=np.tanh(x@network[:-1])
    logits=h@network[-1]
    logits[~mask]=-1.e8
    prob=np.exp(logits-logits.max(axis=1,keepdims=True))
    prob/=prob.sum(axis=1,keepdims=True)
    return h,prob

def metrics(data,network):
    x,mask,labels,kinds,missing=data
    _,p=forward(x,mask,network)
    ok=(p.argmax(1)==labels)
    return dict(accuracy=float(ok.mean()),loss=float(-np.log(p[np.arange(len(p)),labels]+1.e-10).mean()),
                examples=len(p),unsupported_labels=missing,
                by_choice={k:dict(n=int(sum(kinds==k)),accuracy=float(ok[kinds==k].mean())) for k in sorted(set(kinds))})

def fit(corrected=False, variant=None):
    dataset="strategy-aggregated.npz" if corrected else "strategy-demonstrations.npz"
    source=ROOT/"captures"/f"strategy-input-{variant}.npz" if variant else OUT/dataset
    with np.load(source,allow_pickle=False) as data:
        def split(name):
            arrays=[data[name+"_"+key] for key in ("features","mask","labels","kinds")]
            return (*arrays,int(data[name+"_unsupported"]))
        train,valid=split("train"),split("validation")
    x,mask,labels,_,_=train
    rng=np.random.default_rng(28321)
    initial=rng.normal(0,.18,(39,32)).astype(np.float32)
    net=np.zeros((x.shape[-1]+1,32),np.float32)
    net[:38]=initial[:38]; net[-1]=initial[-1]
    first=np.zeros_like(net); second=np.zeros_like(net)
    step=0; best=float("inf"); curve=[]
    for epoch in range(1,101):
        for batch in np.array_split(rng.permutation(len(x)),max(1,(len(x)+95)//96)):
            h,p=forward(x[batch],mask[batch],net)
            p[np.arange(len(batch)),labels[batch]]-=1
            p/=len(batch)
            dh=(p[:,:,None]*net[-1])*(1-h*h)
            grad=np.empty_like(net)
            grad[:-1]=x[batch].reshape(-1,x.shape[-1]).T@dh.reshape(-1,net.shape[1])
            grad[-1]=(h*p[:,:,None]).sum(axis=(0,1))
            grad+=.00005*net
            step+=1
            first=.9*first+.1*grad; second=.999*second+.001*grad*grad
            net-=.006*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1.e-7)
        if epoch%5==0:
            val=metrics(valid,net)
            curve.append(dict(epoch=epoch,validation_loss=val["loss"],accuracy=val["accuracy"]))
            if val["loss"]<best:
                best=val["loss"]; best_epoch=epoch; best_net=net.copy()
    model_name="strategy-corrected.csv" if corrected else "strategy-clone.csv"
    if variant: model_name=f"strategy-input-{variant}.csv"
    np.savetxt(OUT/model_name,best_net,delimiter=",",fmt="%.9g")
    report=dict(hidden=net.shape[1],features=x.shape[-1],epoch=best_epoch,curve=curve,
                training=metrics(train,best_net),validation=metrics(valid,best_net))
    report_name="strategy-corrected-fit.json" if corrected else "strategy-imitation.json"
    if variant: report_name=f"strategy-input-{variant}-fit.json"
    save(OUT/report_name,report)
    print("Imitation validation",report["validation"],flush=True)

def evaluate(worker,cases,seeds):
    jobs=[(name,file,seed) for seed in seeds for name,file in cases.items()]
    def run(item):
        name,file,seed=item
        return dict(game(worker,seed,file),model=name)
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(run,jobs))
    means={name:statistics.mean(r["score"] for r in rows if r["model"]==name) for name in cases}
    return dict(seeds=list(seeds),runs=rows,means=means)

def search(worker, watch):
    from threading import Event
    from trial import EpisodeStopped
    stopped=Event()
    live_rows=[]
    def display(name,file):
        if stopped.is_set(): return
        print("WATCH START",name,"seed",19220,flush=True)
        try:
            row=game(worker,19220,file,visible=True,audio=True)
            live_rows.append(dict(row,batch=name))
            save(OUT/"strategy-watch.json",live_rows)
            print("WATCH END",name,row["score"],flush=True)
        except EpisodeStopped:
            stopped.set()
            print("WATCH stopped by viewer",flush=True)
    rng=np.random.default_rng(28703)
    scratch=ROOT/"captures"/"strategy-candidates"
    scratch.mkdir(exist_ok=True)
    current=OUT/"strategy-clone.csv"
    rounds=[]
    with ThreadPoolExecutor(1) as viewer:
        screens=[viewer.submit(display,"imitation",current)] if watch else []
        for g,sigma in enumerate((.50,.38,.32,.25),1):
            center=np.loadtxt(current,delimiter=",")
            cases={"parent":current}
            for i in range(3):
                direction=rng.normal(0,sigma,center.shape[1])
                for sign,label in ((1,"plus"),(-1,"minus")):
                    weights=center.copy()
                    weights[-1]+=sign*direction
                    name=f"{label}{i}"
                    dest=scratch/f"g{g}-{name}.csv"
                    np.savetxt(dest,weights,delimiter=",",fmt="%.9g")
                    cases[name]=dest
            result=evaluate(worker,cases,list(range(28400+g*10,28403+g*10)))
            winner=max(cases,key=result["means"].get)
            selected=OUT/f"strategy-generation-{g}.csv"
            selected.write_bytes(cases[winner].read_bytes())
            result.update(generation=g,winner=winner,sigma=sigma)
            rounds.append(result)
            save(OUT/"strategy-search.json",rounds)
            print("BATCH",g,"winner",winner,"scores",result["means"],flush=True)
            current=selected
            if watch: screens.append(viewer.submit(display,f"batch-{g}",current))
        # Choose a checkpoint on new development seeds before running the final held-out games.
        options={"clone":OUT/"strategy-clone.csv"}
        for g in range(1,5):
            candidate=OUT/f"strategy-generation-{g}.csv"
            if all(candidate.read_bytes()!=f.read_bytes() for f in options.values()): options[f"batch-{g}"]=candidate
        dev=evaluate(worker,options,list(range(28521,28527)))
        picked=max(options,key=dev["means"].get)
        dev["selected"]=picked
        save(OUT/"strategy-selection.json",dev)
        finalists={"teacher":None,"clone":options["clone"]}
        if picked!="clone": finalists["selected"]=options[picked]
        heldout=np.random.default_rng(28601).choice(900_000_000,20,replace=False).tolist()
        result=evaluate(worker,finalists,heldout)
        result["selected"]=picked
        save(OUT/"strategy-heldout.json",result)
        print("HELDOUT",picked,result["means"],flush=True)
        for screen in screens: screen.result()

def selected_network():
    name=json.loads((OUT/"strategy-selection.json").read_text())["selected"]
    return OUT/("strategy-clone.csv" if name=="clone" else "strategy-generation-"+name.split("-")[1]+".csv")

def corrective_batch(worker, recorded=None):
    model=selected_network()
    training=list(range(28901,28917)); validation=list(range(28921,28925))
    if recorded is None:
        with ThreadPoolExecutor(4) as pool:
            rows=list(pool.map(lambda s:game(worker,s,model,collect=True,corrections=True),training+validation))
        reference=game(worker,training[0],model)
    else:
        rows,reference=recorded
        if [r["seed"] for r in rows]!=training+validation or reference["seed"]!=training[0]:
            raise ValueError("Incomplete corrective data.")
    # Compare the score and serving sequence, and separately measure timing variation.
    repeat=game(worker,training[0],model)
    if (reference["score"],reference["served"],reference["incorrect"])!=tuple(rows[0][k] for k in ("score","served","incorrect")):
        raise ValueError("A teacher query altered the observed outcome.")
    def servings(row):
        lines=(ROOT/row["path"]/"player.log").read_text(encoding="utf-8",errors="replace").splitlines()
        return [s.removeprefix("SUSHI served ").split("|") for s in lines if s.startswith("SUSHI served ")]
    def timing(a,b):
        left,right=servings(a),servings(b)
        same=[v[1:] for v in left]==[v[1:] for v in right]
        return dict(matching_deliveries=same,max_seconds=max(abs(float(x[0])-float(y[0])) for x,y in zip(left,right)) if same else None)
    shadow=timing(reference,rows[0])
    if not shadow["matching_deliveries"]: raise ValueError("A teacher query altered the serving sequence.")
    manifest=dict(train=training,validation=validation,runs=rows,shadow_control=reference,repeat_control=repeat,
                  shadow_timing=shadow,control_timing=timing(reference,repeat))
    save(OUT/"strategy-corrections.json",manifest)
    arrays={}
    with np.load(OUT/"strategy-demonstrations.npz",allow_pickle=False) as base:
        for name in ("train","validation"):
            new=load_examples(manifest,manifest[name],"SUSHI correction ")
            keys=("features","mask","labels","kinds","unsupported")
            for k,v in zip(keys,new):
                old=base[name+"_"+k]
                if k=="unsupported":
                    arrays[name+"_"+k]=int(old)+int(v)
                    continue
                if k in ("features","mask"):
                    width=max(old.shape[1],v.shape[1])
                    def pad(a):
                        pads=[(0,0)]*a.ndim
                        pads[1]=(0,width-a.shape[1])
                        return np.pad(a,pads)
                    old,v=pad(old),pad(v)
                arrays[name+"_"+k]=np.concatenate((old,v))
    np.savez_compressed(OUT/"strategy-aggregated.npz",**arrays)
    fit(corrected=True)
    cases={"parent":model,"corrected":OUT/"strategy-corrected.csv"}
    dev=evaluate(worker,cases,list(range(28941,28947)))
    dev["winner"]=max(cases,key=dev["means"].get)
    save(OUT/"strategy-correction-selection.json",dev)
    print("CORRECTIVE BATCH",dev["winner"],dev["means"],flush=True)
    tests=np.random.default_rng(28961).choice(800_000_000,16,replace=False).tolist()
    outcome=evaluate(worker,dict(teacher=None,**cases),tests)
    outcome["winner"]=dev["winner"]
    save(OUT/"strategy-correction-test.json",outcome)
    print("CORRECTIVE HELDOUT",outcome["means"],flush=True)

def ablate(worker):
    selection=json.loads((OUT/"strategy-selection.json").read_text())["selected"]
    chosen=OUT/("strategy-clone.csv" if selection=="clone" else "strategy-generation-"+selection.split("-")[1]+".csv")
    seeds=list(range(28841,28853))
    def run(job):
        name,seed=job
        row=game(worker,seed,None if name=="teacher" else chosen,board_only=name=="learned_board")
        return dict(row,model=name)
    names=["teacher","learned_board","learned_menu_and_board"]
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(run,[(name,seed) for seed in seeds for name in names]))
    means={n:statistics.mean(r["score"] for r in rows if r["model"]==n) for n in names}
    save(OUT/"strategy-ablation.json",dict(seeds=seeds,selected=selection,runs=rows,means=means))
    print("Ablation",means,flush=True)

def audit(worker):
    selection=json.loads((OUT/"strategy-selection.json").read_text())["selected"]
    models={"teacher":None, "clone":OUT/"strategy-clone.csv"}
    if selection!="clone": models["selected"]=OUT/("strategy-generation-"+selection.split("-")[1]+".csv")
    heldout=json.loads((OUT/"strategy-heldout.json").read_text())
    seeds=[19220]+heldout["seeds"][:2]
    def run(job):
        name,seed=job
        row=game(worker,seed,models[name],collect=True)
        log=(ROOT/row["path"]/"player.log").read_text(encoding="utf-8",errors="replace").splitlines()
        categories=Counter(); actions=[]
        for line in log:
            if not line.startswith("SUSHI strategy "): continue
            time,label,options=line.removeprefix("SUSHI strategy ").split("|")
            choice=int(label)
            table={int(item.split(":",1)[0]):np.fromstring(item.split(":",1)[1],sep=",") for item in options.split(";")}
            if choice not in table: continue
            x=table[choice] if choice!=32 else table[33]
            fish=choice//4 if choice<28 else choice-28 if choice<31 else int(np.argmax(x[5:12])) if choice>=32 else None
            action="serve" if choice<28 else "prepare" if choice<31 else "wait" if choice==31 else "leave" if choice==32 else "cut"
            rice=round(14*x[14]); ready=round(5*x[20]); demand=round(5*x[24])
            categories[action]+=1
            if action=="prepare" and rice: categories["prepare_with_rice"]+=1
            if action=="cut" and ready>=demand: categories["cut_beyond_visible_demand"]+=1
            actions.append(dict(time=round(float(time),3),action=action,fish=fish,plate=choice%4 if choice<28 else None,
                                rice=rice,ready=ready,demand=demand,raw=round(10*x[22])))
        return dict(row,model=name,counts=dict(categories),decisions=actions)
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(run,[(name,seed) for seed in seeds for name in models]))
    save(OUT/"strategy-audit.json",dict(seeds=seeds,runs=rows))
    print([(r["model"],r["seed"],r["score"],r["counts"]) for r in rows],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["gather","fit","search","watch","audit","ablate","pack","correct","watch-corrected"])
    parser.add_argument("--watch",action="store_true",help="Show one audible game per selected batch, sequentially.")
    parser.add_argument("--model",type=Path,default=OUT/"strategy-clone.csv")
    parser.add_argument("--seed",type=int,default=19220)
    args=parser.parse_args()
    if args.mode=="gather": gather(working_player())
    elif args.mode=="pack": pack_examples()
    elif args.mode=="correct": corrective_batch(working_player())
    elif args.mode=="watch-corrected":
        winner=json.loads((OUT/"strategy-correction-selection.json").read_text())["winner"]
        model=selected_network() if winner=="parent" else OUT/"strategy-corrected.csv"
        row=game(working_player(),args.seed,model,visible=True,audio=True)
        save(OUT/"strategy-correction-watch.json",dict(row,batch="correction",winner=winner))
        print("Correction watch",winner,row["score"],flush=True)
    elif args.mode=="fit": fit()
    elif args.mode=="audit": audit(working_player())
    elif args.mode=="ablate": ablate(working_player())
    elif args.mode=="watch": print(game(working_player(),args.seed,args.model,visible=True,audio=True))
    else: search(working_player(),args.watch)
