"""Seed-paired episodes with and without planning, using separate search randomness."""
import argparse
from dataclasses import asdict
import json
import time
import numpy as np
from search_core import CHAMPION, END_FRAME, RUN, Inference, PlanningEnv, ObservationHistory, Position, check_time, digest, publish
from search_planner import Config,Planner
from search_gate import eligible
from token_evaluation import paired

PRESETS={
    "policy":Config("none"),
    "short":Config("mc",width=3,draws=4,horizon=6,slots=10),
    "mc":Config("mc",width=3,draws=6,horizon=800,slots=10),
    "mc12":Config("mc",width=4,draws=12,horizon=800,slots=10),
    "nested":Config("nested",width=3,draws=4,horizon=12,slots=10),
    "puct12":Config("puct",width=3,budget=12,depth=3,horizon=3,slots=10),
    "puct36":Config("puct",width=3,budget=36,depth=6,horizon=6,slots=10),
    "endmc":Config("mc",width=4,draws=8,horizon=800,slots=10,closing=24),
    "short40":Config("mc",width=4,draws=5,horizon=6,slots=40),
    "mid40":Config("mc",width=4,draws=6,horizon=16,slots=40),
    "endwide":Config("mc",width=5,draws=12,horizon=800,slots=30,closing=32),
    "mid80":Config("mc",width=4,draws=6,horizon=16,slots=80),
    "racing":Config('racing',width=3,draws=12,horizon=32,slots=70,screen_width=7,screen_draws=4,screen_horizon=8),
    "deep65":Config("mc",width=5,draws=8,horizon=32,slots=65),
    "live-critical":Config("mc",width=3,draws=3,horizon=8,slots=48,margin=1.8,force_slot=False),
    "gated":Config("mc",width=3,draws=3,horizon=10,slots=36,margin=99,force_slot=False,gate='gate-tip'),
    "gated-rollout":Config("mc",width=3,draws=3,horizon=8,slots=36,margin=99,force_slot=False,continuation='stage4',gate='gate-tip'),
    "rollout-fast":Config("mc",width=3,draws=3,horizon=8,slots=36,margin=2.8,force_slot=False,continuation='stage4'),
    "live-end":Config("mc",width=4,draws=5,horizon=800,slots=16,closing=18),
    "live-fast":Config("mc",width=3,draws=3,horizon=10,slots=40),
    "puct-wide":Config("puct",width=4,budget=64,depth=8,horizon=6,slots=20),
    "endpuct":Config("puct",width=4,budget=36,depth=6,horizon=16,slots=10,closing=24),
}

def describe(rows):
    values=np.asarray([r["score"] for r in rows],float)
    return dict(n=len(rows),mean=float(values.mean()),minimum=int(values.min()),p01=float(np.quantile(values,.01)),
                p05=float(np.quantile(values,.05)),maximum=int(values.max()),at_least_8000=float((values>=8000).mean()),
                long_wait_rate=float(np.mean([r["longest_wait_s"]>=2 for r in rows])),
                tray_stall_rate=float(np.mean([r["trap_s"]>=2 for r in rows])),
                avg={k:float(np.mean([r[k] for r in rows])) for k in ("delivered","wrong","finish","finish_last10","prep",
                     "advance_cut","speculative_prep","other_refill_serves","wait_s","longest_wait_s","trap_s")})

def play(net,cfg,seeds,search_salt=707993):
    planner=Planner(net,cfg)
    positions=[];metrics=[];last_slot=[];wait=[];params=None
    for seed in seeds:
        e=PlanningEnv(parameters=params);params=e.params;e.reset(int(seed));positions.append(Position(e,ObservationHistory()))
        metrics.append(dict(seed=int(seed),finish=0,finish_last10=0,prep=0,advance_cut=0,speculative_prep=0,
                            other_refill_serves=0,wait_s=0.,longest_wait_s=0.,trap_s=0.,queries=0))
        last_slot.append(-1);wait.append(0.)
    def advance(i,act):
        e=positions[i].env;rec=metrics[i];frame=e.frame
        fish=act//4 if act<28 else e.board if act in (32,33) else -1
        plate=act%4 if act<28 else e.intent if act in (32,33) else None
        closing=plate is not None and len(e.given[plate])==2
        prev=e.deliveries
        other=any(v and k!=fish for k,v in enumerate(e.refilling[:7]))
        if 28<=act<31:
            f=act-28;rec["prep"]+=1
            rec["speculative_prep"]+=int(e.fillets.count(f)>=sum(c[f] for c in e.counts()))
        rec["advance_cut"]+=int(act==33)
        trapped=act==31 and -1 not in e.fillets and e.actions()==[31]
        e.step(act);dt=(e.frame-frame)/60.
        if dt<=0:raise RuntimeError("Decision did not advance time")
        delivered=e.deliveries>prev
        rec["finish"]+=int(delivered and closing)
        rec["finish_last10"]+=int(delivered and closing and frame>=END_FRAME-600)
        rec["other_refill_serves"]+=int(delivered and other)
        if act==31:
            wait[i]+=dt;rec["wait_s"]+=dt
            rec["longest_wait_s"]=max(wait[i],rec["longest_wait_s"])
            if trapped:rec["trap_s"]+=dt
        else:wait[i]=0.
        if e.frame>=END_FRAME:rec.update(score=e.points,wrong=e.wrong,delivered=e.deliveries)
    active=list(range(len(seeds)))
    while active:
        pending=[];rngs=[]
        while active:
            check_time()
            group=[positions[i] for i in active]
            s,a,z,v=net.observe(group);nxt=[]
            for j,i in enumerate(active):
                p=positions[i];e=p.env
                start=max(0,END_FRAME-cfg.closing*60) if cfg.closing else 0
                progress=(e.frame-start)*cfg.slots/(END_FRAME-start)
                slot=min(cfg.slots-1,int(np.floor(progress)))
                legal=int((a[j]>=0).sum());allowed=False
                if cfg.method!="none" and progress>=0 and slot>last_slot[i] and legal>=2:
                    hi=np.partition(z[j,:legal],-2)[-2:]
                    allowed=float(hi.max()-hi.min())<=cfg.margin or (cfg.force_slot and progress-slot>=.60)
                if allowed and eligible(cfg.gate,s[j],a[j],z[j]):
                    last_slot[i]=slot;metrics[i]["queries"]+=1
                    pending.append((i,p,s[j],a[j],z[j],float(v[j])))
                    # Independent domain and clock slot for planning. No access to e.rng.
                    rngs.append(np.random.default_rng(np.random.SeedSequence([search_salt,i,slot])))
                else:
                    advance(i,int(a[j,z[j].argmax()]))
                    if e.frame<END_FRAME:nxt.append(i)
            active=nxt
        if pending:
            decisions=planner.choose(pending,rngs)
            for root,act in zip(pending,decisions):
                i=root[0];advance(i,act)
                if positions[i].env.frame<END_FRAME:active.append(i)
    return metrics,planner.stats()

def evaluate(args):
    path=RUN/(args.output+".json")
    net=Inference(args.model);cfg=PRESETS[args.preset]
    if args.leaf_model:net.leaf_override=Inference(args.leaf_model)
    config=dict(preset=args.preset,parameters=asdict(cfg),sha256=digest(args.model),
                first_seed=args.seed,n=args.count,batch=args.batch,search_salt=args.salt)
    if args.leaf_model:config['leaf_sha256']=digest(args.leaf_model)
    record=json.loads(path.read_text()) if path.exists() else dict(config=config,rows=[],batches=[])
    record['config']['parameters'].setdefault('force_slot',True)
    record['config']['parameters'].setdefault('continuation','transformer')
    record['config']['parameters'].setdefault('gate','')
    for key in ('screen_width','screen_draws','screen_horizon'):record['config']['parameters'].setdefault(key,0)
    if cfg.gate:
        config['gate_sha256']=digest(RUN/(cfg.gate+'.json'))
        if not record['rows']:record['config']=config
    if record["config"]!=config:raise ValueError("Incompatible result path")
    for at in range(len(record["rows"]),args.count,args.batch):
        t=time.perf_counter()
        n=min(args.batch,args.count-at)
        rows,stats=play(net,cfg,range(args.seed+at,args.seed+at+n),args.salt+at)
        record["rows"].extend(rows)
        if args.leaf_model:stats['leaf_inference']=net.leaf_override.timing()
        record["batches"].append(dict(**stats,total_s=time.perf_counter()-t,inference=net.timing()))
        record["summary"]=describe(record["rows"])
        if args.reference:
            ref=json.loads((RUN/(args.reference+".json")).read_text())["rows"]
            by_seed={r['seed']:r['score'] for r in ref}
            record['paired']=paired([r['score'] for r in record['rows']],[by_seed[r['seed']] for r in record['rows']])
        publish(path,record)
        print(args.output,len(record["rows"]),round(record["summary"]["mean"],2),
              round(record["batches"][-1]["total_s"],2),"s",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("preset",choices=PRESETS);p.add_argument("output");p.add_argument("--seed",required=True,type=int)
    p.add_argument("--count",type=int,default=128);p.add_argument("--batch",type=int,default=64)
    p.add_argument("--model",default=str(CHAMPION));p.add_argument('--leaf-model');p.add_argument("--salt",type=int,default=707993);p.add_argument("--reference")
    evaluate(p.parse_args())
