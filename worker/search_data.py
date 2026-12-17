"""Generate restartable, paired Monte Carlo targets on policy-visited states."""
import argparse
import json
import time
import numpy as np
from search_core import CHAMPION, RUN, Inference, atomic_npz, branch_matrix, check_time, collect_positions, digest, publish

def audit(options,values):
    gains=[]; changed=0;agreement=0;eligible=0
    for op,table in zip(options,values):
        table=table[op>=0]
        if len(table)<2:continue
        split=table.shape[1]//2
        train=table[:,:split].mean(1); test=table[:,split:].mean(1)
        pick=int(train.argmax())
        gains.append(float(test[pick]-test[0]))
        changed+=pick!=0;agreement+=pick==int(test.argmax());eligible+=1
    return dict(crossfit_delta=float(np.mean(gains)),switches=changed,half_agreement=agreement,eligible=eligible)

def main(args):
    net=Inference(args.model)
    folder=RUN/args.name
    signature=dict(seed=args.seed,count=args.count,draws=args.draws,width=args.width,horizon=args.horizon,
                   policy=digest(args.model),schedule="uniform stratified time; new episode per root")
    for shard in range(args.offset,args.shards,args.stride):
        check_time()
        mark=folder/f"shard-{shard:04}.json";file=mark.with_suffix(".npz")
        if mark.exists():
            existing=json.loads(mark.read_text())
            if existing["config"]!=signature or digest(file)!=existing["sha256"]:raise ValueError("Incompatible completed shard")
            continue
        t=time.perf_counter()
        first=args.seed+shard*args.count
        seeds=np.arange(first,first+args.count)
        roots=collect_positions(net,seeds,first+7300211)
        options,values,steps=branch_matrix(net,roots,args.width,args.draws,args.horizon,np.random.default_rng(first+8300689))
        rows=dict(state=np.stack([r[2] for r in roots]),ids=np.stack([r[3] for r in roots]),
                  logits=np.stack([r[4] for r in roots]),value=np.array([r[5] for r in roots],np.float32),
                  frame=np.array([r[1].env.frame for r in roots]),seeds=np.array([seeds[r[0]] for r in roots]),
                  options=options,returns=values)
        atomic_npz(file,**rows)
        record=dict(config=signature,shard=shard,roots=len(roots),episodes=args.count,branches=int(np.isfinite(values).sum()),
                    decisions=steps,seconds=time.perf_counter()-t,sha256=digest(file),**audit(options,values),gpu=net.timing())
        publish(mark,record)
        print(args.name,shard,record["roots"],record["branches"],round(record["seconds"],1),
              "crossfit",round(record["crossfit_delta"],1),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("--model",default=str(CHAMPION))
    p.add_argument("--seed",type=int,required=True);p.add_argument("--count",type=int,default=96)
    p.add_argument("--shards",type=int,default=1);p.add_argument("--offset",type=int,default=0)
    p.add_argument("--stride",type=int,default=1);p.add_argument("--width",type=int,default=5)
    p.add_argument("--draws",type=int,default=12);p.add_argument("--horizon",type=int,default=800)
    main(p.parse_args())
