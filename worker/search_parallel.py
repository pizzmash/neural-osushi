"""Run independent contiguous seed blocks; merge only after verifying every paired seed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from search_study import RUN,BASE,execute,read,save,sha
def evaluate(a):
    blocks=math.ceil(a.count/a.batch)
    def job(k):
        start=(blocks*k//a.workers)*a.batch
        end=min(a.count,(blocks*(k+1)//a.workers)*a.batch)
        if end<=start:return None
        name=f"{a.output}-parts/part-{k}"
        execute("search_eval.py",[a.preset,name,"--seed",a.seed+start,"--count",end-start,"--batch",a.batch,
                               "--salt",a.salt+start,"--model",a.model,"--reference",a.reference,
                               *(['--leaf-model',a.leaf_model] if a.leaf_model else [])])
        return read(RUN/(name+".json"))
    with ThreadPoolExecutor(a.workers) as pool:parts=[p for p in pool.map(job,range(a.workers)) if p]
    from search_eval import describe
    from token_evaluation import paired
    rows=sum((p["rows"] for p in parts),[])
    if [r["seed"] for r in rows]!=list(range(a.seed,a.seed+a.count)):raise ValueError("Incomplete evaluation")
    model_hash=sha(a.model)
    if any(p["config"]["sha256"]!=model_hash for p in parts):raise ValueError("Changed checkpoint")
    ref={r["seed"]:r["score"] for r in read(RUN/(a.reference+".json"))["rows"]}
    cfg=dict(parts[0]["config"],first_seed=a.seed,n=a.count,parallel_workers=a.workers)
    save(a.output,dict(config=cfg,rows=rows,batches=sum((p["batches"] for p in parts),[]),summary=describe(rows),
        paired=paired([r["score"] for r in rows],[ref[r["seed"]] for r in rows])))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("preset");p.add_argument("output");p.add_argument("--model",default=str(BASE));p.add_argument('--leaf-model')
    p.add_argument("--seed",type=int,required=True);p.add_argument("--count",type=int,required=True);p.add_argument("--batch",type=int,default=32)
    p.add_argument("--salt",type=int,default=707993);p.add_argument("--workers",type=int,default=2);p.add_argument("--reference",required=True)
    evaluate(p.parse_args())
