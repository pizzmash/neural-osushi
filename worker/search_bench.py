"""Latency measurements for a warm policy, measured at batch 1 and at training throughput."""
import argparse
import time
import numpy as np
from search_core import CHAMPION,Inference,RUN,digest,publish

def main(args):
    with np.load(RUN/"round1/shard-0000.npz") as d:
        state=d["state"];ids=d["ids"]
    report={}
    for device in ("cpu","cuda"):
        model=Inference(args.model,device)
        for k in ((1,16) if device=="cpu" else (1,32,128,384)):
            ix=np.arange(k)%len(state);st=state[ix];a=ids[ix]
            for _ in range(10):model.arrays(st,a)
            laps=[]
            for _ in range(150):
                start=time.perf_counter();model.arrays(st,a);laps.append((time.perf_counter()-start)*1000.)
            report[f"{device}-{k}"]=dict(batch=k,mean_ms=float(np.mean(laps)),median_ms=float(np.median(laps)),
                p95_ms=float(np.quantile(laps,.95)),amortized_ms=float(np.mean(laps)/k))
    publish(RUN/"inference-cost.json",dict(checkpoint=digest(args.model),measurements=report))
    print(report)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",default=str(CHAMPION));main(p.parse_args())
