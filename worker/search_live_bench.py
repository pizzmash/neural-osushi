"""Compare single-game lookahead latency using independent, previously generated training positions."""
import argparse
import time
import numpy as np
from search_core import RUN,collect_positions,publish
from search_native import LiveSearch
from search_planner import Planner

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",default="raw-observation-scale/best.pt");p.add_argument("--count",type=int,default=32)
    args=p.parse_args();result={}
    for method in ("mid40","live-fast"):
        for device in ("cpu","cuda","jitcpu","jitcuda"):
            agent=LiveSearch("@plan/"+method+"+"+device+"/"+args.model)
            if not result:
                roots=collect_positions(agent.net,range(6110200,6110200+args.count),16633)
            plan=agent.make_planner()
            values=[]
            for i,r in enumerate(roots):
                t=time.perf_counter();choice=plan.choose([r],[np.random.default_rng(811971+i)])[0]
                values.append([choice,1000*(time.perf_counter()-t)])
            ms=np.asarray(values)[:,1]
            result[method+"+"+device]=dict(mean_ms=float(ms.mean()),p95_ms=float(np.quantile(ms,.95)),decisions=values)
            print(method,device,round(ms.mean(),2),round(np.quantile(ms,.95),2),flush=True)
            publish(RUN/"live-cost.json",result)
if __name__=="__main__":main()
