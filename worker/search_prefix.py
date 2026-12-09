"""Equivalent single-root MC: share state and inference until an order actually consumes randomness."""
import math
import random
import numpy as np
from search_core import END_FRAME,option_indices,continuation_actions
from search_planner import Planner

class CountedRandom(random.Random):
    def __init__(self,seed):
        super().__init__(seed);self.draws=0
    def random(self):
        self.draws+=1
        return super().random()

def advance(group,action):
    pos,scenarios=group
    if len(scenarios)==1:
        pos.env.step(action)
        return [group]
    first=scenarios[0][2];before=first.draws
    trial=pos.with_rng(first);trial.env.step(action)
    if first.draws==before:
        return [(trial,scenarios)]
    out=[(trial,scenarios[:1])]
    for scenario in scenarios[1:]:
        trial=pos.with_rng(scenario[2]);trial.env.step(action);out.append((trial,[scenario]))
    return out

class PrefixPlanner(Planner):
    def samples(self,root,rng):
        cfg=self.cfg;_,position,_,a,z,_=root
        options=option_indices(a,z,rng,cfg.width,False)
        seeds=rng.integers(1,2**62,size=cfg.draws)
        values=np.empty((len(options),cfg.draws));live=[]
        for i,opt in enumerate(options):
            scenarios=[(i,d,CountedRandom(int(s))) for d,s in enumerate(seeds)]
            start=position.with_rng(scenarios[0][2])
            live.extend(advance((start,scenarios),int(a[opt])))
        self.branches+=values.size;self.decisions+=values.size
        for level in range(cfg.horizon+1):
            group=[]
            for p,ranges in live:
                if p.env.frame>=END_FRAME:
                    for i,d,_ in ranges:values[i,d]=p.env.points
                else:group.append((p,ranges))
            if not group:break
            states=[p for p,_ in group]
            if level==cfg.horizon:
                _,_,_,v=self.net.observe(states)
                if cfg.horizon>=800:raise ValueError("Unfinished terminal rollout")
                for (p,ranges),val in zip(group,v):
                    for i,d,_ in ranges:values[i,d]=p.env.points+float(val)
                break
            live=[]
            for g,act in zip(group,continuation_actions(self.net,states,cfg.continuation)):
                self.decisions+=len(g[1]);live.extend(advance(g,int(act)))
        return options,values
    def monte_carlo(self,roots,rngs,nested=False):
        if nested:return super().monte_carlo(roots,rngs,True)
        out=[]
        for r,rng in zip(roots,rngs):
            options,values=self.samples(r,rng);delta=values-values[:1]
            gain=delta.mean(1)-.45*delta.std(1,ddof=1)/math.sqrt(self.cfg.draws)
            k=int(gain.argmax()) if gain.max()>self.cfg.minimum_gain else 0
            out.append(int(r[3][options[k]]))
        self.deepest=max(self.deepest,1)
        return out
