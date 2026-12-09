"""Non-clairvoyant one-step MC, nested rollout search and stochastic PUCT."""
from dataclasses import dataclass
import math
import time
import numpy as np
from search_core import END_FRAME, OPTIONS, check_time, greedy_returns, option_indices

@dataclass(frozen=True)
class Config:
    method: str
    width: int=3
    draws: int=4
    horizon: int=10
    depth: int=3
    budget: int=18
    slots: int=10
    closing: int=0
    cpuct: float=95.
    margin: float=4.
    minimum_gain: float=5.
    force_slot: bool=True
    continuation: str='transformer'
    gate: str=''
    screen_width: int=0
    screen_draws: int=0
    screen_horizon: int=0

class Node:
    def __init__(self,a,z,value,cfg):
        self.order=np.argsort(-z[:(a>=0).sum()],kind="stable")[:cfg.width]
        self.ids=a[self.order]
        centered=(z[self.order]-z[self.order].max())/2.
        prior=np.exp(centered);prior/=prior.sum()
        self.prior=.8*prior+.2/len(prior)
        self.n=np.zeros(len(self.ids),int)
        self.total=np.zeros(len(self.ids))
        self.value=float(value)
        self.children={}

    def pick(self,cfg):
        new=np.flatnonzero(self.n==0)
        if len(new):return int(new[0])
        return int(np.argmax(self.total/self.n+cfg.cpuct*self.prior*math.sqrt(self.n.sum())/(1+self.n)))

class Planner:
    def __init__(self,net,config):
        self.net=net;self.cfg=config
        self.branches=self.decisions=self.queries=self.changed=self.expansions=self.deepest=0
        self.seconds=0.;self.batch_n=[];self.query_ms=[]

    def terminal_or_value(self,positions,horizon):
        scores,steps=greedy_returns(self.net,positions,horizon,"terminal" if horizon>=800 else "value",self.cfg.continuation)
        self.decisions+=steps
        return scores

    def monte_carlo(self,roots,rngs,nested=False):
        cfg=self.cfg
        opts=[];trials=[];owner=[]
        samples=np.full((len(roots),cfg.width,cfg.draws),np.nan)
        for i,((_,p,s,a,z,v),rng) in enumerate(zip(roots,rngs)):
            opt=option_indices(a,z,rng,cfg.width,False);opts.append(opt)
            for d in range(cfg.draws):
                future=int(rng.integers(1,2**62))
                for j,k in enumerate(opt):
                    trial=p.fork(future);trial.env.step(int(a[k]))
                    trials.append(trial);owner.append((i,j,d))
        self.branches+=len(trials);self.decisions+=len(trials)
        if nested:
            # Choose the second action with an independent inner draw set. Identical
            # observations after the first action receive the same second decision.
            groups={};children=[];child_owners=[]
            for j,p in enumerate(trials):
                if p.env.frame>=END_FRAME:continue
                s=p.observe();ids=p.env.actions()
                key=(owner[j][0],p.env.frame,p.env.points,s.tobytes(),tuple(ids))
                if key not in groups:
                    groups[key]=len(children);children.append(p);child_owners.append([])
                child_owners[groups[key]].append(j)
            if children:
                _,actions,logits,_=self.net.observe(children)
                inner=[];indexes=[]
                rewards=np.full((len(children),2,2),-np.inf)
                for i,p in enumerate(children):
                    rng=rngs[owner[child_owners[i][0]][0]]
                    options=option_indices(actions[i],logits[i],rng,2,False)
                    for d in range(2):
                        future=int(rng.integers(1,2**62))
                        for k,opt in enumerate(options):
                            trial=p.fork(future);trial.env.step(int(actions[i,opt]))
                            inner.append(trial);indexes.append((i,k,d))
                self.branches+=len(inner);self.decisions+=len(inner)
                for idx,score in zip(indexes,self.terminal_or_value(inner,min(6,cfg.horizon))):
                    rewards[idx]=score
                for i,group in enumerate(child_owners):
                    options=option_indices(actions[i],logits[i],None,2,False)
                    selected=int(actions[i,options[rewards[i].mean(1).argmax()]])
                    for j in group:trials[j].env.step(selected)
                    self.decisions+=len(group)
        self.deepest=max(self.deepest,2 if nested else 1)
        for idx,score in zip(owner,self.terminal_or_value(trials,cfg.horizon)):
            samples[idx]=score
        choices=[]
        for i,opt in enumerate(opts):
            delta=samples[i,:len(opt)]-samples[i,0]
            # Penalize uncertainty only in the paired gain over the incumbent.
            gain=delta.mean(1)-.45*delta.std(1,ddof=1)/math.sqrt(cfg.draws)
            best=int(gain.argmax())
            choices.append(int(roots[i][3][opt[best if gain[best]>cfg.minimum_gain else 0]]))
        return choices

    def racing(self,roots,rngs):
        cfg=self.cfg
        def score(options,draws,horizon):
            table=np.full((len(roots),max(map(len,options)),draws),np.nan)
            live=[];owner=[]
            for i,(root,opt,rng) in enumerate(zip(roots,options,rngs)):
                for d in range(draws):
                    future=int(rng.integers(1,2**62))
                    for j,col in enumerate(opt):
                        trial=root[1].fork(future);trial.env.step(int(root[3][col]))
                        live.append(trial);owner.append((i,j,d))
            self.branches+=len(live);self.decisions+=len(live)
            for key,val in zip(owner,self.terminal_or_value(live,horizon)):table[key]=val
            return table
        options=[option_indices(r[3],r[4],rng,cfg.screen_width,False) for r,rng in zip(roots,rngs)]
        screening=score(options,cfg.screen_draws,cfg.screen_horizon)
        narrowed=[]
        for i,opt in enumerate(options):
            d=screening[i,:len(opt)]-screening[i,0];g=d.mean(1)-.45*d.std(1,ddof=1)/math.sqrt(cfg.screen_draws)
            rank=1+np.argsort(-g[1:],kind='stable')
            narrowed.append(opt[np.r_[0,rank[:cfg.width-1]]])
        # Fresh futures after screening avoid evaluating a candidate on its selection luck.
        values=score(narrowed,cfg.draws,cfg.horizon);choices=[]
        for i,opt in enumerate(narrowed):
            d=values[i,:len(opt)]-values[i,0];g=d.mean(1)-.45*d.std(1,ddof=1)/math.sqrt(cfg.draws)
            k=int(g.argmax()) if g.max()>cfg.minimum_gain else 0;choices.append(int(roots[i][3][opt[k]]))
        self.deepest=max(self.deepest,1)
        return choices

    def puct(self,roots,rngs):
        cfg=self.cfg
        tops=[Node(a,z,p.env.points+v,cfg) for _,p,s,a,z,v in roots]
        scenarios=[rng.integers(1,2**62,size=cfg.budget) for rng in rngs]
        for _ in range(cfg.budget):
            check_time()
            states=[];nodes=tops.copy();paths=[[] for top in tops]
            for i,top in enumerate(tops):
                k=top.pick(cfg)
                # Visit k's n-th scenario is common to the n-th visit to other actions.
                states.append(roots[i][1].fork(scenarios[i][top.n[k]]))
            active=list(range(len(roots)));score=np.zeros(len(roots))
            for level in range(cfg.depth):
                leaves=[];pending=[];next_active=[]
                for i in active:
                    node=nodes[i];idx=node.pick(cfg);p=states[i]
                    paths[i].append((node,idx));p.env.step(int(node.ids[idx]))
                    self.decisions+=1
                    if p.env.frame>=END_FRAME:score[i]=p.env.points;continue
                    if level+1==cfg.depth:leaves.append(i);continue
                    s=p.observe();ids=p.env.actions()
                    key=(idx,p.env.frame,p.env.points,tuple(ids),s.tobytes())
                    child=node.children.get(key)
                    if child is not None:
                        nodes[i]=child;next_active.append(i)
                    else:
                        a=np.full(OPTIONS,-1,np.int16);a[:len(ids)]=ids
                        pending.append((i,node,key,s,a))
                if pending:
                    z,v=self.net.arrays(np.stack([x[3] for x in pending]),np.stack([x[4] for x in pending]))
                    for j,(i,node,key,s,a) in enumerate(pending):
                        node.children[key]=Node(a,z[j],states[i].env.points+v[j],cfg)
                        self.expansions+=1
                        if cfg.horizon:leaves.append(i)
                        else:score[i]=states[i].env.points+v[j]
                if leaves:
                    for i,q in zip(leaves,self.terminal_or_value([states[i] for i in leaves],cfg.horizon)): score[i]=q
                active=next_active
                if not active:break
            self.branches+=len(roots)
            for i,path in enumerate(paths):
                for node,k in path:
                    node.n[k]+=1;node.total[k]+=score[i]
                self.deepest=max(self.deepest,len(path))
        result=[]
        for top in tops:
            mean=top.total/np.maximum(1,top.n)
            best=max(range(len(top.ids)),key=lambda j:(top.n[j],mean[j]))
            result.append(int(top.ids[best if mean[best]-mean[0]>cfg.minimum_gain else 0]))
        return result

    def choose(self,roots,rngs):
        start=time.perf_counter()
        if self.cfg.method=="puct":out=self.puct(roots,rngs)
        elif self.cfg.method=='racing':out=self.racing(roots,rngs)
        elif self.cfg.method in ("mc","nested"):out=self.monte_carlo(roots,rngs,self.cfg.method=="nested")
        else:raise ValueError(self.cfg.method)
        dt=time.perf_counter()-start
        self.queries+=len(roots);self.seconds+=dt
        self.batch_n.append(len(roots));self.query_ms.append(dt*1000.)
        self.changed+=sum(x!=int(a[z.argmax()]) for x,(_,p,s,a,z,v) in zip(out,roots))
        return out

    def stats(self):
        return dict(queries=self.queries,changed=self.changed,branches=self.branches,decisions=self.decisions,
                    deepest_tree=self.deepest,nodes_expanded=self.expansions,seconds=self.seconds,
                    mean_query_batch=float(np.mean(self.batch_n)) if self.batch_n else 0.,
                    amortized_ms_per_query=1000*self.seconds/max(1,self.queries),
                    p95_batch_ms=float(np.quantile(self.query_ms,.95)) if self.query_ms else 0.)
