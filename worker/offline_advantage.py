"""Fit an expected-point correction and test its deployment threshold on development only."""
import argparse
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from offline_model import AdvantageTransformer
from offline_preferences import BASELINE, EXPECTED, OUT, DEV, archived_rows
from offline_relations import replay_features
from search_core import digest, publish
from token_evaluation import paired
from token_rollout import BASE,Pool
from train_tokens import make_agent


def samples(use_new):
    data=archived_rows()
    x,_=replay_features()
    keys=('state','ids','opt','q','se','left','right','frame','seeds')
    cols={k:[data[k]] for k in keys}
    del data
    xs=[x]
    new_checkpoints=[]
    if use_new:
        markers=sorted((OUT/'endgame-labels').glob('shard-*.json'))
        if len(markers)!=32:raise ValueError('Closing cohort incomplete')
        for mark in markers:
            file=mark.with_suffix('.npz');source=json.loads(mark.read_text())
            if digest(file)!=source['sha256']:raise ValueError(file)
            new_checkpoints.append(source['sha256'])
            with np.load(file) as d:
                r=np.nan_to_num(d['returns']);left,right=np.array_split(r,2,2)
                for k,v in dict(state=d['state'],ids=d['ids'],opt=d['options'],q=r.mean(2),
                    se=(r[:,:,None,:]-r[:,None,:,:]).std(3,ddof=1)/np.sqrt(r.shape[2]),
                    left=left.mean(2),right=right.mean(2),frame=d['frame'],seeds=d['seeds']).items():cols[k].append(v)
                xs.append(d['x'])
    return {k:np.concatenate(v) for k,v in cols.items()},np.concatenate(xs),new_checkpoints


def fit(a,pool):
    d,raw,extra=samples(a.refreshed)
    rng=np.random.default_rng(50119);torch.manual_seed(50119)
    options=d['opt'];valid=options>=0
    diff=d['q'][:,:,None]-d['q'][:,None,:]
    pairs=np.triu(valid[:,:,None]&valid[:,None,:],1)
    weight=pairs/(1.+(d['se']/40)**2)
    weight/=np.maximum(weight.sum((1,2))[:,None,None],1.e-6)
    train=d['seeds']%13!=0
    # Train on broad coverage, but oversample states near the score deadline and
    # cases in which independently sampled futures both favor an alternative.
    positive=(np.minimum(d['left']-d['left'][:,:1],d['right']-d['right'][:,:1])>9)&valid
    early=np.flatnonzero(train);late=np.flatnonzero(train&(d['frame']>9000))
    informative=np.flatnonzero(train&positive.any(1))
    fresh=np.flatnonzero(train&(d['seeds']>=10200000))
    tensor=lambda v:torch.as_tensor(v,device='cuda')
    st,x,ids,opt,g,w=[tensor(v) for v in (d['state'],raw,d['ids'],np.maximum(options,0).astype('int64'),
                                np.clip(diff/60,-10,10).astype('f'),weight.astype('f'))]
    net=AdvantageTransformer(np.loadtxt(BASE,delimiter=',')).cuda().eval()
    net.base.load_state_dict(torch.load(BASELINE,map_location='cpu')['state'])
    optimizer=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.00023,weight_decay=.0007)
    folder=OUT/a.name;folder.mkdir(exist_ok=True)
    out=dict(baseline=EXPECTED,extra_source_hashes=extra,train_roots=len(early),late_roots=len(late),new_train_roots=len(fresh),
             dev_seed=DEV,dev_count=768,curve=[])
    agent=make_agent(net,'cuda','greedy',None,torch)
    best=-np.inf;start=time.monotonic();best_step=0
    def evaluate(step):
        nonlocal best,best_step
        net.horizon=0.;net.threshold=1.e6
        if step==0:
            score0=np.concatenate([pool.run(range(DEV+i,DEV+i+pool.n),False,agent)[0][:,0] for i in range(0,768,pool.n)])
            out['baseline_scores']=score0.tolist()
        for horizon,threshold,prior_cost in ((32.,9.,2.),(180.,12.,3.)):
            net.horizon=horizon;net.threshold=threshold;net.prior_cost=prior_cost
            scores=np.concatenate([pool.run(range(DEV+i,DEV+i+pool.n),False,agent)[0][:,0] for i in range(0,768,pool.n)])
            delta=paired(scores,out['baseline_scores'])
            row=dict(step=step,horizon=horizon,threshold=threshold,prior_cost=prior_cost,mean=float(scores.mean()),
                     p05=float(np.quantile(scores,.05)),minimum=int(scores.min()),paired=delta,seconds=time.monotonic()-start)
            out['curve'].append(row)
            if scores.mean()>best:
                best=float(scores.mean());best_step=step;out['selected']=row
                tmp=folder/'best.tmp';torch.save(dict(arch='offline-advantage',forecast=False,
                    threshold=threshold,horizon=horizon,prior_cost=prior_cost,state=net.state_dict()),tmp);tmp.replace(folder/'best.pt')
            print(a.name,step,horizon,round(delta['mean'],2),flush=True)
        publish(folder/'curve.json',out)
    evaluate(0)
    for step in range(1,4001):
        ix=np.concatenate([rng.choice(early,96),rng.choice(late,80),rng.choice(informative,64),
                           rng.choice(fresh if len(fresh) else late,80)])
        _,_,adv=net.estimates(st[ix],x[ix].float(),ids[ix])
        pred=adv.gather(1,opt[ix]);diff_hat=pred[:,:,None]-pred[:,None,:]
        # Squared loss targets the expected difference across futures including
        # rare gains; per-pair standard errors lower the weight of noisy labels.
        loss=(w[ix]*(diff_hat-g[ix]).square()).sum((1,2)).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        if step in (160,480,1000,2000,4000):
            evaluate(step)
            if step>=2000 and best_step<480:break
    out.update(completed=True,steps=step,seconds=time.monotonic()-start);publish(folder/'curve.json',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('name');parser.add_argument('--refreshed',action='store_true')
    args=parser.parse_args();pool=Pool(128,4)
    try:fit(args,pool)
    finally:pool.close()
