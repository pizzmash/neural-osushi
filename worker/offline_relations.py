"""Distill score differences and trajectory choices with a residual candidate-feature input."""
import argparse
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from offline_preferences import BASELINE, EXPECTED, OUT, SOURCE, STAGES, DEV, archived_rows
from offline_train import labels
from token_evaluation import paired
from token_policy import Policy
from token_rollout import BASE, Pool
from train_tokens import make_agent
from search_core import publish


def replay_features():
    xx=[];executed=[]
    for group in STAGES:
        for marker in sorted((SOURCE/group).glob('shard-*.json')):
            path=OUT/'features'/group/marker.with_suffix('.npz').name
            with np.load(path) as part:
                if str(part['source'])!=json.loads(marker.read_text())['sha256']:raise ValueError(path)
                xx.append(part['x']);executed.append(part['executed'])
    return np.concatenate(xx),np.concatenate(executed)


def run(args, pool):
    data=archived_rows()
    labels_by_root=labels(data)
    rows,executed=replay_features()
    assert len(rows)==len(data['state'])
    old=torch.load(BASELINE,map_location='cpu')['state']
    options=np.maximum(data['opt'],0).astype(np.int64)
    legal=data['opt']>=0
    # Original search used a conservative estimate relative to its own incumbent.
    root=np.arange(len(rows))
    relative=data['q']-data['q'][:,:1]-.45*data['se'][:,:,0]
    best=np.where(legal,relative,-np.inf).argmax(1)
    demonstrated=np.where(relative[root,best]>5,options[root,best],options[:,0])
    coverage=executed>=0
    # Among search recommendations that differ from the proposal, the logger
    # randomized whether to follow the recommendation. Keep its probability explicit.
    took_search=(executed==demonstrated)&(demonstrated!=options[:,0])&coverage
    store=lambda v:torch.as_tensor(v,device='cuda')
    st,x,ids,prior,y,opt,dual,pair_w,teacher,took,used=[store(v) for v in (
        data['state'],rows,data['ids'],data['logits'],data['target']/100,options,
        labels_by_root['gap'],labels_by_root['weight'],demonstrated.astype(np.int64),
        took_search,np.maximum(executed,0).astype(np.int64))]
    # A standardized realized-return residual supplies modest evidence about
    # whether a demonstrated action continued to work over the full episode.
    choose_col=(data['opt']==executed[:,None]).argmax(1)
    residual=np.where(coverage,data['target']-data['q'][root,choose_col],0.)
    # The search continuation is systematically stronger early in the game.
    bins=np.minimum(11,data['frame']//900)
    train=data['seeds']%13!=0
    for g in (3,4):
        for t in range(12):
            mask=(data['stage']==g)&(bins==t)
            if np.any(mask):residual[mask]-=np.mean(residual[mask&train])
    outcome=store(np.clip(residual/100,-1,1).astype('f'))
    p=prior.softmax(1)
    training=np.flatnonzero(train);priority=np.flatnonzero(train&(labels_by_root['priority']>6))
    trajectory=np.flatnonzero(train&took_search)
    zero_prior=np.zeros_like(np.loadtxt(BASE,delimiter=','),dtype=np.float32)
    for mode in args.modes:
        torch.manual_seed(51907);rng=np.random.default_rng(51907)
        net=Policy('transformer',zero_prior)
        inactive=net.load_state_dict(old,strict=False)
        if set(inactive.missing_keys)!={'candidate.weight','candidate.bias','prior'} or inactive.unexpected_keys:raise ValueError(inactive)
        with torch.no_grad():
            net.candidate.weight.zero_();net.candidate.bias.zero_()
            # A zero output layer preserves the frozen policy exactly at initialization.
            net.prior[:-1].normal_(std=.09)
        net.cuda().eval()
        special=[v for k,v in net.named_parameters() if k.startswith('candidate.') or k=='prior']
        old_params=[v for k,v in net.named_parameters() if not(k.startswith('candidate.') or k=='prior')]
        optm=torch.optim.AdamW([{'params':special,'lr':.00035},{'params':old_params,'lr':.000009}],weight_decay=.0001)
        folder=OUT/mode;folder.mkdir(exist_ok=True)
        trace=dict(mode=mode,baseline=EXPECTED,search_free=True,replayed_roots=int(coverage.sum()),executed_changes=int(took_search.sum()),
                   training_roots=len(training),dev_seed=DEV,curve=[])
        begin=time.monotonic();base_scores=None;best_score=-np.inf;stale=0
        agent=make_agent(net,'cuda','greedy',None,torch)
        for step in range(args.steps+1):
            if step in (0,64,192,384,768,1280,1920,3200,args.steps):
                s=np.concatenate([pool.run(range(DEV+i,DEV+i+pool.n),False,agent)[0][:,0] for i in range(0,768,pool.n)])
                if base_scores is None:base_scores=s.copy()
                delta=paired(s,base_scores)
                trace['curve'].append(dict(step=step,mean=float(s.mean()),p05=float(np.quantile(s,.05)),
                    minimum=int(s.min()),paired=delta,seconds=time.monotonic()-begin))
                if s.mean()>best_score:
                    best_score=float(s.mean());trace['best_step']=step;stale=0
                    file=folder/'best.tmp'
                    torch.save(dict(arch='transformer',forecast=False,state=net.state_dict()),file)
                    file.replace(folder/'best.pt')
                else:stale+=1
                publish(folder/'curve.json',trace);print(mode,step,round(delta['mean'],2),flush=True)
                if step>=768 and stale>=3:break
            if step==args.steps:break
            ix=np.concatenate([rng.choice(training,160),rng.choice(priority,48),rng.choice(trajectory,48)])
            raw=x[ix].float()
            z,v=net(st[ix],raw,ids[ix]);ores=opt[ix]
            # Fit changes in action odds, keeping the old score scale wherever
            # the sampled futures do not discriminate between two candidates.
            diff=(z-prior[ix]).gather(1,ores)
            pred=diff[:,:,None]-diff[:,None,:]
            goal=(dual[ix]/(22. if mode=='residual' else 30.)).clamp(-3.,3.)
            weights=pair_w[ix]
            actor=(weights*F.smooth_l1_loss(pred,goal,reduction='none')).sum()/weights.sum().clamp_min(1)
            anchor=F.kl_div(z[:160].log_softmax(1),p[ix[:160]],reduction='batchmean')
            if mode=='trajectory':
                # Raise the odds of reliably recommended, actually executed actions
                # against the old proposal, without imitating every unexamined move.
                margin=z.gather(1,used[ix,None]).flatten()-z.gather(1,ores[:,:1]).flatten()
                w=took[ix]*(1.+.35*outcome[ix])/.85
                actor=actor+.09*(w*F.softplus(.25-margin)).mean()
            loss=actor+.50*anchor+.045*F.smooth_l1_loss(v,y[ix])
            optm.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.65);optm.step()
        trace.update(finished=True,updates=step,seconds=time.monotonic()-begin)
        publish(folder/'curve.json',trace)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('modes',nargs='+',choices=('residual','trajectory'))
    p.add_argument('--steps',type=int,default=3200)
    a=p.parse_args();pool=Pool(128,4)
    try:run(a,pool)
    finally:pool.close()
