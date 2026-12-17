"""On-policy PPO with an additional counterfactual ranking and value objective from search."""
import argparse
import shutil
import time
import numpy as np
from search_core import Inference,RUN,check_time,digest,publish,torch
from search_distill import load_shards,ranking_targets
from token_evaluation import paired
from token_rollout import Pool
from train_tokens import make_agent,learn

def train(a,pool):
    torch.manual_seed(49193);rng=np.random.default_rng(88019);net=Inference(a.model).net
    optimizer=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.0001)
    d,sources=load_shards(a.data)
    options,prefs,pair_weight=ranking_targets(d)
    tdev="cuda";empty=torch.empty(0,device=tdev)
    q=d["returns"][:,0];value=np.nansum(q,1)/np.maximum(np.isfinite(q).sum(1),1)
    value=np.where(np.isfinite(d["actual_return"]),.5*value+.5*d["actual_return"],value)/100.
    st,ids,opt,target,w,values,prior=[torch.as_tensor(v,device=tdev) for v in
        (d["state"],d["ids"],options,prefs,pair_weight,value.astype(np.float32),d["logits"])]
    guide=prior.softmax(1);training=np.flatnonzero(d["seeds"]%13!=0)
    del d,q,options,prefs,pair_weight,value,prior
    def supervision(model):
        ix=torch.as_tensor(rng.choice(training,96,replace=False),device=tdev)
        z,v=model(st[ix],empty,ids[ix]);cand=z.gather(1,opt[ix]);gap=cand[:,:,None]-cand[:,None,:]
        costs=torch.nn.functional.binary_cross_entropy_with_logits(gap,target[ix],reduction="none")
        ranking=(costs*w[ix]).sum((1,2)).mean()
        kl=torch.nn.functional.kl_div(z.log_softmax(1),guide[ix],reduction="batchmean")
        vloss=torch.nn.functional.smooth_l1_loss(v,values[ix])
        return a.guide*ranking+.12*kl+.04*vloss
    sample=make_agent(net,tdev,"sample",None,torch);greedy=make_agent(net,tdev,"greedy",None,torch)
    folder=RUN/a.name;folder.mkdir(parents=True,exist_ok=True)
    out=dict(parent=digest(a.model),sources=sources,train_start=a.seed,lr=a.lr,guide=a.guide,batch=pool.n,curve=[],validation=[])
    start=0;best=-np.inf;baseline=None;stale=0;t=time.perf_counter()
    last=folder/'latest.pt'
    if last.exists():
        ck=torch.load(last,map_location=tdev)
        if any(ck['out'][k]!=out[k] for k in ('parent','sources','lr','guide','train_start','batch')):
            raise ValueError('Guided PPO input changed')
        net.load_state_dict(ck['state']);optimizer.load_state_dict(ck['optimizer']);rng.bit_generator.state=ck['rng']
        torch.set_rng_state(ck['torch_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
        out=ck['out'];best=ck['best'];baseline=np.array(ck['baseline']);stale=ck['stale'];start=ck['update']
    def evaluate(u):
        nonlocal best,baseline,stale
        scores=np.concatenate([pool.run(range(7300000+j,7300000+j+pool.n),False,greedy)[0][:,0] for j in range(0,512,pool.n)])
        if baseline is None:baseline=scores.copy()
        criterion=float(np.mean(scores-2*np.maximum(6500-scores,0)))
        row=dict(update=u,episodes=u*pool.n,mean=float(scores.mean()),minimum=int(scores.min()),p05=float(np.quantile(scores,.05)),
                 criterion=criterion,paired=paired(scores,baseline))
        if criterion>best:
            best=criterion;stale=0;out['selected_update']=u;tmp=folder/'best.tmp'
            if u:torch.save(dict(arch='transformer-raw',forecast=False,state=net.state_dict()),tmp)
            else:shutil.copyfile(a.model,tmp)
            tmp.replace(folder/'best.pt')
        else:stale+=1
        out['validation'].append(row);out['seconds']=time.perf_counter()-t
        tmp=folder/'latest.tmp';torch.save(dict(state=net.state_dict(),optimizer=optimizer.state_dict(),out=out,update=u,
            rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
            best=best,stale=stale,baseline=baseline.tolist()),tmp);tmp.replace(last)
        publish(folder/'curve.json',out);print(a.name,u,round(row['mean'],1),round(row['paired']['mean'],1),flush=True)
    if not start and not out['validation']:evaluate(0)
    for u in range(start+1,a.updates+1):
        check_time();begin=time.perf_counter();seed=a.seed+(u-1)*pool.n
        scores,frames=pool.run(range(seed,seed+pool.n),False,sample,True)
        count,loss=learn(net,optimizer,frames,rng,None,tdev,torch,False,auxiliary=supervision)
        del frames
        out['curve'].append(dict(update=u,episodes=pool.n,decisions=count,train_mean=float(scores[:,0].mean()),seconds=time.perf_counter()-begin,loss=loss))
        if u in (1,4) or u%8==0 or u==a.updates:evaluate(u)
        if stale>=6 and u>=32:break
    out['episodes']=len(out['curve'])*pool.n;out['finished']=True;publish(folder/'curve.json',out)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("data",nargs='+');p.add_argument("--model",required=True)
    p.add_argument("--seed",required=True,type=int);p.add_argument("--lr",type=float,default=.000025);p.add_argument("--guide",type=float,default=.28)
    p.add_argument("--updates",type=int,default=96);a=p.parse_args();pool=Pool(128,4)
    try:train(a,pool)
    finally:pool.close()
