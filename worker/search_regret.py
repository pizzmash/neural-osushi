"""Learn a direct expected-gain policy from paired action returns; tune the override threshold on development only."""
import argparse
import shutil
import time
import numpy as np
from search_core import BASE,RUN,digest,publish,torch,check_time
from search_distill import load_shards
from search_network import RegretPolicy
from token_evaluation import paired
from token_rollout import Pool
from train_tokens import make_agent

def train(a,pool):
    torch.set_num_threads(1);torch.manual_seed(7829)
    folder=RUN/a.name;folder.mkdir(parents=True,exist_ok=True)
    net=RegretPolicy(np.loadtxt(BASE,delimiter=","),shortlist=a.shortlist).cuda()
    ck=torch.load(a.model,map_location='cpu')
    if ck["arch"]!='transformer-raw':raise ValueError('Expected a single frozen proposal Transformer')
    net.base.load_state_dict(ck["state"]);net.eval()
    d,sources=load_shards(a.data)
    q=d["returns"];mask=d['options']>=0
    draws=np.isfinite(q).sum(2)
    diff=q-q[:,:1,:]
    mean=np.nansum(diff,2)/np.maximum(draws,1)
    noise=np.sqrt(np.nansum((diff-mean[:,:,None])**2,2)/np.maximum(draws-1,1)/np.maximum(draws,1))
    weight=(mask/(1+(noise/55)**2));weight[:,0]=0
    weight/=np.maximum(weight.sum(1,keepdims=True),.01)
    value=np.nansum(q[:,0],1)/np.maximum(draws[:,0],1)
    actual=d['actual_return'];value=np.where(np.isfinite(actual),.5*actual+.5*value,value)/100.
    state,ids,opt,goal,w,values=[torch.as_tensor(v,device="cuda") for v in
        (d["state"],d["ids"],np.maximum(d["options"],0).astype(np.int64),
         np.clip(mean/60.,-6,6).astype(np.float32),weight.astype(np.float32),value.astype(np.float32))]
    empty=torch.empty(0,device='cuda')
    train=np.flatnonzero(d['seeds']%13!=0);valid=np.flatnonzero(d['seeds']%13==0)
    del d,q,diff,mean,noise,weight,draws,mask,value,actual
    optimizer=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=a.lr,weight_decay=.0003)
    rng=np.random.default_rng(28593);t=time.perf_counter();start=0;baseline=None;best=-np.inf
    out=dict(parent=digest(a.model),sources=sources,n=len(state),train=len(train),validation=len(valid),
             shortlist=a.shortlist,lr=a.lr,curve=[],trainable=sum(p.numel() for p in net.parameters() if p.requires_grad))
    last=folder/"latest.pt"
    if last.exists():
        r=torch.load(last,map_location='cuda')
        if r['out']['parent']!=out['parent'] or r['out']['sources']!=sources:raise ValueError('Changed regret training sources')
        net.load_state_dict(r['state']);optimizer.load_state_dict(r['optimizer']);rng.bit_generator.state=r['rng']
        start=r['epoch'];best=r['best'];baseline=np.asarray(r['baseline']);out=r['out']
    def evaluate(epoch,threshold):
        nonlocal baseline,best
        net.threshold=threshold;agent=make_agent(net,'cuda','greedy',None,torch)
        scores=np.concatenate([pool.run(range(a.seed+j,a.seed+j+pool.n),False,agent)[0][:,0]
                               for j in range(0,a.dev,pool.n)])
        if baseline is None:baseline=scores.copy()
        measure=float(np.mean(scores-2*np.maximum(6500-scores,0)))
        entry=dict(epoch=epoch,threshold=threshold,mean=float(scores.mean()),criterion=measure,
            minimum=int(scores.min()),p05=float(np.quantile(scores,.05)),paired=paired(scores,baseline))
        if measure>best:
            best=measure;out['selected']=entry.copy();tmp=folder/'best.tmp'
            if epoch==0:shutil.copyfile(a.model,tmp)
            else:torch.save(dict(arch='search-ranker',forecast=False,threshold=threshold,shortlist=a.shortlist,state=net.state_dict()),tmp)
            tmp.replace(folder/'best.pt')
        out['curve'].append(entry);out['seconds']=time.perf_counter()-t;publish(folder/'curve.json',out)
        print(a.name,epoch,threshold,round(scores.mean(),1),round(entry['paired']['mean'],2),flush=True)
    if baseline is None:evaluate(0,1000000.)
    for epoch in range(start+1,a.epochs+1):
        check_time()
        for ix in np.array_split(rng.permutation(train),max(1,int(np.ceil(len(train)/192)))):
            ix=torch.as_tensor(ix,device='cuda')
            _,prediction,v=net.estimates(state[ix],empty,ids[ix]);test=prediction.gather(1,opt[ix])
            dist=test-test[:,:1];loss=(torch.nn.functional.smooth_l1_loss(dist,goal[ix],reduction='none')*w[ix]).sum(1).mean()
            loss=loss+.09*torch.nn.functional.smooth_l1_loss(v,values[ix])
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
        if epoch in (1,3,6,10,16) or epoch==a.epochs:
            with torch.inference_mode():
                errors=[]
                for indices in np.array_split(valid,max(1,int(np.ceil(len(valid)/384)))):
                    ii=torch.as_tensor(indices,device="cuda");_,v,_=net.estimates(state[ii],empty,ids[ii])
                    vv=v.gather(1,opt[ii]);errors.extend((((vv-vv[:,:1]-goal[ii])**2*w[ii]).sum(1)).cpu().tolist())
                out.setdefault('root_rmse',[]).append(dict(epoch=epoch,points=60*float(np.sqrt(np.mean(errors)))))
            for threshold in a.thresholds:evaluate(epoch,threshold)
            tmp=folder/'latest.tmp';torch.save(dict(state=net.state_dict(),optimizer=optimizer.state_dict(),rng=rng.bit_generator.state,
                epoch=epoch,best=best,baseline=baseline.tolist(),out=out),tmp);tmp.replace(last)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("data",nargs="+");p.add_argument("--model",required=True)
    p.add_argument("--shortlist",type=int,default=4);p.add_argument("--thresholds",type=float,nargs='+',default=[6.,15.,30.])
    p.add_argument("--lr",type=float,default=.0003);p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--seed",type=int,default=7300000);p.add_argument("--dev",type=int,default=512);a=p.parse_args()
    if a.dev%128:raise ValueError('Development batch size is 128')
    pool=Pool(128,4)
    try:train(a,pool)
    finally:pool.close()
