"""One further policy update using uncertainty-shrunk search targets and exact closing returns."""
import time
import numpy as np
import torch
from torch.nn import functional as F
from offline_advantage import samples
from offline_model import load_direct
from offline_preferences import BASELINE,EXPECTED,OUT,DEV
from search_core import digest,publish
from token_evaluation import paired
from token_rollout import Pool
from train_tokens import make_agent


def score(net,pool):
    agent=make_agent(net,'cuda','greedy',None,torch)
    return np.concatenate([pool.run(range(DEV+i,DEV+i+128),False,agent)[0][:,0] for i in range(0,768,128)])


def fit(pool):
    d,features,hashes=samples(True)
    parent=OUT/'residual/best.pt'
    net=load_direct(parent,'cuda')
    ref_scores=score(load_direct(BASELINE,'cuda'),pool)
    tensor=lambda a:torch.as_tensor(a,device='cuda')
    st,x,ids=[tensor(a) for a in (d['state'],features,d['ids'])]
    with torch.inference_mode():
        logits=[]
        for start in range(0,len(st),256):
            sl=slice(start,start+256)
            logits.append(net(st[sl],x[sl].float(),ids[sl])[0].cpu().numpy())
    prior=np.concatenate(logits);pri=tensor(prior)
    p=pri.softmax(1)
    opt=d['opt'];mask=opt>=0;safe=np.maximum(opt,0)
    z=np.where(mask,np.take_along_axis(prior,safe,axis=1),-np.inf)
    rows=np.arange(len(opt));ref=z.argmax(1)
    diff=d['q']-d['q'][rows,ref,None]
    se=d['se'][rows,:,ref]
    lower=np.maximum(0,np.abs(diff)-1.05*se)
    signed=np.sign(diff)*lower
    # Compare against the second-generation incumbent. Preserve the prior mass
    # assigned to untested actions, and require agreement between future splits.
    l=d['left']-d['left'][rows,ref,None];r=d['right']-d['right'][rows,ref,None]
    gain=np.where(mask & (l*r>0),signed,0.)
    seconds=(10800-d['frame'])/60
    temp=np.where(seconds<30,21.,32.)
    adjusted=z+np.clip(gain/temp[:,None],-5,5)
    probs=np.exp(adjusted-adjusted.max(1,keepdims=True));probs/=probs.sum(1,keepdims=True)
    base=p.cpu().numpy().copy()
    for j in range(len(opt)):
        col=opt[j,mask[j]];base[j,col]=probs[j,mask[j]]*base[j,col].sum()
    target=tensor(base.astype('f'));training=d['seeds']%13!=0
    fresh=np.flatnonzero(training&(d['seeds']>=10200000))
    broad=np.flatnonzero(training);urgent=np.flatnonzero(training&(gain.max(1)>8))
    rng=np.random.default_rng(89032);torch.manual_seed(89032)
    optm=torch.optim.AdamW([{'params':[v for k,v in net.named_parameters() if k.startswith('candidate.') or k=='prior'],'lr':.00016},
        {'params':[v for k,v in net.named_parameters() if not (k.startswith('candidate.') or k=='prior')],'lr':.000008}],weight_decay=.0001)
    folder=OUT/'iteration';folder.mkdir(exist_ok=True)
    log=dict(parent=digest(parent),baseline=EXPECTED,extra_source_hashes=hashes,train_roots=len(broad),curve=[])
    begin=time.monotonic();best=-np.inf;stale=0
    for step in range(2401):
        if step in (0,64,160,384,768,1440,2400):
            scores=score(net,pool);delta=paired(scores,ref_scores)
            log['curve'].append(dict(step=step,mean=float(scores.mean()),minimum=int(scores.min()),
                p05=float(np.quantile(scores,.05)),paired=delta,seconds=time.monotonic()-begin))
            if scores.mean()>best:
                best=scores.mean();stale=0;log['best_step']=step
                tmp=folder/'best.tmp';torch.save(dict(arch='transformer',forecast=False,state=net.state_dict()),tmp);tmp.replace(folder/'best.pt')
            else:stale+=1
            publish(folder/'curve.json',log);print('iteration',step,round(delta['mean'],2),flush=True)
            if step>=768 and stale>=3:break
        if step==2400:break
        ix=np.concatenate((rng.choice(broad,144),rng.choice(urgent,48),rng.choice(fresh,64)))
        z,_=net(st[ix],x[ix].float(),ids[ix]);lp=z.log_softmax(1)
        loss=F.kl_div(lp,target[ix],reduction='batchmean')+.28*F.kl_div(lp[:144],p[ix[:144]],reduction='batchmean')
        optm.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),.55);optm.step()
    log.update(finished=True,updates=step);publish(folder/'curve.json',log)


if __name__=='__main__':
    torch.set_num_threads(1);pool=Pool(128,4)
    try:fit(pool)
    finally:pool.close()
