"""Fit a fresh-trained policy to scored alternative moves and expanded-board branches."""
import argparse
import json
import time
import numpy as np
from fresh_trim_train import (RUN, OUT, BATCH, DEV, Pool, saved, load_branches, branch_loss,
                              checkpoint, digest, write, evaluate)


def records():
    pieces=[]
    for marker in (sorted((OUT/'search-v1/trajectory4').glob('shard-*.json'))+
                   sorted((OUT/'offline-policy-v2/endgame-labels').glob('shard-*.json'))):
        source=json.loads(marker.read_text())
        path=marker.with_suffix('.npz')
        assert digest(path)==source['sha256']
        closing=marker.parent.name=='endgame-labels'
        feature_path=path if closing else OUT/'offline-policy-v2/features/trajectory4'/path.name
        with np.load(path) as d,np.load(feature_path) as f:
            if not closing:
                assert str(f['source'])==source['sha256']
            state,rows,ids=d['state'],f['x'],d['ids']
            # An archived ordinary board visit always made its first slice.
            # The remaining slab fraction and candidate row encode the old visit.
            stock=state[:,1:3,0]
            state[:,1:3,38]=(stock>0)&(stock<1)
            cut=(ids==33)
            board=state[:,0,6]>0
            counts=(rows[:,:,36]*cut).sum(1).astype('f')/2
            state[:,0,38]=np.where(board,np.maximum(counts,.1),0.)
            opt=d['options']
            valid=opt>=0
            returns=np.nan_to_num(d['returns'])
            diff=returns-returns[:,:1]
            delta=diff.mean(2)
            se=diff.std(2,ddof=1)/np.sqrt(diff.shape[2])
            corrected=np.sign(delta)*np.maximum(np.abs(delta)-.6*se,0.)
            score=np.where(valid,corrected,-np.inf)
            executed=np.argmax(d['logits'],axis=1) if closing else f['executed']
            pad=((0,0),(0,8-opt.shape[1]))
            pieces.append(dict(state=state,x=rows,ids=ids,opt=np.pad(np.maximum(opt,0).astype(np.int64),pad),
                  valid=np.pad(valid,pad),gap=np.pad(score.astype('f'),pad,constant_values=-np.inf),
                  value=(d['actual_return']/100).astype('f'),
                  executed=executed.astype(np.int64),guide=d['logits'].astype('f'),seeds=d['seeds']))
    assert len(pieces)==64
    return {k:np.concatenate([v[k] for v in pieces]) for k in pieces[0]}


def fit(pool,source,steps,self_sample=False,conservative=False):
    import torch
    from torch.nn import functional as F
    folder=RUN/('selective-fit' if conservative else 'self-fit' if self_sample else 'search-fit')
    folder.mkdir(exist_ok=True)
    if (folder/'curve.json').exists():
        raise FileExistsError(folder/'curve.json')
    path=RUN/source/'best.pt'
    if self_sample:
        meta=json.loads((RUN/'self-samples.json').read_text())
        assert meta['source_sha256']==digest(path)
        with np.load(RUN/'self-samples.npz') as archive:
            data={k:archive[k] for k in archive.files}
    else:
        data=records()
    train=np.flatnonzero(data['seeds']%13!=0)
    training_games=len(np.unique(data['seeds'][train]))
    high=train[data['gap'][train].max(1)>8]
    late=train[data['state'][train,0,0]<.24]
    d={k:torch.as_tensor(v,device='cuda') for k,v in data.items() if k!='seeds'}
    del data
    net=saved(path)
    with torch.no_grad():
        prior=[]
        for s,x,a in zip(*(d[k].split(256) for k in ('state','x','ids'))):
            prior.append(net(s,x.float(),a)[0])
        z=torch.cat(prior)
        prior=z.softmax(1)
        covered=z.gather(1,d['opt']).masked_fill(~d['valid'],-10000.)
        # Teach the relative ranking inside the small set that was searched.
        # Leave out untested options from the relative loss; anchor all legal moves.
        scale=torch.where(d['state'][:,0,:1]<.17,14.,22.)
        adjusted=.4*covered+.2*d['guide'].gather(1,d['opt'])+d['gap']/scale
        target=adjusted.softmax(1)
        if conservative:
            current=z.argmax(1)
            hit=(d['opt']==current[:,None]) & d['valid']
            current_score=d['gap'].gather(1,hit.long().argmax(1,keepdim=True)).squeeze(1)
            advantage,local=d['gap'].max(1)
            advantage=(advantage-current_score).masked_fill(~hit.any(1),0.)
            alternative=d['opt'].gather(1,local[:,None]).squeeze(1)
            weight=((advantage-8).clamp(0,80)/100).clamp(max=.6)
            high=train[weight[train].cpu().numpy()>0]
            assert len(high)
            # Explicit support from search is needed to move any probability mass.
            distilled=(1-weight[:,None])*prior
            distilled.scatter_add_(1,alternative[:,None],weight[:,None])
    branches=load_branches(torch)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.000009 if conservative else .000025,weight_decay=.0001)
    rng=np.random.default_rng(81732)
    log=dict(initial=path.relative_to(RUN).as_posix(),initial_sha=digest(path),
             stage='expanded student rollouts' if self_sample else 'trajectory4 search games and terminal endgame branches',
             train_roots=len(train),search_games=training_games,
             expanded_roots=len(branches['gain']),dev=[],curve=[])
    best=-np.inf
    start=time.monotonic()
    for step in range(steps+1):
        if step in (0,64,192,384,768,1280,1920,steps):
            rows=evaluate(net,pool,DEV,256)
            mean=float(np.mean([r['score'] for r in rows]))
            rec=dict(phase=folder.name,step=step,mean=mean)
            if mean>best:
                best=mean
                checkpoint(net,folder/'best.pt',folder.name,step)
                log['best']=rec
            log['dev'].append(rec)
            write(folder/'curve.json',log)
            print(folder.name,step,round(mean,2),'best',round(best,2),flush=True)
            if step>=768 and all(r['mean']<best-2 for r in log['dev'][-3:]):
                break
        if step==steps:
            break
        ix=np.r_[rng.choice(train,144),rng.choice(high,64),rng.choice(late,48)]
        logits,value=net(d['state'][ix],d['x'][ix].float(),d['ids'][ix])
        lp=logits.log_softmax(1)
        ranked=logits.gather(1,d['opt'][ix]).masked_fill(~d['valid'][ix],-10000.)
        relative=-(target[ix]*ranked.log_softmax(1)).sum(1).mean()
        anchor=F.kl_div(lp[:144],prior[ix[:144]],reduction='batchmean')
        behavior=F.nll_loss(lp,d['executed'][ix])
        if conservative:
            loss=F.kl_div(lp,distilled[ix],reduction='batchmean')+.15*anchor
        else:
            loss=relative+.65*anchor+.12*behavior+.12*F.smooth_l1_loss(value,d['value'][ix])
            loss+=.11*branch_loss(net,branches,rng,torch,64)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        optimizer.step()
        if step%32==0:
            log['curve'].append(dict(step=step,loss=float(loss.detach())))
    log.update(complete=True,seconds=time.monotonic()-start,steps=step)
    write(folder/'curve.json',log)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--from-arm',required=True)
    p.add_argument('--steps',type=int,default=1920)
    p.add_argument('--self-sample',action='store_true')
    p.add_argument('--conservative',action='store_true')
    args=p.parse_args()
    pool=Pool(BATCH,6,trim_decisions=True,preserve_parent=True)
    try:
        import torch
        torch.set_num_threads(1)
        fit(pool,args.from_arm,args.steps,args.self_sample,args.conservative)
    finally:
        pool.close()
