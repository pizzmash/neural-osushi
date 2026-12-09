"""Fit action preferences and remaining-score values from paired stochastic rollouts."""
import argparse
import json
import time
import numpy as np
from token_rollout import Pool
from search_core import CHAMPION,RUN,Inference,check_time,digest,publish,torch
from token_evaluation import paired
from train_tokens import make_agent

def load_shards(specs):
    arrays={};sources=[]
    for spec in specs:
        name,limit=spec.split(":");folder=RUN/name
        for i in range(int(limit)):
            marker=folder/f"shard-{i:04}.json";p=marker.with_suffix(".npz")
            info=json.loads(marker.read_text())
            if digest(p)!=info["sha256"]:raise ValueError("Training shard checksum changed")
            sources.append(dict(name=name,shard=i,roots=info["roots"],branches=info["branches"],sha256=info["sha256"]))
            with np.load(p) as d:
                arrays.setdefault('actual_return',[]).append(d['actual_return'] if 'actual_return' in d.files else np.full(len(d['seeds']),np.nan))
                for key in ("state","ids","logits","options","returns","seeds","frame"):
                    arrays.setdefault(key,[]).append(d[key])
    width=max(v.shape[1] for v in arrays['options'])
    draws=max(v.shape[2] for v in arrays['returns'])
    arrays['options']=[np.pad(v,((0,0),(0,width-v.shape[1])),constant_values=-1) for v in arrays['options']]
    arrays['returns']=[np.pad(v,((0,0),(0,width-v.shape[1]),(0,draws-v.shape[2])),constant_values=np.nan) for v in arrays['returns']]
    d={k:np.concatenate(v) for k,v in arrays.items()}
    if len(set(zip(d['seeds'],d['frame'])))!=len(d['seeds']):raise ValueError('Repeated episode decision')
    return d,sources

def targets(d,prior,kind):
    n=len(prior);improved=[];weights=[];soft=[];vals=[];competitor=[]
    for i in range(n):
        good=d["options"][i]>=0
        opt=d["options"][i,good]
        q=d["returns"][i,good,:]
        q=q[:,np.isfinite(q[0])]
        nfuture=q.shape[1]
        delta=q-q[0]
        m=delta.mean(1);se=delta.std(1,ddof=1)/np.sqrt(nfuture)
        # A weakly supported changed action must earn its way past the reference.
        conservative=m-.85*se
        best=int(conservative.argmax())
        if kind=='imitate':
            gain=m-.45*se;best=int(gain.argmax()) if gain.max()>5 else 0
        improved.append(opt[best]);competitor.append(opt[0])
        weights.append(min(3.,max(0.,conservative[best]-2)/45.))
        base=prior[i,opt]
        if kind=='mirror':
            # A relative policy-improvement step leaves the old action odds intact
            # wherever paired future outcomes cannot distinguish the choices.
            adjusted=np.sign(m)*np.maximum(0,np.abs(m)-.7*se-2)
            qlog=base+np.clip(adjusted/24.,-4.,4.)
        elif kind=='soft':
            qlog=.48*base+(m-np.sign(m)*np.minimum(np.abs(m),.6*se))/43.
        else:qlog=base
        legal=d["ids"][i]>=0
        anchor=np.exp(prior[i]-prior[i,legal].max());anchor[~legal]=0;anchor/=anchor.sum()
        conditional=np.exp(qlog-qlog.max());conditional/=conditional.sum()
        target=anchor.copy();target[opt]=conditional*anchor[opt].sum()
        if kind=='imitate':
            target=.12*anchor;target[opt[best]]+=.88
        soft.append(target)
        # Select on one half and evaluate on the other half, in both directions.
        split=nfuture//2;v=[]
        for train,test in ((q[:,:split],q[:,split:]),(q[:,split:],q[:,:split])):
            diff=train-train[0]
            gain=diff.mean(1)-diff.std(1,ddof=1)/np.sqrt(train.shape[1])
            v.append(test[int(gain.argmax())].mean())
        actual=d['actual_return'][i]
        estimate=np.mean(v) if not np.isfinite(actual) else .6*np.mean(v)+.4*actual
        vals.append(estimate/100.)
    return (np.asarray(improved),np.asarray(competitor),np.asarray(weights,np.float32),
            np.asarray(soft,np.float32),np.asarray(vals,np.float32))

def ranking_targets(data):
    opt=data['options'];n,width=opt.shape
    preferences=np.zeros((n,width,width),np.float32);weight=np.zeros_like(preferences)
    for i in range(n):
        k=int((opt[i]>=0).sum());q=data['returns'][i,:k]
        q=q[:,np.isfinite(q[0])]
        differences=q[:,None,:]-q[None,:,:]
        mean=differences.mean(2);se=differences.std(2,ddof=1)/np.sqrt(q.shape[1])
        # The target is the preference between these two counterfactual actions.
        # Discount noisy pairs and remove the arbitrary absolute score of a state.
        preferences[i,:k,:k]=1/(1+np.exp(-np.clip(mean/(17+.7*se),-12,12)))
        w=.15+np.minimum(2.,np.abs(mean)/(22+se))
        weight[i,:k,:k]=np.triu(w,1)/max(1,k*(k-1)//2)
    return np.maximum(opt,0).astype(np.int64),preferences,weight

def probabilities(logits):
    return logits.log_softmax(1)

def train(args,pool):
    model=Inference(args.model);net=model.net
    data,sources=load_shards(args.data)
    state,ids=data["state"],data["ids"]
    before=time.perf_counter()
    prior,old_value=model.arrays(state,ids)
    win,old,weight,soft,value=targets(data,prior,args.kind)
    device=model.device
    st,act,pri,wi,ref,w,tgt,val=[torch.as_tensor(v,device=device) for v in
                                (state,ids,prior,win.astype(np.int64),old.astype(np.int64),weight,soft,value)]
    if args.kind=='ranking':
        pairs,pref,pair_w=[torch.as_tensor(v,device=device) for v in ranking_targets(data)]
    baseline_p=pri.softmax(1)
    # Root validation for value prediction uses separate episodes, excluded from every gradient.
    valid=(data["seeds"]%13)==0
    training=np.flatnonzero(~valid);positive=np.flatnonzero((weight>0)&~valid)
    if not len(positive):raise ValueError("No cross-scenario improvements in supplied data")
    rng=np.random.default_rng(62345)
    optimizer=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.0001)
    folder=RUN/args.name;folder.mkdir(parents=True,exist_ok=True)
    restart=folder/'latest.pt'
    fields=dict(sources=sources,parent=digest(args.model),kind=args.kind,lr=args.lr,anchor=args.anchor,n=len(st),
                value_weight=args.value_weight,dev_seed=args.seed,dev_games=args.dev,epochs=args.epochs,
                train_roots=len(training),policy_preferences=len(positive),value_validation_roots=int(valid.sum()),
                future_draws=data["returns"].shape[-1],curve=[])
    del data,state,ids,prior,old_value,soft,value,weight,win,old
    baseline=None;best=-1e9;start_epoch=0
    if restart.exists():
        saved=torch.load(restart,map_location=device)
        for k in ('parent','kind','lr','anchor','sources','value_weight','dev_seed','dev_games','epochs'):
            if k not in saved['fields']:continue
            if saved['fields'][k]!=fields[k]:raise ValueError('Incompatible resumed fit: '+k)
        fields=saved['fields'];start_epoch=fields['curve'][-1]['epoch'];baseline=np.asarray(saved['baseline'])
        best=saved['best'];rng.bit_generator.state=saved['rng'];net.load_state_dict(saved['state'])
        optimizer.load_state_dict(saved['optim'])
    elif (folder/'curve.json').exists():raise ValueError('Existing fit predates restart checkpoints')
    def evaluate(epoch):
        nonlocal baseline,best
        agent=make_agent(net,device,"greedy",None,torch)
        rec=np.concatenate([pool.run(range(args.seed+j,args.seed+j+pool.n),False,agent)[0]
                            for j in range(0,args.dev,pool.n)])
        sc=rec[:,0]
        if baseline is None:baseline=sc.copy()
        criterion=float(np.mean(sc-2*np.maximum(6500-sc,0)))
        with torch.inference_mode():
            sums=torch.zeros(2,device=device);validation_ids=np.flatnonzero(valid)
            for at in range(0,len(validation_ids),384):
                j=torch.as_tensor(validation_ids[at:at+384],device=device)
                z,vpred=net(st[j],model.zero,act[j]);sums[0]+=((vpred-val[j])**2).sum()
                sums[1]+=torch.nn.functional.kl_div(z.log_softmax(1),baseline_p[j],reduction='sum')
            mse,kl=(sums/len(validation_ids)).cpu().tolist();vrmse=100*np.sqrt(mse)
        r=dict(epoch=epoch,mean=float(sc.mean()),minimum=int(sc.min()),p05=float(np.quantile(sc,.05)),
               criterion=criterion,paired=paired(sc,baseline),value_rmse=vrmse,policy_kl=kl,scores=sc.tolist())
        fields["curve"].append(r)
        # Keep the incumbent available even when every update is worse.
        if criterion>best:
            best=criterion;fields["selected_epoch"]=epoch
            path=folder/"best.pt";tmp=path.with_suffix(".tmp")
            torch.save(dict(arch="transformer-raw",forecast=False,state=net.state_dict()),tmp);tmp.replace(path)
        fields["seconds"]=time.perf_counter()-before
        if epoch%1==0:
            tmp=folder/'latest.tmp';torch.save(dict(state=net.state_dict(),optim=optimizer.state_dict(),rng=rng.bit_generator.state,
                best=best,baseline=baseline.tolist(),fields=fields),tmp);tmp.replace(restart)
        publish(folder/"curve.json",fields)
        print(args.name,epoch,round(sc.mean(),1),"delta",round(r["paired"]["mean"],1),"value rmse",round(vrmse,1),flush=True)
    if baseline is None:evaluate(0)
    for epoch in range(start_epoch+1,args.epochs+1):
        check_time()
        batches=np.array_split(rng.permutation(training),max(1,int(np.ceil(len(training)/128))))
        for batch,ix in enumerate(batches,1):
            ix=torch.as_tensor(ix,device=device)
            logits,v=net(st[ix],model.zero,act[ix]);lp=probabilities(logits)
            anchor=torch.nn.functional.kl_div(lp,baseline_p[ix],reduction="batchmean")
            critic=torch.nn.functional.smooth_l1_loss(v,val[ix])
            if args.kind in ('soft','imitate','mirror'):
                actor=-(lp*tgt[ix]).sum(1).mean()
            elif args.kind=='ranking':
                z=logits.gather(1,pairs[ix]);diff=z[:,:,None]-z[:,None,:]
                loss_pair=torch.nn.functional.binary_cross_entropy_with_logits(diff,pref[ix],reduction='none')
                actor=(loss_pair*pair_w[ix]).sum((1,2)).mean()
            else:
                sel=rng.choice(positive,min(96,len(positive)),replace=False)
                sel=torch.as_tensor(sel,device=device)
                z=net(st[sel],model.zero,act[sel])[0];idx=torch.arange(len(sel),device=device)
                actor=(w[sel]*torch.nn.functional.softplus(.5-z[idx,wi[sel]]+z[idx,ref[sel]])).mean()
            loss=actor+args.anchor*anchor+args.value_weight*critic
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),.7)
            optimizer.step()
            if epoch==1 and len(training)>12000 and batch in (len(batches)//8,len(batches)//4,len(batches)//2):
                evaluate(round(batch/len(batches),3))
        if epoch in (1,2,4,8,12,16,24,32) or epoch==args.epochs:evaluate(epoch)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("data",nargs="+")
    p.add_argument("--model",default=str(CHAMPION));p.add_argument("--kind",choices=("pair","soft","imitate","ranking","mirror"),default="soft")
    p.add_argument("--lr",type=float,default=.000065);p.add_argument("--anchor",type=float,default=1.5)
    p.add_argument("--value-weight",type=float,default=.15);p.add_argument("--epochs",type=int,default=16)
    p.add_argument("--seed",type=int,default=7300000);p.add_argument("--dev",type=int,default=512)
    p.add_argument("--batch",type=int,default=128);p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if args.dev%args.batch:p.error("Development set should contain complete batches")
    pool=Pool(args.batch,args.workers)
    try:train(args,pool)
    finally:pool.close()
