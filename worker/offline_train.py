"""All-layer direct policy improvement from paired, partially observed action returns."""
import argparse
import time
import numpy as np
import torch
from torch.nn import functional as F
from offline_preferences import BASELINE, EXPECTED, OUT, DEV, archived_rows
from search_core import Inference, publish
from token_evaluation import paired
from token_rollout import Pool
from train_tokens import make_agent


def labels(d):
    opt = d["opt"]
    seen = opt >= 0
    col = np.arange(len(opt))
    prior = d["logits"]
    legal_prior = np.take_along_axis(prior, np.maximum(opt, 0), axis=1)
    incumbent = np.where(seen, legal_prior, -np.inf).argmax(1)
    direction = d["q"][:, :, None] - d["q"][:, None, :]
    first = d["left"][:, :, None] - d["left"][:, None, :]
    second = d["right"][:, :, None] - d["right"][:, None, :]
    se = d["se"]
    # Require the sign to survive two disjoint sets of future orders.
    agreed = (first * second > 0)
    gap = np.sign(direction) * np.maximum(np.abs(direction) - .8 * se, 0.)
    weight = np.triu(seen[:, :, None] & seen[:, None, :], 1) * (.12 + .88 * agreed) / (1+(se/25)**2)
    strongest = np.max(np.where(seen, gap[col, :, incumbent], 0.), axis=1)
    # Split selection and scoring: a positive advantage on the other half moves the
    # policy toward the selected action. Negative held-out advantages reverse it.
    picks = np.stack([np.where(seen, v, -np.inf).argmax(1) for v in (d['left'],d['right'])],1)
    gains = np.stack([v[col,picks[:,j]]-v[col,incumbent] for j,v in enumerate((d['right'],d['left']))],1)
    return dict(options=np.maximum(opt,0).astype(np.int64),gap=gap.astype('f'),weight=weight.astype('f'),
                priority=strongest, picks=np.take_along_axis(opt,picks,axis=1).astype(np.int64),
                gains=gains.astype('f'), incumbent=opt[col,incumbent].astype(np.int64))


def fit(data, targets, mode, pool, steps, seed, parent, name):
    net = Inference(parent).net
    device = next(net.parameters()).device
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    aux = torch.nn.Linear(64,1).to(device)
    torch.nn.init.zeros_(aux.weight)
    torch.nn.init.zeros_(aux.bias)
    optimizer = torch.optim.AdamW([*net.parameters(),*aux.parameters()],lr=.000045,weight_decay=.0002)
    train = np.flatnonzero(data["seeds"] % 13 != 0)
    hold = np.flatnonzero(data["seeds"] % 13 == 0)
    high = train[targets["priority"][train] > 10]
    mid = train[(targets["priority"][train] > 2) & (targets["priority"][train] <= 10)]
    state,ids,prior,val,opts,gap,w,picks,gains,inc = [torch.as_tensor(a,device=device) for a in
        (data["state"],data["ids"],data["logits"],data["target"]/100,targets["options"],targets["gap"],targets["weight"],
         targets["picks"],targets["gains"],targets["incumbent"])]
    base = prior.softmax(1)
    folder = OUT/name
    folder.mkdir(parents=True, exist_ok=True)
    agent = make_agent(net,device,"greedy",None,torch)
    empty = torch.empty(0,device=device)
    baseline = None
    best = -float("inf")
    start = time.monotonic()
    log = dict(mode=mode,starting_model=str(parent.name),baseline=EXPECTED,seed=seed,
               train_roots=len(train),diagnostic_roots=len(hold),priority_over10=len(high),priority_2_to10=len(mid),
               dev_seed=DEV,dev_n=768,curve=[])
    stale=0

    def evaluate(step):
        nonlocal baseline,best,stale
        scores=np.concatenate([pool.run(range(DEV+i,DEV+i+pool.n),False,agent)[0][:,0]
                               for i in range(0,768,pool.n)])
        if baseline is None:baseline=scores.copy()
        diff=paired(scores,baseline)
        # Root diagnostics are grouped by game, separate from full-episode selection.
        matched=changed=0
        for idx in np.array_split(hold,max(1,int(np.ceil(len(hold)/384)))):
            with torch.inference_mode():
                pred=net(state[idx],empty,ids[idx])[0].argmax(1).cpu().numpy()
            changed+=int((pred!=data["logits"][idx].argmax(1)).sum())
            matched+=len(idx)
        entry=dict(step=step,mean=float(scores.mean()),p05=float(np.quantile(scores,.05)),minimum=int(scores.min()),
                   paired=diff,root_change_rate=changed/matched,seconds=time.monotonic()-start)
        log['curve'].append(entry)
        if entry['mean']>best:
            best=entry['mean'];stale=0
            log['best_step']=step
            tmp=folder/'best.tmp'
            torch.save(dict(arch='transformer-raw',forecast=False,state=net.state_dict()),tmp)
            tmp.replace(folder/'best.pt')
        else:stale+=1
        publish(folder/'curve.json',log)
        print(name,step,round(entry['mean'],1),round(diff['mean'],2),flush=True)

    evaluate(0)
    for step in range(1,steps+1):
        ix=np.concatenate([rng.choice(train,160),rng.choice(high,56),rng.choice(mid,40)])
        x=state[ix];a=ids[ix]
        features,context=net.action_features(x,empty,a)
        z=net.actor(features).squeeze(-1).masked_fill(a<0,-10000.)
        predicted_value=net.critic(context).flatten()+x[:,0,0]*75.
        gather=opts[ix]
        selected=z.gather(1,gather)
        z_diff=selected[:,:,None]-selected[:,None,:]
        weight=w[ix]
        margin=(gap[ix].abs()/23.).clamp(.25,4.)
        sign=gap[ix].sign()
        supported=weight*(gap[ix].abs()/(gap[ix].abs()+12.))
        if mode=="focus":
            actor=(supported*F.softplus(margin-sign*z_diff)).sum()/supported.sum().clamp_min(1)
        elif mode=="crossfit":
            actual=gains[ix].clamp(-90,90)
            cross=z.gather(1,picks[ix])-z.gather(1,inc[ix,None])
            actor=(actual.abs()/35*F.softplus(.35-cross*actual.sign())).mean()
        else:
            # Measured point differences determine the scale of the actor's logits.
            actor=(weight*F.smooth_l1_loss(z_diff,(gap[ix]/20).clamp(-8,8),reduction='none')).sum()/weight.sum().clamp_min(1)
        predicted=aux(features).squeeze(-1).gather(1,gather)
        pd=predicted[:,:,None]-predicted[:,None,:]
        critic=(weight*F.smooth_l1_loss(pd,(gap[ix]/40.).clamp(-10,10),reduction='none')).sum()/weight.sum().clamp_min(1)
        anchor=F.kl_div(F.log_softmax(z[:160],1),base[ix[:160]],reduction='batchmean')
        loss=actor+(.75 if mode=="focus" else .55)*anchor+.25*critic+.09*F.smooth_l1_loss(predicted_value,val[ix])
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.8);optimizer.step()
        if step in (64,192,384,768,1280,1920,steps):
            evaluate(step)
            if stale>=3 and step>=768:break
    log.update(finished=True,updates=step,seconds=time.monotonic()-start)
    publish(folder/'curve.json',log)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('modes',nargs='+',choices=('focus','crossfit','gap'))
    p.add_argument('--steps',type=int,default=1920)
    args=p.parse_args()
    data=archived_rows();targets=labels(data)
    pool=Pool(128,4)
    try:
        for i,mode in enumerate(args.modes):
            fit(data,targets,mode,pool,args.steps,51801+i,BASELINE,mode)
    finally:pool.close()
