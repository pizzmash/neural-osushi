"""Distill stage four, then train all actor and critic weights with masked PPO."""
import argparse
import hashlib
import json
import time
from token_rollout import BASE, RUN, METRICS, Pool
import numpy as np

def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def make_agent(net, device, mode, baseline, torch, temperature=1.):
    def decide(s,x,a):
        if mode == "teacher":
            logits = np.tanh(x @ baseline[:-1]) @ baseline[-1]
            return np.where(a>=0, logits,-1e9).argmax(1), np.zeros(len(a)), np.zeros(len(a))
        with torch.inference_mode():
            logits,value = net(*(torch.as_tensor(v,device=device) for v in (s,x,a)))
            if mode == "sample":
                probs = torch.log_softmax(logits/temperature,dim=1)
                j = probs.exp().multinomial(1)
                info = torch.cat((j, probs.gather(1,j),value[:,None]),1).cpu().numpy()
                return info[:,0].astype(np.int64), info[:,1], info[:,2]
            return logits.argmax(1).cpu().numpy(), None, None
    return decide

def learn(net, optimizer, frames, rng, teacher, device, torch, imitate, anchor=0., auxiliary=None, temperature=1.,
          policy_reference=None, reference_weight=0.):
    n = max(int(f["ids"].max()) for f in frames)+1
    carry, nxt, ret = np.zeros(n), np.zeros(n), np.zeros(n)
    for f in reversed(frames):
        i=f["ids"]
        r=f["reward"][i]
        ret[i] += r
        carry[i] = r + nxt[i] - f["value"] + .965**f["dt"][i]*carry[i]
        nxt[i] = f["value"]
        f["adv"] = carry[i].astype(np.float32)
        f["ret"] = ret[i].astype(np.float32)
    data = {k:torch.as_tensor(np.concatenate([f[k] for f in frames]),device=device)
            for k in ("state","x","actions","old","chosen","adv","ret")}
    if policy_reference is not None and reference_weight:
        with torch.no_grad():
            batches=zip(*(data[key].split(384) for key in ("state","x","actions")))
            data["reference"] = torch.cat([(policy_reference(s,x,a)[0]/temperature).softmax(1)
                                            for s,x,a in batches])
    adv = data["adv"]
    data["adv"] = (adv-adv.mean())/(adv.std()+1e-6)
    totals = []
    for epoch in range(2):
        for ids in np.array_split(rng.permutation(len(adv)),int(np.ceil(len(adv)/384))):
            b={k:v[ids] for k,v in data.items()}
            z,value=net(b["state"],b["x"],b["actions"])
            lp=(z/temperature).log_softmax(1)
            if imitate:
                with torch.no_grad():
                    target=(torch.tanh(b["x"] @ teacher[:-1]) @ teacher[-1]).masked_fill(b["actions"]<0,-1e4).softmax(1)
                actor=-(target*lp).sum(1).mean()
            else:
                l=lp.gather(1,b["chosen"].long()[:,None]).flatten()
                ratio=(l-b["old"]).exp()
                actor=-torch.minimum(ratio*b["adv"],ratio.clamp(.8,1.2)*b["adv"]).mean()
            if anchor and not imitate:
                with torch.no_grad():
                    guide=(torch.tanh(b["x"] @ teacher[:-1]) @ teacher[-1]).masked_fill(b["actions"]<0,-1e4).softmax(1)
                actor=actor + anchor*torch.nn.functional.kl_div(lp,guide,reduction="batchmean")
            if "reference" in b:
                actor=actor + reference_weight*torch.nn.functional.kl_div(lp,b["reference"],reduction="batchmean")
            vl=torch.nn.functional.smooth_l1_loss(value,b["ret"])
            loss=actor+.12*vl
            if auxiliary is not None:
                loss=loss+auxiliary(net)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
            optimizer.step()
            totals.append(torch.stack((actor.detach(),vl.detach())))
    return len(adv),torch.stack(totals).mean(0).tolist()

def train(args, pool):
    import torch
    from token_policy import Policy
    torch.set_num_threads(1)
    torch.manual_seed(70623)
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device(args.device)
    baseline=np.loadtxt(BASE,delimiter=",").astype(np.float32)
    if hashlib.sha256(BASE.read_bytes()).hexdigest() != "a343f565dea61cdf674034c3daf54bd44973fc725df660afcab4a0bd15205d84":
        raise RuntimeError("Stage four checksum mismatch")
    teacher=torch.tensor(baseline,device=device)
    net=Policy(args.arch,baseline).to(device)
    if args.initial:
        initial=torch.load(RUN/args.initial,map_location=device)
        assert initial["arch"]==args.arch and initial["forecast"]==args.forecast
        net.load_state_dict(initial["state"])
    optimizer=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.0001)
    path=RUN/args.name
    path.mkdir(parents=True,exist_ok=True)
    curve_path=path/"progress.json"
    if curve_path.exists():
        raise FileExistsError(curve_path)
    meta=dict(arch=args.arch,forecast=args.forecast,device=str(device),batch=args.batch,workers=args.workers,
              initial=args.initial, lr=args.lr, anchor=args.anchor,train_start=args.train_start, shortfall_cost=args.shortfall_cost,
              trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),curve=[],validation=[],
              baseline_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest())
    def save_model(file):
        tmp=file.with_suffix(".tmp")
        torch.save(dict(arch=args.arch,forecast=args.forecast,state=net.state_dict()),tmp)
        tmp.replace(file)
    rng=np.random.default_rng(4173)
    greedy=make_agent(net,device,"greedy",baseline,torch)
    guide=make_agent(net,device,"teacher",baseline,torch)
    sample=make_agent(net,device,"sample",baseline,torch)
    def dev_scores(actor,forecast):
        return np.concatenate([pool.run(range(1810000+i*args.batch,1810000+(i+1)*args.batch),forecast,actor)[0][:,0] for i in range(args.dev_batches)])
    reference=dev_scores(guide,False)
    meta["reference_mean"]=float(reference.mean())
    best=-np.inf
    training=0.
    def criterion(scores):
        return float((scores-args.shortfall_cost*np.maximum(6500-scores,0)).mean())
    if args.initial:
        initial_scores=dev_scores(greedy,args.forecast)
        best=criterion(initial_scores)
        save_model(path/"best.pt")
        meta.update(selected_update=0,initial_dev_mean=float(initial_scores.mean()),initial_criterion=best)
    stagnant=0
    for it in range(1 if args.initial else 1-args.imitation_batches,args.updates+1):
        start=time.perf_counter()
        distill=it<=0
        seeds=np.arange(args.batch)+args.train_start+it*args.batch
        rows,frames=pool.run(seeds,args.forecast,guide if distill else sample,True)
        rollout=time.perf_counter()-start
        count,loss=learn(net,optimizer,frames,rng,teacher,device,torch,distill,args.anchor)
        del frames
        duration=time.perf_counter()-start
        training+=duration
        meta["curve"].append(dict(update=it,kind="distill" if distill else "ppo",episodes=len(rows),
            decisions=count,mean=float(rows[:,0].mean()),seconds=duration,rollout_s=rollout,loss=loss))
        if it in (0,1) or (it>0 and it%args.evaluate_every==0) or it==args.updates:
            scores=dev_scores(greedy,args.forecast)
            delta=scores-reference
            stage=dict(update=it,mean=float(scores.mean()),paired_delta=float(delta.mean()),scores=scores.tolist())
            stage.update(criterion=criterion(scores),below_goal=int((scores<6500).sum()))
            if stage["criterion"]>best:
                stagnant=0
                best=stage["criterion"]
                save_model(path/"best.pt")
                meta["selected_update"]=it
            elif it>1:
                stagnant+=1
            meta["validation"].append(stage)
            if it in (0,args.updates): save_model(path/f"update-{it}.pt")
        meta["training_seconds"]=training
        meta["ppo_episodes"]=max(0,it)*args.batch
        meta["device_name"]=torch.cuda.get_device_name() if device.type=="cuda" else "CPU"
        early=bool(args.patience and stagnant>=args.patience)
        if early:
            meta["stopped_after_checks"]=stagnant
            save_model(path/f"update-{it}.pt")
        write(curve_path,meta)
        print(args.name,it,round(rows[:,0].mean(),1),round(duration,2),"s, best dev",best,flush=True)
        if early:break

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arch",choices=["transformer","mlp","transformer-raw","mlp-raw"],required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--forecast",action="store_true")
    p.add_argument("--batch",type=int,default=96)
    p.add_argument("--updates",type=int,default=12)
    p.add_argument("--evaluate-every",type=int,default=4)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--shortfall-cost",type=float,default=0.)
    p.add_argument("--imitation-batches",type=int,default=1)
    p.add_argument("--patience",type=int,default=0)
    p.add_argument("--device",default="cuda")
    p.add_argument("--initial")
    p.add_argument("--lr",type=float,default=.00018)
    p.add_argument("--anchor",type=float,default=0.)
    p.add_argument("--train-start",type=int,default=1820000)
    p.add_argument("--dev-batches",type=int,default=1)
    args=p.parse_args()
    pool=Pool(args.batch,args.workers)
    try: train(args,pool)
    finally: pool.close()
