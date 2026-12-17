"""One on-policy update from real strategic decisions, with a full-layer and output-layer comparison."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
from strategy_experiment import ROOT,OUT,np,game,working_player,save,evaluate

TEMP=.75
def base_model():
    variant=json.loads((OUT/"strategy-input-dev.json").read_text())["selected"]
    return OUT/f"strategy-input-{variant}.csv"

def rollout(worker):
    file=base_model()
    seeds=list(range(29401,29425))
    def run(seed):
        conf={"SUSHI_RL_TEMP":str(round(TEMP*100)),"SUSHI_SAMPLE_SEED":str(seed+811),
              "SUSHI_EVENTS":"1"}
        return game(worker,seed,file,settings=conf)
    with ThreadPoolExecutor(4) as pool: rows=list(pool.map(run,seeds))
    save(OUT/"decision-rollouts.json",dict(temperature=TEMP,parent=file.name,runs=rows))

def dataset():
    report=json.loads((OUT/"decision-rollouts.json").read_text())
    samples=[]; episodes=[]
    for run in report["runs"]:
        events=[]
        for line in (ROOT/run["path"]/"player.log").read_text(encoding="utf-8",errors="replace").splitlines():
            if not line.startswith("SUSHI rl "): continue
            t,s,act,index,old,matrix=line.removeprefix("SUSHI rl ").split("|")
            x=np.array([np.fromstring(row,sep=",") for row in matrix.split(";")])
            events.append((float(t),int(s),int(act),int(index),float(old),x))
        if not events: raise ValueError("Empty trajectory")
        steps=[]
        for i,(t,score,action,index,old,x) in enumerate(events):
            next_t,next_score=(events[i+1][:2] if i+1<len(events) else (0,run["score"]))
            steps.append(len(samples))
            samples.append((x,index,old,score,next_score-score,t-next_t,t,run["score"]-score))
        assert events[0][1]+sum(samples[i][4] for i in steps)==run["score"]
        episodes.append(steps)
    n=len(samples); width=max(len(s[0]) for s in samples); dims=samples[0][0].shape[1]
    x=np.zeros((n,width,dims)); mask=np.zeros((n,width),bool)
    for i,(matrix,*_) in enumerate(samples): x[i,:len(matrix)]=matrix; mask[i,:len(matrix)]=True
    index=np.array([s[1] for s in samples]); old=np.array([s[2] for s in samples])
    reward=np.array([s[4]/100 for s in samples]); dt=np.array([max(0,s[5]) for s in samples])
    remain=np.array([s[6]/180 for s in samples]); returns=np.array([s[7]/100 for s in samples])
    # Clock and inventory features shared by all valid options. The board's leave-action has zero features.
    context=x.max(axis=1)
    critic=np.column_stack((np.ones(n),remain,remain**2,context[:,14:20],context[:,14]*remain))
    adv=np.zeros(n)
    for fold in range(2):
        train=np.concatenate(episodes[1-fold::2])
        beta=np.linalg.solve(critic[train].T@critic[train]+.15*np.eye(critic.shape[1]),critic[train].T@returns[train])
        v=critic@beta
        for ep in episodes[fold::2]:
            advantage=next_v=0.
            for i in reversed(ep):
                delta=reward[i]+next_v-v[i]
                advantage=delta+.95**dt[i]*advantage
                adv[i]=advantage; next_v=v[i]
    adv=(adv-adv.mean())/(adv.std()+1e-8)
    return x,mask,index,old,adv,reward,dt,np.array([len(ep) for ep in episodes])

def distribution(x,mask,net):
    h=np.tanh(x@net[:-1]); z=(h@net[-1])/TEMP
    z[~mask]=-1e9
    p=np.exp(z-z.max(axis=1,keepdims=True)); p/=p.sum(axis=1,keepdims=True)
    return h,p

def train():
    x,mask,chosen,old,adv,reward,dt,lengths=dataset()
    base=np.loadtxt(base_model(),delimiter=",")
    ref=distribution(x,mask,base)[1]
    idx=np.arange(len(x))
    error=float(np.max(abs(ref[idx,chosen]-old)))
    if error>1e-4: raise ValueError(f"Behaviour probabilities differ by {error}")
    records={}
    for arm in ("head","full"):
        rng=np.random.default_rng(29433)
        net=base.copy(); mom=np.zeros_like(net); vel=np.zeros_like(net); step=0
        for epoch in range(4):
            for batch in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/128))):
                h,p=distribution(x[batch],mask[batch],net)
                q=chosen[batch]; j=np.arange(len(batch)); ratio=p[j,q]/old[batch]
                use=np.where(adv[batch]>=0,ratio<=1.2,ratio>=.8)
                # Gradient of the negative clipped objective, plus a small KL to the behaviour policy.
                dz=p.copy(); dz[j,q]-=1
                dz*=((adv[batch]*ratio*use)/len(batch))[:,None]
                dz+=.02*(p-ref[batch])/len(batch); dz/=TEMP
                grad=np.zeros_like(net)
                grad[-1]=(h*dz[:,:,None]).sum(axis=(0,1))
                if arm=="full":
                    dh=dz[:,:,None]*net[-1]*(1-h*h)
                    grad[:-1]=x[batch].reshape(-1,x.shape[-1]).T@dh.reshape(-1,net.shape[1])
                norm=np.linalg.norm(grad); grad/=max(1.,norm/.5)
                mom=.9*mom+.1*grad; vel=.999*vel+.001*grad*grad; step+=1
                net-=.00045*(mom/(1-.9**step))/(np.sqrt(vel/(1-.999**step))+1e-8)
            after=distribution(x,mask,net)[1]
            kl=float((ref*(np.log(ref+1e-20)-np.log(after+1e-20))).sum()/len(x))
            if kl>.025: break
        np.savetxt(OUT/f"decision-ppo-{arm}.csv",net,delimiter=",",fmt="%.10g")
        records[arm]=dict(epochs=epoch+1,kl=kl,hidden_norm=float(np.linalg.norm(net[:-1]-base[:-1])),
                          output_norm=float(np.linalg.norm(net[-1]-base[-1])),parameters=int(net.size if arm=="full" else net.shape[1]))
    save(OUT/"decision-update.json",dict(records=records,transitions=len(x),episodes=len(lengths),
             reward_sum=int(round(reward.sum()*100)),max_behaviour_error=error,mean_dt_s=float(dt.mean()),
             temperature=TEMP,clip=.2,gae_per_second=.95))
    print("PPO",len(x),records,flush=True)

def paired(report,a,b):
    def group(name): return {r["seed"]:r["score"] for r in report["runs"] if r["model"]==name}
    x,y=group(a),group(b)
    if set(x)!=set(y): raise ValueError("Unpaired episode")
    d=np.array([x[s]-y[s] for s in report["seeds"]])
    boot=np.random.default_rng(29464).choice(d,(20000,len(d))).mean(1)
    return dict(mean=float(d.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                wins=int(sum(d>0)),ties=int(sum(d==0)),losses=int(sum(d<0)))

def test(worker):
    cases={"parent":base_model(),"full":OUT/"decision-ppo-full.csv","head":OUT/"decision-ppo-head.csv"}
    dev=evaluate(worker,cases,list(range(29441,29453)))
    dev["paired"]={n:paired(dev,n,"parent") for n in ("full","head")}
    dev["best_mean"]=max(dev["means"],key=dev["means"].get)
    eligible=["parent"]+[n for n in ("full","head") if dev["paired"][n]["ci95"][0]>0]
    dev["accepted"]=max(eligible,key=dev["means"].get)
    save(OUT/"decision-development.json",dev)
    print("PPO BATCH",dev["best_mean"],dev["accepted"],dev["means"],flush=True)
    seeds=np.random.default_rng(29481).choice(700_000_000,20,replace=False).tolist()
    result=evaluate(worker,dict(teacher=None,**cases),seeds)
    result["paired"]={n:paired(result,n,"parent") for n in ("full","head","teacher")}
    result["selected"]=dev["accepted"]; result["best_dev_mean"]=dev["best_mean"]
    save(OUT/"decision-heldout.json",result)
    print("PPO TEST",result["means"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["rollout","fit","test","watch"])
    args=p.parse_args()
    if args.mode=="fit": train()
    elif args.mode=="rollout": rollout(working_player())
    elif args.mode=="test": test(working_player())
    else:
        dev=json.loads((OUT/"decision-development.json").read_text())
        name=dev["best_mean"]
        file=base_model() if name=="parent" else OUT/f"decision-ppo-{name}.csv"
        row=game(working_player(),19220,file,visible=True,audio=True)
        save(OUT/"decision-watch.json",dict(row,batch="ppo",winner=name))
        print("PPO watch",name,row["score"],flush=True)
