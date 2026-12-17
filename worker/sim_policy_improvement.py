"""Train a fourth full-network checkpoint on counterfactual simulator returns."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import argparse
import time
import numpy as np
from simulator_ppo import RUN,PARENT,model_path,read_json,write_model,watch,padded,policy
from planning_env import END_FRAME,PlanningEnv
from transfer_selection import scores
from transfer_study import comparison
from experiment import save

TRAIN=list(range(940000,941536))
VALID=list(range(950000,950512))
TEST=list(range(960000,962048))


def choose(env,net):
    ids,x=env.candidates(len(net)-1)
    logits=np.tanh(x@net[:-1])@net[-1]
    return ids,x,logits


def samples(net,rng):
    ordinary=[];repeated=[];anchor=[];seen=0;steps=0
    for n,seed in enumerate(TRAIN):
        env=PlanningEnv();env.reset(seed)
        last=None;streak=0;i=0;flag=False
        while env.frame<END_FRAME:
            ids,x,z=choose(env,net);a=ids[int(z.argmax())]
            # Record one state per repeated unchanged decision situation and random regular decisions.
            signature=(a,tuple(ids),tuple(env.stock),tuple(env.fillets),tuple(env.orders),
                       tuple(map(tuple,env.given)),env.points)
            streak=streak+1 if signature==last else 1;last=signature
            if streak==6 and not flag and len(ids)>1:
                seen+=1;slot=int(rng.integers(seen))
                if len(repeated)<96:repeated.append(env.clone())
                elif slot<96:repeated[slot]=env.clone()
                flag=True
            if n%16==0 and i==(n*17//16)%90 and len(ids)>1:ordinary.append(env.clone())
            if i%37==n%37 and len(ids)>1 and streak==1:anchor.append(x.astype(np.float32))
            env.step(a);i+=1
        steps+=i
    return repeated+ordinary,anchor,len(repeated),seen,steps


def counterfactuals(states,net,control,rng):
    records=[];examples=[];total_steps=rollouts=0
    for i,e in enumerate(states):
        ids,x,z=choose(e,net);base=int(z.argmax())
        alternate=int((np.tanh(x@control[:-1])@control[-1]).argmax())
        options=sorted(set([base,alternate,*np.argsort(-z)[:3].tolist(),*rng.choice(len(ids),min(2,len(ids)),replace=False).tolist()]))
        returns=[]
        for future in rng.integers(0,2**31,size=3):
            row=[]
            for j in options:
                trial=e.clone()
                trial.rng.seed(int(future))
                trial.step(ids[j]);total_steps+=1
                while trial.frame<END_FRAME:
                    k,_,logits=choose(trial,net)
                    trial.step(k[int(logits.argmax())]);total_steps+=1
                row.append(trial.points);rollouts+=1
            returns.append(row)
        table=np.asarray(returns); means=table.mean(axis=0);best=int(means.argmax());parent=options.index(base)
        gains=table[:,best]-table[:,parent]
        records.append(dict(index=i,frame=e.frame,actions=[ids[j] for j in options],greedy=ids[base],returns=returns))
        if gains.mean()>35 and sum(gains>0)>=2:
            examples.append((x.astype(np.float32),options[best],base,float(min(5,gains.mean()/150))))
    return examples,records,total_steps,rollouts


def grad_from_logits(x,h,dz,net):
    g=np.empty_like(net)
    g[:-1]=x.reshape(-1,x.shape[-1]).T@((dz[:,:,None]*net[-1])*(1-h*h)).reshape(-1,net.shape[1])
    g[-1]=np.einsum("ij,ijk->k",dz,h)
    return g


def train_batch(examples,anchors,ref,rng):
    net=ref.copy();m=np.zeros_like(net);v=m.copy();step=0
    for epoch in range(1,25):
        for batch in np.array_split(rng.permutation(len(examples)),max(1,(len(examples)+11)//12)):
            selected=[examples[i] for i in batch]
            x,mask=padded([r[0] for r in selected])
            h=np.tanh(x@net[:-1]);z=h@net[-1]
            dz=np.zeros(z.shape,np.float32)
            for i,(_,win,old,w) in enumerate(selected):
                mag=w/(1+np.exp(np.clip(z[i,win]-z[i,old]-.5,-32,32)))/len(selected)
                dz[i,win]=-mag;dz[i,old]=mag
            g=grad_from_logits(x,h,dz,net)
            x,mask=padded([anchors[i] for i in rng.integers(len(anchors),size=192)])
            _,p0=policy(x,mask,ref,1);h,p1=policy(x,mask,net,1)
            g+=grad_from_logits(x,h,5*(p1-p0)/len(x),net)
            g*=min(1.,.65/max(1e-12,float(np.linalg.norm(g))))
            step+=1;m=.9*m+.1*g;v=.999*v+.001*g*g
            net-=.00065*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
        if epoch in (2,4,8,12,18,24):yield epoch,net.copy()


def statistics(values):
    a=np.asarray(values)
    return dict(mean=float(a.mean()),below_goal=int((a<6500).sum()),minimum=int(a.min()),p01=float(np.quantile(a,.01)),
                selection_value=float(np.mean(a-2*np.maximum(6500-a,0))))


def fit(show):
    path=RUN/"counterfactual.json"
    if path.exists():raise FileExistsError("Completed refinement already exists")
    start=time.perf_counter();rng=np.random.default_rng(74026)
    ref=np.loadtxt(model_path(3),delimiter=",").astype(np.float32)
    control=np.loadtxt(model_path(2),delimiter=",")
    states,anchors,nrep,eligible,steps=samples(ref,rng)
    examples,records,branch_steps,rollouts=counterfactuals(states,ref,control,rng)
    if not examples:raise RuntimeError("No positive counterfactual preferences")
    save(RUN/"counterfactual-returns.json",records)
    print("counterfactuals",len(states),len(examples),rollouts,flush=True)
    base=scores(ref,VALID)
    best=None; curve=[]
    for epoch,net in train_batch(examples,anchors,ref,rng):
        dev=scores(net,VALID);stat=statistics(dev)
        curve.append(dict(epoch=epoch,**stat))
        if best is None or stat["selection_value"]>best[0]:best=(stat["selection_value"],epoch,net)
    choose_seconds=time.perf_counter()-start
    _,epoch,net=best
    write_model(model_path(4),net)
    result=dict(train_range=[TRAIN[0],TRAIN[-1]],validation_range=[VALID[0],VALID[-1]],test_range=[TEST[0],TEST[-1]],
                episodes=len(TRAIN),branches=rollouts,branch_decisions=branch_steps,train_decisions=steps,
                repeated_pool=eligible,repeated_sample=nrep,states=len(states),anchor_states=len(anchors),
                updates_from_states=len(examples),validation_base=statistics(base),curve=curve,selected_epoch=epoch,
                selection_seconds=choose_seconds,hidden_change=float(np.linalg.norm(net[:-1]-ref[:-1])),
                output_change=float(np.linalg.norm(net[-1]-ref[-1])))
    test={}; vals={}
    for label,f in (("parent",PARENT),("stage-2",model_path(2)),("stage-3",model_path(3)),("stage-4",model_path(4))):
        vals[label]=scores(np.loadtxt(f,delimiter=","),TEST)
        test[label]=dict(scores=vals[label].tolist(),**statistics(vals[label]))
    result.update(test=test,versus_ppo=comparison(vals["stage-4"],vals["stage-3"]),
                  versus_parent=comparison(vals["stage-4"],vals["parent"]))
    save(path,result)
    print("extra heldout",{k:(v["mean"],v["below_goal"]) for k,v in test.items()},flush=True)
    if show:save(RUN/"watch-4.json",watch(4))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--watch",action="store_true")
    fit(p.parse_args().watch)
