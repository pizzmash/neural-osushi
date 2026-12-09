"""Batched search over strategic decisions with independent, common future draws."""
import copy
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
import torch
from planning_env import END_FRAME, PlanningEnv, OUT
from token_policy import Policy
from token_rollout import BASE, RUN as TOKEN_RUN
from token_state import ObservationHistory, OPTIONS, simulation_state

RUN_NAME=os.environ.get("SUSHI_SEARCH_RUN","search-v1")
if Path(RUN_NAME).name!=RUN_NAME or RUN_NAME in ("",".",".."):raise ValueError("Expected a run directory name")
RUN=OUT/RUN_NAME
CHAMPION=TOKEN_RUN/"raw-observation-scale/best.pt"
BASE_HASH="d2162615ef9197f00d44b30a84731033dc8833bd10df76bb958cedcae4b484bc"
DEADLINE=float(os.environ.get("SUSHI_SEARCH_DEADLINE_EPOCH","inf"))

def check_time():
    if time.time()>=DEADLINE: raise TimeoutError("Experiment wall-time budget exhausted")

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def publish(path, obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def atomic_npz(path, **data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    with tmp.open("wb") as out: np.savez_compressed(out,**data)
    tmp.replace(path)

@dataclass
class Position:
    env: PlanningEnv
    history: ObservationHistory

    def fork(self, future):
        return self.with_rng(random.Random(int(future)))

    def with_rng(self,rng):
        # A search fork never inherits the real future order stream. All other mutable
        # game data are private to the branch. Timers and queue entries are scalars/tuples.
        e=copy.copy(self.env)
        if e.external is not None or e.record_events: raise ValueError("Search requires generated orders and numeric state")
        for key,value in vars(e).items():
            if isinstance(value,list):
                setattr(e,key,[v.copy() if isinstance(v,list) else v for v in value])
        e.rng=rng
        h=ObservationHistory(self.history.preserve_parent)
        h.since=self.history.since.copy()
        h.first_return_used=self.history.first_return_used
        return Position(e,h)

    def observe(self):
        return simulation_state(self.env,self.history,False)

class Inference:
    def __init__(self, model=CHAMPION, device="cuda"):
        torch.set_num_threads(1)
        if digest(CHAMPION)!=BASE_HASH: raise RuntimeError("Frozen reference has changed")
        ck=torch.load(model,map_location="cpu")
        if ck['forecast'] or ck['arch'] not in ('transformer-raw','search-ranker'):raise ValueError('Unexpected observation contract')
        if ck['arch']=='search-ranker':
            from search_network import RegretPolicy
            net=RegretPolicy(np.loadtxt(BASE,delimiter=','),ck['threshold'],ck['shortlist'])
        else:net=Policy(ck['arch'],np.loadtxt(BASE,delimiter=','))
        self.net=net.to(device).eval()
        self.net.load_state_dict(ck["state"])
        self.device=device
        self.calls=self.states=0
        self.seconds=0.
        self.zero=torch.empty(0,device=device)

    def arrays(self,s,a):
        logits=[]; values=[]
        with torch.inference_mode():
            for start in range(0,len(a),384):
                before=time.perf_counter()
                st=torch.from_numpy(s[start:start+384]).to(self.device)
                ids=torch.from_numpy(a[start:start+384]).to(self.device)
                z,v=self.net(st,self.zero,ids)
                packed=torch.cat((v[:,None],z),1).cpu().numpy()
                values.append(packed[:,0]*100.)
                logits.append(packed[:,1:])
                self.calls+=1;self.states+=len(packed);self.seconds+=time.perf_counter()-before
        return np.concatenate(logits),np.concatenate(values)

    def observe(self,positions):
        s=np.stack([p.observe() for p in positions])
        a=np.full((len(s),OPTIONS),-1,np.int16)
        for i,p in enumerate(positions):
            ids=p.env.actions()
            if not ids: raise ValueError("Terminal position passed for inference")
            a[i,:len(ids)]=ids
        z,v=self.arrays(s,a)
        return s,a,z,v

    def timing(self):
        return dict(calls=self.calls,states=self.states,seconds=self.seconds,
                    ms_per_batch=1000*self.seconds/max(1,self.calls),
                    amortized_ms_per_state=1000*self.seconds/max(1,self.states))

def collect_positions(net,seeds,sample_salt,closing_fraction=0.):
    # Four strata, including early, middle and closing play. Exactly one snapshot
    # per independent episode. No full game/held-out order stream is stored.
    rng=np.random.default_rng(sample_salt)
    seeds=np.array(seeds,dtype=np.int64)
    targets=((np.arange(len(seeds))%4+rng.random(len(seeds)))*END_FRAME/4).astype(int)
    if closing_fraction:
        closing=rng.random(len(seeds))<closing_fraction
        targets[closing]=END_FRAME-rng.integers(90,1801,size=closing.sum())
    targets=np.minimum(targets,END_FRAME-140)
    live=[]
    params=None
    for i,seed in enumerate(seeds):
        e=PlanningEnv(parameters=params);params=e.params;e.reset(int(seed))
        live.append((i,Position(e,ObservationHistory())))
    out=[]
    while live:
        check_time()
        s,a,z,v=net.observe([p for _,p in live])
        nxt=[]
        for j,(i,p) in enumerate(live):
            if p.env.frame>=targets[i] and a[j,1]>=0:
                out.append((i,p,s[j],a[j],z[j],float(v[j])))
                continue
            p.env.step(int(a[j,z[j].argmax()]))
            if p.env.frame<END_FRAME:nxt.append((i,p))
        live=nxt
    return sorted(out,key=lambda item:item[0])

def option_indices(a,z,rng,width,diverse):
    legal=np.flatnonzero(a>=0)
    rank=legal[np.argsort(-z[legal],kind="stable")]
    if len(rank)<=width:return rank
    if not diverse:return rank[:width]
    # Include top-2 (near ties), one long shot and a random remaining legal option.
    picked=list(rank[:max(1,width-2)])
    picked.append(rank[-1])
    left=[j for j in rank if j not in picked]
    if len(picked)<width:picked.append(int(rng.choice(left)))
    return np.asarray(picked,int)

def continuation_actions(net,group,policy):
    if policy=='transformer':
        _,ids,z,_=net.observe(group)
        return ids[np.arange(len(group)),z.argmax(1)]
    if policy!='stage4':raise ValueError(policy)
    from planning_env import REMAINING
    if not hasattr(net,'rollout_weights'):net.rollout_weights=np.loadtxt(BASE,delimiter=',')
    weights=net.rollout_weights;out=[]
    for p in group:
        e=p.env;remaining=float(REMAINING[e.frame])
        for i,flag in enumerate(e.refilling):p.history.age(i,flag,remaining)
        for i,order in enumerate(e.orders):p.history.age(9+i,order is None,remaining)
        ids,x=e.candidates(len(weights)-1)
        out.append(ids[int((np.tanh(x@weights[:-1])@weights[-1]).argmax())])
    return out

def greedy_returns(net,positions,horizon,leaf="value",continuation="transformer"):
    """Points at terminal, or paid points plus estimated remaining score at cutoff."""
    out=np.zeros(len(positions)); live=list(range(len(positions))); steps=0
    for depth in range(horizon+1):
        active=[]
        for j in live:
            if positions[j].env.frame>=END_FRAME:out[j]=positions[j].env.points
            else:active.append(j)
        if not active:break
        group=[positions[j] for j in active]
        if depth==horizon:
            _,_,_,v=getattr(net,'leaf_override',net).observe(group)
            if leaf=="terminal":raise RuntimeError("Terminal rollout exceeded the decision limit")
            out[active]=[p.env.points for p in group]+v
            break
        acts=continuation_actions(net,group,continuation)
        for p,act in zip(group,acts):p.env.step(int(act))
        steps+=len(group)
        live=active
    return out,steps

def branch_matrix(net,roots,width,draws,horizon,rng,diverse=True,option_sets=None):
    # Chunk branches across states and futures so each inference remains batched.
    options=np.full((len(roots),width),-1,np.int16)
    returns=np.full((len(roots),width,draws),np.nan,np.float32)
    keys=[];positions=[];steps=0
    def flush():
        nonlocal steps
        if not positions:return
        scores,n=greedy_returns(net,positions,horizon,"terminal" if horizon>=800 else "value")
        steps+=len(keys)+n
        for (i,j,d),score in zip(keys,scores):returns[i,j,d]=score-roots[i][1].env.points
        keys.clear();positions.clear()
        check_time()
    for i,(_,p,s,a,z,v) in enumerate(roots):
        chosen=option_indices(a,z,rng,width,diverse) if option_sets is None else option_sets[i]
        if len(chosen)>width or len(set(chosen))!=len(chosen) or any(a[k]<0 for k in chosen):
            raise ValueError("Invalid branch candidates")
        options[i,:len(chosen)]=chosen
        for d in range(draws):
            future=int(rng.integers(1,2**62))
            for j,k in enumerate(chosen):
                trial=p.fork(future)
                trial.env.step(int(a[k]))
                keys.append((i,j,d));positions.append(trial)
                if len(keys)>=256:flush()
    flush()
    return options,returns,steps
