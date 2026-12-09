"""Compare alternative actions on the new learner's own state distribution."""
import argparse
import shutil
import time
import numpy as np
import torch
from fresh_trim_train import RUN, saved, digest, write
from search_core import Position, branch_matrix, atomic_npz
from planning_env import PlanningEnv, END_FRAME
from token_state import ObservationHistory, pack
from trajectory_racing import SearchInference


class StudentInference(SearchInference):
    def __init__(self,path):
        self.net=saved(path)
        self.raw=False
        self.device='cuda'
        self.seconds=self.states=self.calls=0


def collect(source,count):
    start=time.monotonic()
    path=RUN/source/'best.pt'
    if (RUN/'self-samples.npz').exists():
        raise FileExistsError(RUN/'self-samples.npz')
    snapshot=RUN/'self-source/best.pt'
    snapshot.parent.mkdir(exist_ok=True)
    if not snapshot.exists():
        shutil.copyfile(path,snapshot)
    checkpoint=torch.load(snapshot,map_location='cpu')
    net=StudentInference(snapshot)
    first=68900000
    rng=np.random.default_rng(6701823)
    samples=[]
    for offset in range(0,count,64):
        group=[]
        seen={}
        clocks=rng.integers(0,END_FRAME//4-180,size=(min(64,count-offset),4))+np.arange(4)*END_FRAME//4
        for i in range(len(clocks)):
            env=PlanningEnv(trim_decisions=True,first_cut_input_lock=True)
            env.reset(first+offset+i)
            group.append(Position(env,ObservationHistory(True)))
        live=list(range(len(group)))
        by_game={}
        while live:
            states,ids,logits,values=net.observe([group[i] for i in live])
            nxt=[]
            for i,s,a,z,v in zip(live,states,ids,logits,values):
                p=group[i]
                env=p.env
                j=min(3,env.frame//(END_FRAME//4))
                k=None
                if (a>=0).sum()>=2:
                    if env.first_cut_ticks is not None:
                        name='fresh' if env.visit_trim else 'reopen'
                        cnt=seen.get((i,name),0)+1
                        seen[i,name]=cnt
                        if rng.integers(cnt)==0:
                            k=i,name
                    elif env.frame>=clocks[i,j] and (i,j) not in by_game:
                        k=i,j
                if k is not None:
                    by_game[k]=(i,p.fork(0),s.copy(),a.copy(),z.copy(),float(v))
                env.step(int(a[z.argmax()]))
                if env.frame<END_FRAME:
                    nxt.append(i)
            live=nxt
        for root in by_game.values():
            i,p,*_=root
            samples.append((first+offset+i,group[i].env.points-p.env.points,root))
    data={k:[] for k in ('state','x','ids','opt','valid','gap','value','executed','guide','seeds')}
    branches=steps=before_first=0
    for endgame in (False,True):
        entries=[v for v in samples if (v[2][1].env.frame>=END_FRAME-24*60)==endgame]
        for offset in range(0,len(entries),12):
            chunk=entries[offset:offset+12]
            roots=[v[2] for v in chunk]
            options=[]
            for _,p,s,a,z,v in roots:
                valid=np.flatnonzero(a>=0)
                rank=valid[np.argsort(-z[valid],kind='stable')]
                pick=list(rank[:2])
                if len(rank)>2:
                    pool=rank[2:]
                    pick.append(int(rng.choice(pool)) if rng.random()<.45 else int(pool[0]))
                options.append(pick)
            opt,q,n=branch_matrix(net,roots,3,6,800 if endgame else 24,rng,False,options)
            steps+=n
            for (seed,value,root),cols,futures in zip(chunk,opt,q):
                _,p,state,ids,z,_=root
                mask=cols>=0
                diff=futures[mask]-futures[:1]
                mean=diff.mean(1)
                se=diff.std(1,ddof=1)/np.sqrt(diff.shape[1])
                gain=np.full(3,-np.inf,dtype=np.float32)
                gain[mask]=np.sign(mean)*np.maximum(np.abs(mean)-.6*se,0.)
                acts,rows=p.env.candidates(44)
                x,check=pack(rows,acts)
                np.testing.assert_array_equal(check,ids)
                branches+=diff.size
                before_first+=int(p.env.first_cut_ticks is not None)
                for k,val in dict(state=state,x=x.astype('f2'),ids=ids,opt=cols.clip(min=0).astype('int64'),
                    valid=mask,gap=gain,value=np.float32(value/100),executed=np.int64(cols[0]),
                    guide=z,seeds=seed).items():
                    data[k].append(val)
    atomic_npz(RUN/'self-samples.npz',**{k:np.stack(v) for k,v in data.items()})
    write(RUN/'self-samples.json',dict(seed=first,games=count,source=source,source_sha256=digest(snapshot),
          source_stage=checkpoint['stage'],source_step=checkpoint['step'],
          roots=len(samples),first_cut_roots=before_first,branches=branches,rollout_decisions=steps,
          draws=6,horizon=24,terminal_seconds=24,seconds=time.monotonic()-start))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--from-arm',required=True)
    cli.add_argument('--games',type=int,default=384)
    args=cli.parse_args()
    torch.set_num_threads(1)
    collect(args.from_arm,args.games)
