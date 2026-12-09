"""Compare an unsplit parent episode to the same policy at common decision boundaries."""
import argparse
from collections import Counter
import numpy as np
import torch
from planning_env import END_FRAME, OUT, PlanningEnv
from search_core import Position, publish
from token_policy import Policy
from token_state import ObservationHistory
from train_trim import HASH, PARENT, BASE, digest, inputs

RUN = OUT/'preserved-trim'


def parent():
    if digest(PARENT)!=HASH:
        raise ValueError('Reference checkpoint changed')
    torch.set_num_threads(1)
    net=Policy('transformer',np.loadtxt(BASE,delimiter=','))
    net.load_state_dict(torch.load(PARENT,map_location='cpu')['state'])
    return net.cuda().eval()


def position(seed,split,lock,preserve):
    e=PlanningEnv(trim_decisions=split,first_cut_input_lock=lock)
    e.reset(seed)
    return Position(e,ObservationHistory(preserve))


def physical(e):
    # Includes the pending event heap and the state of the order generator.
    return (e.frame,e.points,e.stock,e.fillets,e.orders,e.given,e.refilling,e.due_frame,
            e.usable_frame,e.station,e.last_fish,e.held,e.raw_cursor,e.tray_cursor,e.plate_cursor,
            e.blocked_until_frame,e.rice_empty_frame,e.cut_frame,e.cut_recovery_frames,
            e._queue,e.last_key,e.last_key_frame,e.deliveries,e.wrong,e.rng.getstate())


@torch.no_grad()
def audit(net,seeds,old_lock,new_lock,preserve,random_policy=False,split_net=None):
    counts=Counter()
    first={}
    deltas=[]
    for at in range(0,len(seeds),64):
        cohort=seeds[at:at+64]
        pairs=[(position(s,False,old_lock,False),position(s,True,new_lock,preserve)) for s in cohort]
        rngs=[[np.random.default_rng(s+330) for _ in range(2)] for s in cohort]
        seen=[set() for _ in pairs]
        def mark(i,name,a,b):
            counts[name+'_events']+=1
            if name in seen[i]:
                return
            seen[i].add(name)
            counts[name+'_games']+=1
            first.setdefault(name,dict(seed=cohort[i],old=a,new=b))
        while True:
            live=[(i,j,p) for i,ps in enumerate(pairs) for j,p in enumerate(ps) if p.env.frame<END_FRAME]
            if not live:
                break
            s,x,ids=inputs([p for _,_,p in live])
            shared=s.clone()
            shared[:,:,38:]=0
            z,_=net(shared,x,ids)
            if split_net is not None:
                candidate,_=split_net(s,x,ids)
                side=torch.tensor([j for _,j,_ in live],device=s.device,dtype=torch.bool)
                z=torch.where(side[:,None],candidate,z)
            tensors=[v.cpu().numpy() for v in (shared,x,ids,z)]
            rows={}
            for k,(i,j,p) in enumerate(live):
                a=tensors[2][k]
                col=int(rngs[i][j].integers((a>=0).sum())) if random_policy else int(tensors[3][k].argmax())
                rows[i,j]=(k,int(a[col]))
            for i,(old,new) in enumerate(pairs):
                if (i,0) not in rows or (i,1) not in rows:
                    continue
                counts['common_decisions']+=1
                l,a=rows[i,0];r,b=rows[i,1]
                clock=(old.env.frame,new.env.frame)
                if physical(old.env)!=physical(new.env) or (old.env.board,old.env.intent,old.env.visit_cuts,
                        old.env.board_ready_frame)!=(new.env.board,new.env.intent,new.env.visit_cuts,new.env.board_ready_frame):
                    mark(i,'physical',*clock)
                for arr,name in zip(tensors,('state','candidate_rows','legal','logits')):
                    if not np.array_equal(arr[l],arr[r]):
                        mark(i,name,*clock)
                if a!=b:
                    mark(i,'action',a,b)
            inserted=[]
            for i,j,p in live:
                p.env.step(rows[i,j][1])
                if j==1 and p.env.frame<END_FRAME and p.env.first_cut_ticks is not None:
                    inserted.append(p)
            if inserted:
                if split_net is not None:
                    state,features,actions=inputs(inserted)
                    logits,_=split_net(state,features,actions)
                    choices=actions.gather(1,logits.argmax(1,keepdim=True)).flatten().tolist()
                    if any(a!=33 for a in choices):
                        raise AssertionError('Fallback changed its first-cut choice')
                else:
                    for p in inserted:
                        p.observe()
                for p in inserted:
                    p.env.step(33)
                counts['inserted_decisions']+=len(inserted)
        for i,(old,new) in enumerate(pairs):
            a,b=old.env,new.env
            if physical(a)!=physical(b):
                mark(i,'terminal_physical',a.points,b.points)
            if (a.board,a.intent)!=(b.board,b.intent):
                mark(i,'terminal_board',a.board,b.board)
            deltas.append(b.points-a.points)
    return dict(episodes=len(seeds),first_seed=seeds[0],random_policy=random_policy,
                old_lock=old_lock,new_lock=new_lock,preserve=preserve,counts=dict(counts),first=first,
                score_matches=deltas.count(0),mean_delta=float(np.mean(deltas)),max_abs=max(map(abs,deltas)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=256)
    p.add_argument('--checkpoint',action='store_true')
    args=p.parse_args()
    RUN.mkdir(exist_ok=True)
    net=parent()
    if args.checkpoint:
        from preserved_policy import PreservedPolicy
        ck=torch.load(RUN/'fallback.pt',map_location='cpu')
        saved=PreservedPolicy(np.loadtxt(BASE,delimiter=','),**ck['settings']).cuda().eval()
        saved.load_state_dict(ck['state'])
        proof=audit(net,list(range(51100000,51100000+args.count)),True,True,True,split_net=saved)
        assert proof['score_matches']==args.count and not proof['first'],proof
        publish(RUN/'checkpoint-parity.json',proof)
        print('Checkpoint parity',proof,flush=True)
        raise SystemExit(0)
    seeds=list(range(51000000,51000000+args.count))
    cases=[('archived_vs_previous',False,True,False,False),
           ('lock_only',False,True,True,False),('history_only',True,True,False,False),
           ('archive_clock',False,False,True,False),('matched',True,True,True,False),
           ('random',True,True,True,True)]
    result={}
    for name,old,new,keep,rand in cases:
        cohort=seeds if name!='matched' else list(range(51000000,51000000+max(1024,args.count)))
        result[name]=audit(net,cohort,old,new,keep,rand)
        publish(RUN/'parity.json',result)
        print(name,result[name]['score_matches'],result[name]['counts'],flush=True)
