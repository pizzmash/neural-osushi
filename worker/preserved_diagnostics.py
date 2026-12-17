"""Paired action diagnostics on identical simulator states and repeated Unity games."""
import argparse
import json
from collections import Counter
import numpy as np
from planning_env import END_FRAME, OUT

RUN=OUT/'preserved-trim'


def trace(row):
    log=OUT.parent/row['path'].replace('\\','/')/'player.log'
    events=[]
    for line in log.read_text(encoding='utf-8',errors='replace').splitlines():
        if line.startswith('SUSHI event '):
            action,_,obs,_=line[12:].split('|',3)
            events.append((int(action),int(obs.split(',',1)[0])))
        elif line.startswith('SUSHI first-cut '):
            a,t=events.pop()
            assert a==int(line.rsplit('|',1)[1])
    return events


def native(prefix):
    from search_core import publish
    runs={}
    for rep in (1,2):
        raw=json.loads((RUN/f'{prefix}-{rep}.json').read_text())
        for row in raw:
            a='old' if row['model'].endswith('trajectory/best.pt') else 'new'
            runs[row['seed'],a,rep]=row,trace(row)
    result=[]
    for seed in sorted({s for s,_,_ in runs}):
        def compare(a,b):
            l,x=runs[(seed,)+a]
            r,y=runs[(seed,)+b]
            n=next((i for i,(p,q) in enumerate(zip(x,y)) if p[0]!=q[0]),min(len(x),len(y)))
            start_offset=y[0][1]-x[0][1]
            first_time=next((i for i,(p,q) in enumerate(zip(x[:n],y[:n])) if abs(q[1]-p[1]-start_offset)>5),None)
            return dict(scores=[l['score'],r['score']],common_prefix=n,lengths=[len(x),len(y)],
                        identical_actions=n==len(x)==len(y),first_relative_timing_diff=first_time,
                        relative_delta_ms=None if first_time is None else y[first_time][1]-x[first_time][1]-start_offset)
        result.append(dict(seed=seed,within_old=compare(('old',1),('old',2)),
              within_new=compare(('new',1),('new',2)),across1=compare(('old',1),('new',1)),
              across2=compare(('old',2),('new',2))))
    publish(RUN/f'{prefix}-comparison.json',result)
    for group in ('within_old','within_new','across1','across2'):
        print(group,[r[group]['scores'] for r in result],[r[group]['first_relative_timing_diff'] for r in result])


def drift():
    import torch
    from train_trim import inputs
    from trim_parity_audit import parent,position
    from token_state import ObservationHistory,simulation_state
    from full_trim_ppo import load
    from preserved_policy import PreservedPolicy
    from token_rollout import BASE
    from search_core import publish
    old=parent()
    ppo=load(OUT/'full-trim-ppo/best.pt')
    ck=torch.load(RUN/'challenger.pt',map_location='cpu')
    residual=PreservedPolicy(np.loadtxt(BASE,delimiter=','),**ck['settings']).cuda().eval()
    residual.load_state_dict(ck['state'])
    totals=Counter()
    with torch.inference_mode():
        for at in range(0,256,64):
            group=[position(55100000+i,True,True,True) for i in range(at,at+64)]
            original_history=[ObservationHistory() for _ in group]
            live=list(range(len(group)))
            while live:
                states,rows,ids=inputs([group[i] for i in live])
                raw=states.clone()
                raw[:,:,38:]=0
                baseline=old(raw,rows,ids)[0].argmax(1)
                prev=torch.as_tensor(np.stack([simulation_state(group[i].env,original_history[i],False)
                                               for i in live]),device=states.device)
                ppo_cols=ppo(prev,rows,ids)[0].argmax(1).tolist()
                residual_cols=residual(states,rows,ids)[0].argmax(1).tolist()
                action_ids=ids.cpu().numpy()
                for j,(i,col) in enumerate(zip(live,baseline.tolist())):
                    e=group[i].env
                    first=e.first_cut_ticks is not None
                    zone='first_cut' if first else 'menu' if e.board<0 else 'after_cut'
                    if first:
                        col=1  # Ordered IDs [leave,cut] at this node.
                    totals[zone]+=1
                    totals[zone+'_ppo_changes']+=int(ppo_cols[j]!=col)
                    totals[zone+'_residual_changes']+=int(residual_cols[j]!=col)
                    e.step(int(action_ids[j,col]))
                live=[i for i in live if group[i].env.frame<END_FRAME]
    publish(RUN/'drift.json',dict(seed=55100000,count=256,decisions=dict(totals)))
    print(totals)


def intervention_values():
    """Select the first eight interventions by seed, independently of final score."""
    import torch
    from train_trim import inputs,finish,model
    from trim_parity_audit import position
    from token_rollout import BASE
    from preserved_policy import PreservedPolicy
    from search_core import publish
    from search_report import interval
    folder=RUN/'one-change'
    rows=json.loads((folder/'test-challenger.json').read_text())
    if not any(r['fresh_returns']+r['reentry_returns'] for r in rows):
        folder=RUN
        rows=json.loads((folder/'test-challenger.json').read_text())
    seeds=[r['seed'] for r in rows if r['fresh_returns']+r['reentry_returns']][:8]
    ck=torch.load(folder/'challenger.pt',map_location='cpu')
    net=PreservedPolicy(np.loadtxt(BASE,delimiter=','),**ck['settings']).cuda().eval()
    net.load_state_dict(ck['state'])
    continuation=model()
    rng=np.random.default_rng(61597)
    results=[]
    with torch.inference_mode():
        for seed in seeds:
            p=position(seed,True,True,True)
            while p.env.frame<END_FRAME:
                s,x,ids=inputs([p])
                a=int(ids[0,net(s,x,ids)[0].argmax()])
                if p.env.first_cut_ticks is not None and a==32:
                    break
                p.env.step(a)
            else:
                raise ValueError(f'Failed to reproduce intervention at {seed}')
            forks=[]
            for future in rng.integers(2**32,size=64):
                for a in (33,32):
                    alt=p.fork(int(future))
                    alt.env.step(a)
                    forks.append(alt)
            scores=np.array([r['score'] for r in finish(continuation,forks,'parent')]).reshape(-1,2)
            diff=np.diff(scores,axis=1).flatten()
            results.append(dict(seed=seed,frame=p.env.frame,fish=p.env.board,just_trimmed=p.env.visit_trim,
                     rice=p.env.stock[7],rice_refilling=p.env.refilling[7],intent=p.env.intent,
                     paired_future_draws=len(diff),mean_gain=float(diff.mean()),ci=interval(diff),
                     wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum())))
    publish(folder/'intervention-values.json',dict(selection='first eight intervened seeds in numerical order',
                                                  independent_future_draws=64,roots=results))
    print([(r['seed'],r['mean_gain']) for r in results],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('native','drift','values'))
    parser.add_argument('--prefix',default='native-parity')
    a=parser.parse_args()
    if a.mode=='native':
        native(a.prefix)
    elif a.mode=='drift':
        drift()
    else:
        intervention_values()
