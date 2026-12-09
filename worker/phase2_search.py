"""Collect paired, terminal action comparisons from archived phase-one decisions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import time

import numpy as np
import torch

from phase1_replay import Monitor, OUT as SOURCE, read, sha, write
from phase1_report import data, action_list
from fresh_trim_self import StudentInference
from offline_eval import freeze
from planning_env import END_FRAME, RICE, NORI
from search_core import atomic_npz, Position, continuation_actions
from token_state import ObservationHistory, pack


OUT=SOURCE.parent/'phase2'
MODEL=SOURCE.parent/'paired/candidate.pt'
K=4
DRAWS=16
PART=24
SEED=781306
METRICS=('score','wait_actions','wait_frames','empty_count','empty_frames','rice_frames',
         'nori_frames','delivered','bonus','remaining_slices','wrong')


def plan():
    spec=read(SOURCE/'protocol.json')
    assert spec['model']==sha(MODEL)
    path=OUT/'protocol.json'
    settings=dict(model=spec['model'],draws=DRAWS,selection_draws=DRAWS//2,options=K,
       part=PART,seed=SEED,metrics=list(METRICS),source=sha(SOURCE/'protocol.json'),
       score='final points after one choice followed by the original greedy model',
       objective={'A':'score','B':'score - 1 per wait decision - 2 per empty re-entry',
                  'C':'score - 4 per second of explicit wait, empty re-entry and internal rice/nori wait'},
       tie='highest original policy logit, with original action first',
       sampling='Uniform game then uniform decision for random. Retrospective groups use 0, 4, 10 decisions before the event, dropping unavailable offsets. Only the first empty return is the event for loops.',
       split='first 8 common draws for choice, independent last 8 for evaluation. No tuning on the evaluation draws.')
    freeze(path,settings)
    jobs=OUT/'sample.json'
    if jobs.exists():
        assert read(jobs)['protocol']==sha(path)
        return read(jobs)['groups']
    d=data(spec,spec['count'])
    rng=np.random.default_rng(SEED)
    previous=read(SOURCE/'diagnostic-sample.json')
    excluded=set(previous['exclude'])
    for g in previous['groups'].values():
        excluded.update(r['seed'] for r in g['records'])
    fresh=~np.isin(d['seed'],list(excluded))
    groups=[]
    for name,mask,at,limit in [
            ('random',d['score']>=0,None,1024),
            ('wait',(d['longest_wait']>=240)&fresh,'wait_at',192),
            ('nori',(d['nori_max']>=120)&fresh,'nori_at',176),
            ('rice',(d['rice_frames']>=360)&fresh,'rice_at',192),
            ('loop_empty',(d['starts_no_rice']==1)&fresh,'loop_at',160),
            ('loop_full',d['starts_no_rice']==0,'loop_at',100)]:
        eligible=np.flatnonzero(mask)
        for i in rng.choice(eligible,min(limit,len(eligible)),replace=False):
            idx=int(rng.integers(d['decisions'][i])) if at is None else int(d[at][i])+int(at=='loop_at')
            assert 0<=idx<d['decisions'][i]
            groups.append(dict(seed=int(d['seed'][i]),event=idx,group=name,previous=not bool(fresh[i])))
    rng.shuffle(groups)
    write(jobs,dict(protocol=sha(path),groups=groups))
    return groups


def proposals(e,ids,z):
    ranked=[int(ids[i]) for i in np.argsort(-z,kind='stable') if ids[i]>=0]
    choices=[int(ids[z.argmax()])]
    def add(condition):
        for a in ranked:
            if a not in choices and condition(a):
                choices.append(a)
                break
    def ready(a):
        return (a<28 and e.stock[RICE] and not e.refilling[RICE] and
            (a//4>=3 or a//4 in e.fillets) and (a//4 not in (3,4) or e.stock[NORI] and not e.refilling[NORI]))
    add(lambda a:True)
    add(ready)
    add(lambda a:28<=a<31)
    if len(choices)<K:
        add(lambda a:a<28 and a//4 not in (3,4) and a//4!=choices[0]//4)
    for a in ranked:
        if len(choices)<K and a not in choices: choices.append(a)
    return [choices[0]]+[a for a in ranked if a in choices[1:]]


def get_roots(net,items):
    roots=[]
    for item in items:
        seed,index=item['seed'],item['event']
        moves=action_list(seed)
        p=Position(Monitor(seed),ObservationHistory(True))
        for i in range(index+1):
            if index-i in ((0,) if item['group']=='random' else (0,4,10)):
                root=p.fork(1)
                state,ids,z,_=[v[0] for v in net.observe([root])]
                choices=proposals(root.env,ids,z)
                actions,features=root.env.candidates(44)
                x,a=pack(features,actions)
                assert np.array_equal(ids,a)
                if moves[i]!=choices[0]:
                    # Preserve the recorded comparison when a nearly tied logit changes across batch sizes.
                    j=actions.index(moves[i])
                    assert z.max()-z[j]<.001
                    choices=[moves[i]]+[v for v in choices if v!=moves[i]]
                    choices=choices[:K]
                roots.append((root,dict(**item,idx=i,lag=index-i,frame=p.env.frame,points=p.env.points,
                     original=moves[i],state=state,ids=ids,logits=z,x=x,options=choices+[-1]*(K-len(choices)))))
            if i<index:
                p.observe()
                p.env.step(moves[i])
    return roots


def apply_move(pos,a,counts):
    e=pos.env
    start=e.frame
    empty=a==32 and e.first_cut_ticks is not None and not e.visit_trim
    e.step(a)
    if a==31:
        counts[0]+=1
        counts[1]+=e.frame-start
    if empty:
        counts[2]+=1
        counts[3]+=e.frame-start+counts[4]
    counts[4]=e.frame-start


def evaluate(net,roots):
    result=np.full((len(roots),K,DRAWS,len(METRICS)),-1,np.int32)
    queue=[]
    steps=0
    def flush():
        nonlocal steps
        live=queue[:]
        queue.clear()
        for _ in range(1201):
            active=[]
            for job in live:
                pos,counts,i,j,k=job
                e=pos.env
                if e.frame<END_FRAME:
                    active.append(job)
                    continue
                old=roots[i][0].env
                result[i,j,k]=(e.points,*counts[:4],e.rice-old.rice,e.nori-old.nori,
                              e.deliveries-old.deliveries,len(e.bonus)-len(old.bonus),
                              10-e.fillets.count(-1),e.wrong-old.wrong)
            if not active:return
            moves=continuation_actions(net,[v[0] for v in active],'transformer')
            for (pos,counts,_,_,_),a in zip(active,moves.tolist()):
                apply_move(pos,a,counts)
            steps+=len(active)
            live=active
        raise RuntimeError('Unfinished branch')
    for i,(root,row) in enumerate(roots):
        futures=np.random.default_rng([SEED,row['seed'],row['idx']]).integers(1,2**62,size=DRAWS)
        for k,future in enumerate(futures):
            for j,a in enumerate(row['options']):
                if a<0:continue
                pos=root.fork(future)
                counts=[0]*5
                apply_move(pos,a,counts)
                steps+=1
                queue.append((pos,counts,i,j,k))
                if len(queue)>=320:flush()
    if queue:flush()
    assert np.all((result[:,:,:,0]>=0)==(np.array([v['options'] for _,v in roots])[:,:,None]>=0))
    return result,steps


def init():
    global NET
    torch.set_num_threads(1)
    assert sha(MODEL)==read(OUT/'protocol.json')['model']
    NET=StudentInference(MODEL)


def batch(job):
    part,items=job
    dest=OUT/'parts'/f'{part:03}.npz'
    meta=dest.with_suffix('.json')
    key=hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()
    if meta.exists():
        m=read(meta)
        assert m['inputs']==key and m['sha256']==sha(dest) and m['protocol']==sha(OUT/'protocol.json')
        return m
    begin=time.monotonic()
    roots=sorted(get_roots(NET,items),key=lambda x:x[1]['frame'])
    outcomes,steps=evaluate(NET,roots)
    fields={k:np.stack([v[k] for _,v in roots]) for k in roots[0][1]}
    atomic_npz(dest,outcomes=outcomes,**fields)
    m=dict(part=part,inputs=key,sha256=sha(dest),protocol=sha(OUT/'protocol.json'),
           roots=len(roots),branches=int((outcomes[:,:,:,0]>=0).sum()),decisions=steps,seconds=time.monotonic()-begin)
    write(meta,m)
    return m


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--pilot',action='store_true')
    args=cli.parse_args()
    items=plan()
    tasks=[(i//PART,items[i:i+PART]) for i in range(0,len(items),PART)]
    if args.pilot:tasks=tasks[:4]
    start=time.monotonic()
    done=[]
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn'),initializer=init) as pool:
        jobs=[pool.submit(batch,task) for task in tasks]
        for f in as_completed(jobs):
            done.append(f.result())
            totals={k:sum(m[k] for m in done) for k in ('roots','branches','decisions','seconds')}
            write(OUT/('pilot.json' if args.pilot else 'progress.json'),dict(**totals,
                  parts=len(done),target=len(tasks),elapsed=time.monotonic()-start))
            if len(done)%4==0 or len(done)==len(tasks):
                print(len(done),len(tasks),totals['roots'],totals['branches'],round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    main()
