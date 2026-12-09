"""Monte Carlo search over short, observation-dependent plans for an existing policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import torch

from phase1_replay import Monitor, read, sha, write, END_FRAME, RICE, NORI
from phase1_report import action_list
from phase2_search import MODEL, proposals, apply_move
from phase3_sample import OUT
from last_rice_audit import ready
from search_core import Position, atomic_npz
from token_state import ObservationHistory, pack
from fresh_trim_self import StudentInference
from offline_eval import freeze

SALT=198874
SCREEN,TEST,DEPTH,PART=8,12,18,20
COLS=('score','delivered','bonus','wait','empty','rice','nori','waits','returns','unused',
      'last_served','last_complete','lead','cuts_refill','changes','last_wrap','wrong','cuts_before')
ARMS=('base','one','multi','last')
LIMIT=16


class Audit(Monitor):
    """Observe the first depletion after the starting state, without modifying any events."""
    measuring=False
    used=done=last_complete=lead=cuts_refill=last_wrap=cuts_before=0
    last_plate=-1
    opened=0

    def record(self,kind,item):
        super().record(kind,item)
        if not self.measuring or self.done:return
        if kind=='use' and item==RICE and not self.stock[RICE]:
            self.used=1
        if kind=='cut':
            if self.used:self.cuts_refill+=1
            else:self.cuts_before+=1
        if not self.used:return
        if kind=='placed' and self.last_plate<0:
            p,f=item
            self.last_plate=p
            self.last_wrap=int(f in (3,4))
            self.last_complete=int(len(self.given[p])==3)
        elif kind=='open' and item==self.last_plate and self.last_complete:
            self.opened=self.frame
        elif kind=='refill_end' and item==RICE:
            self.done=1
            if self.opened:self.lead=self.frame-self.opened


def init():
    global net
    torch.set_num_threads(1)
    assert sha(MODEL)==read(OUT/'protocol.json')['model']
    net=StudentInference(MODEL)


def root(row):
    i=row['idx']
    seq=action_list(row['seed'])
    pos=Position(Audit(row['seed']),ObservationHistory(True))
    e=pos.env
    for a in seq[:i]:
        pos.observe()
        e.step(a)
    state,ids,z,_=[v[0] for v in net.observe([pos])]
    assert int(ids[z.argmax()])==seq[i]
    if row['group'].startswith('last_') or row['group'] in ('rice','loop_empty'):
        assert e.stock[RICE]==3 and e.board<0 and not e.refilling[RICE]
    e.measuring=True
    actions,features=e.candidates(44)
    x,check=pack(features,actions)
    assert np.array_equal(ids,check)
    opts=proposals(e,ids,z)
    # Also cover immediate completions that fall outside the policy's top ranks.
    ranked=ids[np.argsort(-z,kind='stable')]
    finish=next((int(k) for k in ranked if 0<=k<28 and e.stock[RICE] and
                 not e.refilling[RICE] and len(e.given[k%4])==2 and ready(e,k)),None)
    if finish is not None and finish not in opts:
        opts=opts[:3]+[finish]
    return pos,dict(**row,frame=e.frame,state=state,ids=ids,logits=z,x=x,options=opts,
                    rice_left=e.stock[RICE],original=seq[i])


def decision(e,ids,z,mode,depth,top):
    # Only the current observation is used. The archive's event type, timing and future
    # draws are unavailable to every candidate. Mode 0 returns to the policy at once.
    if mode==0 or depth>=DEPTH:return top
    if mode>=5:
        if depth not in ((1,3,7) if mode==5 else (2,4,6)):return top
        ranked=ids[np.argsort(-z,kind='stable')]
        valid=ranked[ranked>=0]
        return int(valid[min(1+int(mode==6 and depth==4),len(valid)-1)])
    if e.board>=0:
        if mode in (1,3) and top==32 and e.first_cut_ticks is not None and not e.visit_trim and 33 in ids:
            return 33
        return top
    rice=e.stock[RICE] if not e.refilling[RICE] else 0
    if mode==4 and (rice!=1 or e.used or top>=28 or not ready(e,top)):return top
    block=(top==31 or (top<28 and (not rice or (top//4 in (3,4) and
            (not e.stock[NORI] or e.refilling[NORI])))))
    if mode==1 and not block:return top
    if mode in (2,3) and not block and (e.used or rice>3):return top
    ordered=[int(k) for k in ids[np.argsort(-z,kind='stable')] if k>=0]
    available=[a for a in ordered if rice and ready(e,a)]
    closing=[a for a in available if len(e.given[a%4])==2]
    if mode==4:return closing[0] if closing else top
    if mode in (2,3) and not e.used and rice<=3:
        if mode==2 and closing:return closing[0]
        if mode==3 and rice==1 and closing:
            return next((a for a in closing if a//4 not in (3,4)),closing[0])
        if mode==3 and rice>1 and available:
            # Compare doing a slow job earlier with leaving it until the refill.
            return next((a for a in available if a//4 in (3,4)),available[0])
    if not block:return top
    if available:return available[0]
    prep=[a for a in ordered if 28<=a<31]
    if not prep:return top
    demand=e.counts()
    need=[a for a in prep if sum(d[a-28] for d in demand)>e.fillets.count(a-28)]
    if need:return need[0]
    return prep[0] if mode==1 and top==31 else top


def futures(row,test):
    return np.random.default_rng([SALT,row['seed'],row['idx'],int(test)]).integers(
        1,2**62,size=TEST if test else SCREEN)


def rollout(roots,plans,test=False,size=320):
    draws=TEST if test else SCREEN
    result=np.full((len(roots),LIMIT,draws,len(COLS)),-1,np.int32)
    paths=np.full((len(roots),LIMIT,draws,DEPTH),-1,np.int8)
    todo=[]
    steps=0
    def flush():
        nonlocal steps
        live=todo.copy()
        for depth in range(1,1201):
            live=[job for job in live if job[0].env.frame<END_FRAME]
            if not live:break
            _,ids,z,_=net.observe([job[0] for job in live])
            best=ids[np.arange(len(live)),z.argmax(1)]
            steps+=len(live)
            for j,(p,t,i,m,d,mode) in enumerate(live):
                top=int(best[j])
                a=decision(p.env,ids[j],z[j],mode,depth,top) if mode and depth<DEPTH else top
                if depth<DEPTH:paths[i,m,d,depth]=a
                t[5]+=int(a!=top)
                apply_move(p,a,t)
        assert not live
        for p,t,i,m,d,mode in todo:
            e,b=p.env,roots[i][0].env
            assert e.frame==END_FRAME and e.wrong==b.wrong
            result[i,m,d]=(e.points,e.deliveries-b.deliveries,len(e.bonus)-len(b.bonus),
                t[1],t[3],e.rice-b.rice,e.nori-b.nori,t[0],t[2],10-e.fillets.count(-1),
                int(e.last_plate>=0),e.last_complete,e.lead,e.cuts_refill,t[5],e.last_wrap,
                e.wrong-b.wrong,e.cuts_before)
        todo.clear()
    for i,((pos,row),options) in enumerate(zip(roots,plans)):
        for d,future in enumerate(futures(row,test)):
            for m,(a,mode) in enumerate(options):
                p=pos.fork(future)
                t=[0,0,0,0,0,int(a!=row['original'])]
                apply_move(p,a,t)
                paths[i,m,d,0]=a
                todo.append((p,t,i,m,d,mode))
                steps+=1
                if len(todo)>=size:flush()
    if todo:flush()
    return result,paths,steps


def ranking(y):
    delta=y[:,:,0].astype(float)-y[0,:,0]
    return delta.mean(1)-.5*delta.std(1,ddof=1)/np.sqrt(delta.shape[1])


def extend(opts,base):
    # Keep the incumbent and the strongest competing first move. Both can branch again.
    alt=1+int(np.argmax(ranking(base)[1:len(opts)])) if len(opts)>1 else 0
    first=list(dict.fromkeys((opts[0],opts[alt])))
    plans=[(a,0) for a in opts]+[(opts[0],4)]
    for a in first:
        plans.extend((a,m) for m in (1,2,3,5,6))
    assert len(plans)<=LIMIT
    return plans


def pick(opts,values,n):
    gain=ranking(values[:n])
    return [0,int(gain[:len(opts)].argmax()),int(gain.argmax()),len(opts)]


def run_part(job):
    part,items=job
    path=OUT/'parts'/f'{part:03}.npz'
    meta=path.with_suffix('.json')
    key=hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()
    if meta.exists():
        info=read(meta)
        assert info['inputs']==key and info['protocol']==sha(OUT/'protocol.json') and info['sha']==sha(path)
        return info
    start=time.monotonic()
    roots=sorted([root(row) for row in items],key=lambda r:r[1]['frame'])
    simple=[[(a,0) for a in row['options']] for _,row in roots]
    y,paths,steps=rollout(roots,simple)
    plans=[extend(row['options'],y[i]) for i,(_,row) in enumerate(roots)]
    more=[v[len(s):] for s,v in zip(simple,plans)]
    z,follow,extra=rollout(roots,more)
    steps+=extra
    picks=[]
    tests=[]
    codes=np.full((len(roots),LIMIT,2),-1,np.int16)
    for i,(_,row) in enumerate(roots):
        k,n=len(simple[i]),len(plans[i])
        y[i,k:n]=z[i,:n-k]
        paths[i,k:n]=follow[i,:n-k]
        codes[i,:n]=plans[i]
        chosen=pick(row['options'],y[i],n)
        picks.append(chosen)
        tests.append(list(dict.fromkeys(plans[i][j] for j in chosen)))
    held,trace,extra=rollout(roots,tests,True)
    steps+=extra
    indexes=np.array([[t.index(plans[i][j]) for j in js] for i,(t,js) in enumerate(zip(tests,picks))])
    rows=np.arange(len(roots))[:,None]
    fields={k:np.stack([r[k] for _,r in roots]) for k in roots[0][1] if k!='options'}
    atomic_npz(path,**fields,codes=codes,selected=np.array(picks),screen=y,paths=paths,
               held=held[rows,indexes],trace=trace[rows,indexes])
    info=dict(inputs=key,sha=sha(path),protocol=sha(OUT/'protocol.json'),part=part,roots=len(items),
              screen=sum(map(len,plans))*SCREEN,held=sum(map(len,tests))*TEST,
              decisions=steps,seconds=time.monotonic()-start)
    write(meta,info)
    return info


def schedule():
    src=read(OUT/'sample.json')
    items=src['rows']+read(OUT/'extra.json')
    assert len(set(r['seed'] for r in items))==len(items)
    items.sort(key=lambda r:(r['group'],r['idx']))
    np.random.default_rng(SALT).shuffle(items)
    freeze(OUT/'protocol.json',dict(salt=SALT,model=src['model'],screen=SCREEN,test=TEST,
        depth=DEPTH,metrics=list(COLS),arms=list(ARMS),part=PART,roots=len(items),
        sample=sha(OUT/'sample.json'),extra=sha(OUT/'extra.json'),algorithm=sha(Path(__file__)),
        rule='mean paired score gain minus 0.5 standard errors, ties prefer simpler plan',
        validation='Common future draws within a root, disjoint between search and test.'))
    return [(i//PART,items[i:i+PART]) for i in range(0,len(items),PART)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    jobs=schedule()
    if args.pilot: jobs=jobs[:3]
    totals=dict(roots=0,screen=0,held=0,decisions=0)
    t=time.monotonic()
    with ProcessPoolExecutor(min(args.workers,len(jobs)),mp_context=mp.get_context('spawn'),initializer=init) as pool:
        for i,f in enumerate(as_completed([pool.submit(run_part,j) for j in jobs]),1):
            m=f.result()
            for k in totals:totals[k]+=m[k]
            info=dict(**totals,elapsed=time.monotonic()-t,parts=i,target=len(jobs))
            write(OUT/('pilot.json' if args.pilot else 'progress.json'),info)
            print(i,len(jobs),totals['roots'],totals['screen']+totals['held'],round(info['elapsed'],1),flush=True)


if __name__=='__main__':
    main()
