"""Audit recorded policy actions without changing the environment, model or future draws."""
import argparse
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from planning_env import PlanningEnv, END_FRAME, HZ, RICE, NORI

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/expanded-strategy/phase1'
PARAMS = json.loads((ROOT/'results/planning-parameters.json').read_text())


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(path)


class Monitor(PlanningEnv):
    def __init__(self,seed):
        super().__init__(parameters=PARAMS,trim_decisions=True)
        self.reset(seed)
        self.rice = self.nori = self.slices = self.service = self.no_rice_cuts = 0
        self.placed = []
        self.bonus = []

    def record(self,kind,item):
        if kind=='placed':
            self.placed.append(self.frame)
        elif kind=='points' and item==100:
            self.bonus.append(self.frame)
        elif kind=='cut':
            self.slices+=1
            self.no_rice_cuts+=int(self.stock[RICE]==0)

    def _stage_for_rice(self):
        start=self.frame
        super()._stage_for_rice()
        self.rice+=self.frame-start

    def _wait_for_stock(self,resource):
        start=self.frame
        ok=super()._wait_for_stock(resource)
        if resource==NORI:
            self.nori+=self.frame-start
        else:
            assert resource==RICE
            self.rice+=self.frame-start
        return ok

    def _serve(self,fish,plate):
        start=self.frame
        super()._serve(fish,plate)
        self.service+=self.frame-start


def profile(job,detail=False):
    seed,actions=job
    e=Monitor(seed)
    trace=[]
    run=longest=idle=free_prep=full_wait=ready_wait=0
    repeated=empty_run=empty_max=empty_time=longest_time=0
    last_empty=-3
    last_frame=1
    wait_start=loop_start=longest_at=loop_at=first_no_rice=first_no_nori=-1
    late_start=late_option=-1
    no_rice_max=no_nori_max=0
    for i,a in enumerate(actions):
        f=e.frame
        before=(e.deliveries,e.slices)
        rice,nori=e.rice,e.nori
        empty=a==32 and e.first_cut_ticks is not None and not e.visit_trim
        options=e.actions() if detail or a==31 or f>=END_FRAME-10*HZ else ()
        if f>=END_FRAME-10*HZ and late_start<0:
            late_start=i
        if a==31:
            can_prep=any(28<=k<31 for k in options)
            full=-1 not in e.fillets
            can_serve=e.stock[RICE]>0 and not e.refilling[RICE] and any(
                k<28 and (k//4>=3 or k//4 in e.fillets) and
                (k//4 not in (3,4) or (e.stock[NORI] and not e.refilling[NORI])) for k in options)
        if late_option<0 and f>=END_FRAME-10*HZ and e.board<0 and e.stock[RICE] and not e.refilling[RICE]:
            # This identifies an inventory-ready alternative, not necessarily a better action.
            if not (a<28 and len(e.given[a%4])==2):
                if any(k<28 and len(e.given[k%4])==2 and (k//4>=3 or k//4 in e.fillets)
                       and (k//4 not in (3,4) or e.stock[NORI] and not e.refilling[NORI]) for k in options):
                    late_option=i
        if detail:
            info=dict(i=i,frame=f,action=a,points=e.points,board=e.board,intent=e.intent,
                      cuts=e.visit_cuts if e.board>=0 else 0,stock=list(e.stock),tray=list(e.fillets),
                      choices=options,orders=[list(t) if t else [] for t in e.orders],
                      given=[list(t) for t in e.given],return_without_cut=empty,
                      on_first_trim=bool(e.first_cut_ticks is not None and e.visit_trim),
                      refill_remaining=[max(0,(t or 0)-f) for t in e.usable_frame])
        e.step(a)
        dt=e.frame-f
        if e.rice-rice>no_rice_max:
            no_rice_max=e.rice-rice
            first_no_rice=i
        if e.nori-nori>no_nori_max:
            no_nori_max=e.nori-nori
            first_no_nori=i
        if a==31:
            if not run:
                wait_start=i
            run+=dt
            idle+=dt
            if can_prep: free_prep+=dt
            if full: full_wait+=dt
            if can_serve: ready_wait+=dt
            if run>longest:
                longest,longest_at=run,wait_start
        else:
            run=0
        if empty:
            repeated+=1
            # A consecutive pair is a board entry followed immediately by an empty exit.
            if i!=last_empty+2:
                empty_run=0
                loop_start=i-1
                empty_time=0
            empty_run+=1
            last_empty=i
            empty_time+=e.frame-last_frame
            if (empty_run,empty_time)>(empty_max,longest_time):
                empty_max,longest_time,loop_at=empty_run,empty_time,loop_start
        last_frame=f
        if detail:
            trace.append(dict(**info,duration=dt,rice_wait=e.rice-rice,nori_wait=e.nori-nori,
                              delivered=e.deliveries-before[0],sliced=e.slices-before[1],after=e.points))
    assert e.frame==END_FRAME and len(e.placed)==e.deliveries and e.service>=e.rice+e.nori
    pending=[p for _,_,_,kind,p in e._queue if kind=='points']
    gaps=[1,*e.placed,END_FRAME]
    result=dict(seed=seed,score=e.points,delivered=e.deliveries,wrong=e.wrong,idle_frames=idle,
                longest_wait=longest,wait_at=longest_at,prep_possible=free_prep,full_wait=full_wait,
                ready_wait=ready_wait,repeated=repeated,consecutive=empty_max,loop_frames=longest_time,
                loop_at=loop_at,rice_frames=e.rice,nori_frames=e.nori,rice_at=first_no_rice,
                nori_at=first_no_nori,rice_max=no_rice_max,nori_max=no_nori_max,
                slices=e.slices,no_rice_cuts=e.no_rice_cuts,service_frames=e.service-e.rice-e.nori,
                prep_frames=END_FRAME-1-e.service-idle,unpaid_serve=pending.count(70),
                unpaid_bonus=pending.count(100),late_at=late_start,late_option=late_option,
                late_bonus=sum(f>=END_FRAME-10*HZ for f in e.bonus),bonuses=len(e.bonus),
                delivery_gap=max(b-a for a,b in zip(gaps,gaps[1:])),decisions=len(actions))
    return (result,trace) if detail else result


def part(src, workers, protocol):
    path=OUT/'profiles'/src.name
    meta=read(src.with_suffix('.json'))
    assert meta['model']==protocol['model'] and meta['sha256']==sha(src)
    if path.with_suffix('.json').exists():
        info=read(path.with_suffix('.json'))
        assert info['source']==meta['sha256'] and info['sha256']==sha(path)
        return info
    t=time.monotonic()
    with np.load(src) as f:
        seeds,metrics,ptr,moves=f['seed'],f['metrics'],f['ptr'],f['actions'].tobytes()
        orig=dict(zip(f['names'],metrics.T))
    jobs=[(int(s),moves[l:r]) for s,l,r in zip(seeds,ptr,ptr[1:])]
    rows=workers.map(profile,jobs,chunksize=40)
    fields={k:np.asarray([r[k] for r in rows],dtype=np.int32) for k in rows[0]}
    for name in ['score','delivered','wrong']:
        assert np.array_equal(orig[name],fields[name])
    assert np.array_equal(seeds,fields['seed'])
    assert np.array_equal(orig['reentry_returns'],fields['repeated'])
    assert np.array_equal(orig['bonus_points'],100*fields['bonuses'])
    assert np.allclose(orig['wait_s']*HZ,fields['idle_frames'])
    assert np.all((fields['longest_wait']>=2*HZ)==(orig['long_waits']>0))
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**fields)
    tmp.replace(path)
    info=dict(source=meta['sha256'],sha256=sha(path),games=len(jobs),seconds=time.monotonic()-t)
    write(path.with_suffix('.json'),info)
    return info


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--follow',action='store_true')
    args=cli.parse_args()
    protocol=read(OUT/'protocol.json')
    first=protocol['first']
    with mp.get_context('fork').Pool(args.workers) as workers:
        for seed in range(first,first+protocol['count'],protocol['part']):
            src=OUT/'games'/f'{seed}.npz'
            until=time.monotonic()+100
            while not src.with_suffix('.json').exists():
                if not args.follow: return
                if time.monotonic()>until: raise TimeoutError(f'No completed input for {seed}')
                time.sleep(3)
            info=part(src,workers,protocol)
            print(seed,round(info['seconds'],2),flush=True)


if __name__=='__main__':
    main()
