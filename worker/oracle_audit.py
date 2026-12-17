"""Replay saved decisions on fresh seeds. No network, forced orders or saved RNG."""
from collections import Counter
from hashlib import blake2s
from pathlib import Path
import argparse
import numpy as np
from phase1_replay import Monitor, END_FRAME, HZ, RICE, OUT as PH1, read, sha, write

OUT = PH1.parent/'oracle'
ARMS = ('base','blind','oracle','refined')
SUPPLEMENT = ('visible','future','best')


class Audit(Monitor):
    def __init__(self,seed):
        super().__init__(seed)
        self.initial = tuple(self.orders)
        self.opened, self.served, self.cuts, self.finished = [], [], [], []
        self.lock = self.staging = self.last_rice = self.last_complete = 0
        self.on_last = False

    def _await_input(self, first_tap=None):
        t = self.frame
        ok = super()._await_input(first_tap)
        self.lock += self.frame-t
        return ok

    def _stage_for_rice(self):
        t = self.frame
        super()._stage_for_rice()
        self.staging += self.frame-t

    def record(self,kind,item):
        super().record(kind,item)
        if kind == 'open':
            stream = blake2s(str(self.rng.getstate()).encode(),digest_size=12).hexdigest()
            self.opened.append((self.frame,item,self.orders[item],stream))
        if kind == 'cut':
            demand = sum(row[item] for row in self.counts())
            self.cuts.append((self.frame,item,self.fillets.count(item)>demand,self.stock[RICE]==0))
        if kind == 'use' and item == RICE:
            self.on_last = not self.stock[RICE]
        if kind == 'placed':
            p,f = item
            self.served.append((self.frame,p,f))
            self.last_rice += int(self.on_last)
            if len(self.given[p]) == 3:
                self.finished.append((self.frame,p))
                self.last_complete += int(self.on_last)


def replay(seed,entry):
    e = Audit(seed)
    idle = empty = empty_time = prev = trim = 0
    for a in entry['actions']:
        f = e.frame
        assert f < END_FRAME
        back = a == 32 and e.first_cut_ticks is not None
        if back and e.visit_trim:
            trim += 1
        is_empty = back and not e.visit_trim
        if is_empty:
            empty += 1
            empty_time += prev
        e.step(a)
        prev = e.frame-f
        if a == 31:
            idle += prev
        if is_empty:
            empty_time += prev
    assert e.frame == END_FRAME and e.points == entry['score'] and e.external is None
    pending = [v for _,_,_,kind,v in e._queue if kind=='points']
    paid = e.deliveries-pending.count(70)
    assert not e.wrong and 70*paid+100*len(e.bonus)==e.points
    assert len(e.finished) == len(e.bonus)+pending.count(100)
    made = [f for t,p,f in e.served]
    lead = sum(early for t,f,early,dry in e.cuts)
    m = dict(score=e.points,deliveries=e.deliveries,paid=paid,wrong=e.wrong,bonus=len(e.bonus),
             bonus_points=100*len(e.bonus),unpaid=e.deliveries-paid,pending_bonus=pending.count(100),
             waits=idle/HZ,rice=e.rice/HZ,nori=e.nori/HZ,staging=e.staging/HZ,lock=e.lock/HZ,
             empty=empty,empty_time=empty_time/HZ,trim=trim,cuts=e.slices,advance=lead,
             dry_cuts=e.no_rice_cuts,extra_dry=sum(early and dry for t,f,early,dry in e.cuts),
             leftover=sum(f>=0 for f in e.fillets),last_rice=e.last_rice,last_complete=e.last_complete,
             same_fish=sum(i==j for i,j in zip(made,made[1:])),wrap=sum(f in (3,4) for f in made),
             late_bonus=sum(t>=END_FRAME-10*HZ for t in e.bonus),
             late_serves=sum(t>=END_FRAME-10*HZ for t,p,f in e.served),
             service=(e.service-e.rice-e.nori)/HZ,prep=(END_FRAME-1-e.service-idle)/HZ,
             decisions=len(entry['actions']))
    return m,e


def compare(b,e):
    assert b.initial == e.initial
    # Align by actual draw sequence, not by plate or wall clock. Each newly
    # generated ticket consumes three draws regardless of its allowed set.
    common = list(zip(b.opened,e.opened))
    assert all(x[3] == y[3] for x,y in common)
    diff = [i for i,(x,y) in enumerate(common) if sorted(x[2])!=sorted(y[2])]
    plates = [i for i,(x,y) in enumerate(common) if x[1]!=y[1]]
    order = [i for i,(x,y) in enumerate(zip(b.finished,e.finished)) if x[1]!=y[1]]
    return dict(shared=len(common),different=len(diff),changed_slots=len(plates),
                completion_order=bool(order),first_different=diff[0]+1 if diff else None,
                example=[list(v[:3]) for v in common[diff[0]]] if diff else None)


def effect(d):
    x = np.asarray(d,dtype=float)
    r = np.random.default_rng(91267)
    means = x[r.integers(0,len(x),(10000,len(x)))].mean(1)
    return dict(n=len(x),delta=float(x.mean()),ci=np.quantile(means,[.025,.975]).tolist(),
                wins=int(sum(x>0)),losses=int(sum(x<0)),ties=int(sum(x==0)))


def describe(rows,k):
    data = [r[k] for r in rows]
    scores = np.array([m['score'] for m in data])
    return dict(n=len(rows),mean=float(scores.mean()),std=float(scores.std(ddof=1)),
                avg={f:float(np.mean([m[f] for m in data])) for f in data[0]},
                quantiles=np.quantile(scores,[0,.01,.05,.25,.5,.75,.95,.99,1]).tolist(),
                histogram=dict(sorted(Counter(m['score'] for m in data).items())),
                over8000=int((scores>=8000).sum()),over8200=int((scores>=8200).sum()),
                maximum_seeds=[r['seed'] for r in rows if r[k]['score']==scores.max()],
                minimum_seeds=[r['seed'] for r in rows if r[k]['score']==scores.min()])


def transfer(data):
    results = {}
    for key,lo,hi in [('all',0,181),('early',0,90),('middle',90,160),('late',160,181)]:
        rows = [r for r in data if lo<=r['seconds']<hi]
        if not rows: continue
        scores = np.asarray([r['scores'] for r in rows])
        results[key] = dict(n=len(rows),original=float(np.mean([r['gain'] for r in rows])),
                            first=effect((scores[:,:,1]-scores[:,:,0]).mean(1)),
                            plan=effect((scores[:,:,2]-scores[:,:,0]).mean(1)))
    return results


def report(name):
    root = OUT/name
    spec = read(root/'protocol.json')
    assert sha(PH1.parent/'phase4/candidate.pt') == spec['model']
    assert sha(Path(__file__).with_name('planning_env.py')) == spec['environment']
    assert sha(Path(__file__).with_name('oracle_search.py')) == spec['source']
    assert sha(PH1.parent.parent/'planning-parameters.json') == spec['parameters']
    arms = ARMS + (SUPPLEMENT if name=='test' else ())
    rows,parts,retests = [],[],[]
    reference = read(root/'regular.json') if name=='test' else None
    for i in range(0,spec['n'],spec['part']):
        path = root/f'part-{i:04d}.json'
        packet = read(path)
        parts.append(packet['summary'])
        if name=='test':
            check = read(root/f'transfer-{i:04d}.json')
            assert check['source']==sha(path)
            retests.extend(check['rows'])
            extra = read(root/f'finish-{i:04d}.json')
            assert extra['source']==sha(path)
        for j,r in enumerate(packet['rows']):
            assert r['seed']==spec['first']+len(rows)
            row = dict(seed=r['seed'])
            if reference is not None:
                regular = reference[len(rows)]
                row['same_moves'] = regular['actions']==r['base']['actions']
                row['reference_delta'] = regular['score']-r['base']['score']
                f = extra['rows'][j]
                assert f['seed']==r['seed']
                r.update(f)
                row['nodes'] = sum(f[a]['nodes'] for a in SUPPLEMENT)
            envs = {}
            known = {}
            for k in arms:
                identity = tuple(r[k]['actions'])
                if identity not in known:
                    known[identity] = replay(r['seed'],r[k])
                row[k],envs[k] = known[identity]
                assert row[k]['score']==r[k]['score']
            assert row['refined']['score']>=row['oracle']['score']>=row['base']['score']
            row['orders'] = compare(envs['base'],envs['refined'])
            if r['base']['actions'] != r['refined']['actions']:
                idx = next(i for i,(a,b) in enumerate(zip(r['base']['actions'],r['refined']['actions'])) if a!=b)
                state = Monitor(r['seed'])
                for a in r['base']['actions'][:idx]: state.step(a)
                row['first'] = dict(index=idx,seconds=state.frame/HZ,board=state.board,rice=state.stock[RICE],
                                    base=r['base']['actions'][idx],refined=r['refined']['actions'][idx],
                                    tray=state.fillets,orders=state.orders,given=state.given,
                                    first_cut=state.first_cut_ticks is not None,trim=state.visit_trim)
            row['gains'] = [r['stages']['oracle'][0][j]-row['base']['score'] for j in (2,3)]
            row['gain'] = row['refined']['score']-row['base']['score']
            row['paths'] = sum(map(len,r['stages'].values()))*spec['width']
            rows.append(row)
    assert len(rows)==spec['n']
    if name=='test':
        assert {r['seed'] for r in retests}=={r['seed'] for r in rows if r['gain']>0}
    metric = lambda a,b,key: effect([r[a][key]-r[b][key] for r in rows])
    contrasts = [('refined','base'),('oracle','base'),('blind','base'),('oracle','blind'),('refined','oracle')]
    if name=='test':
        contrasts.extend([('visible','base'),('future','visible'),('future','base'),('best','refined'),('best','base')])
    pairs = {a+'-'+b:metric(a,b,'score') for a,b in contrasts}
    profile = {k:metric('refined','base',k) for k in rows[0]['base']}
    profile['time_waiting'] = effect([sum(r['refined'][k]-r['base'][k] for k in ('rice','nori','waits')) for r in rows])
    orders = [r['orders'] for r in rows]
    totals = dict(changed_order=sum(x['completion_order'] for x in orders),
                  changed_ticket=sum(x['different']>0 for x in orders),
                  changed_draws=sum(x['different'] for x in orders),common_draws=sum(x['shared'] for x in orders),
                  paths=sum(r['paths'] for r in rows),states=np.sum([p['states'] for p in parts],axis=0).tolist(),
                  timings=[read(p) for p in sorted(root.glob('timing-*.json'))],
                  same_moves=sum(r.get('same_moves',False) for r in rows),
                  same_points=sum(r.get('reference_delta')==0 for r in rows))
    totals['nodes'] = sum(r.get('nodes',0) for r in rows)
    info = dict(protocol=spec,arms={k:describe(rows,k) for k in arms},pairs=pairs,profile=profile,
                totals=totals,transfer=transfer(retests),root4=effect([r['gains'][0] for r in rows]),
                root16=effect([r['gains'][1] for r in rows]))
    write(root/'audit.json',rows)
    write(root/'summary.json',info)
    print(totals,pairs,info['transfer'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name',choices=['pilot','test'])
    report(parser.parse_args().name)
