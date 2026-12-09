"""Summarize matched held-out draws. Each group has one root per distinct game."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from phase1_replay import read, sha, write
from phase3_sample import OUT

GROUPS=['wait','nori','rice','loop_full','loop_empty','last_early','last_late','last_control',
        'late_bonus','tail','gap','random']


def load(preview=False):
    spec=read(OUT/'protocol.json')
    for key in ('sample','extra'):
        assert sha(OUT/(key+'.json'))==spec[key]
    assert spec['algorithm']==sha(Path(__file__).with_name('phase3_search.py'))
    expected={x['seed']:x for x in read(OUT/'sample.json')['rows']+read(OUT/'extra.json')}
    blocks=[]
    counts=Counter()
    for path in sorted((OUT/'parts').glob('*.json')):
        info=read(path)
        assert info['protocol']==sha(OUT/'protocol.json') and info['sha']==sha(path.with_suffix('.npz'))
        with np.load(path.with_suffix('.npz')) as db:
            block={k:db[k] for k in db.files if k not in ('state','x','logits','ids','paths')}
            assert np.array_equal(db['ids'][np.arange(len(db['seed'])),db['logits'].argmax(1)],db['original'])
            assert np.array_equal(db['paths'][:,:,:,0],np.broadcast_to(db['codes'][:,:,None,0],
                                                                   db['paths'].shape[:3]))
        block['part']=np.repeat(info['part'],info['roots'])
        block['offset']=np.arange(info['roots'])
        blocks.append(block)
        for k in ['roots','screen','held','decisions']:counts[k]+=info[k]
    d={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    count=counts['roots']
    assert len(set(d['seed']))==len(d['seed'])==count
    assert preview or count==spec['roots']==len(expected)
    for i,seed in enumerate(d['seed']):
        assert all(d[k][i]==v for k,v in expected[seed].items())
    rid=np.arange(count)[:,None]
    active=d['codes'][:,:,0]>=0
    assert int(active.sum())*spec['screen']==counts['screen']
    assert sum(len(set(row)) for row in d['selected'])*spec['test']==counts['held']
    assert np.all(d['held']>=0) and np.all(d['screen'][active]>=0)
    assert np.all(d['held'][:,:,:,16]==0) and np.all(d['screen'][active][:,:,16]==0)
    assert np.all(d['trace'][:,:,:,0]==d['codes'][rid,d['selected'],0][:,:,None])
    assert np.all(d['selected'][:,0]==0)
    assert np.all(d['held'][:,0,:,14]==0) and np.all(d['held'][:,1,:,14]<=1)
    assert np.all(d['held'][:,:,:,11]<=d['held'][:,:,:,10])
    assert np.all((d['held'][:,:,:,12]==0)|(d['held'][:,:,:,11]==1))
    assert np.all(d['held'][:,:,:,3:7].sum(3)<=10800-d['frame'][:,None,None])
    for i,choices in enumerate(d['selected']):
        for a,c in enumerate(choices):
            b=list(choices).index(c)
            assert np.array_equal(d['held'][i,a],d['held'][i,b])
    counts['parts']=len(blocks)
    counts['branches']=counts['held']+counts['screen']
    return d,spec,dict(counts)


def compare(x):
    rng=np.random.default_rng(5830195)
    means=np.concatenate([x[rng.integers(len(x),size=(500,len(x)))].mean(1) for _ in range(40)])
    alpha=.025/len(GROUPS)
    return dict(mean=float(x.mean()),ci=np.quantile(means,[.025,.975]).tolist(),
                family_ci=np.quantile(means,[alpha,1-alpha]).tolist(),
                median=float(np.median(x)),better=int((x>1e-7).sum()),
                equal=int((np.abs(x)<1e-7).sum()),worse=int((x< -1e-7).sum()))


def summarize(d,spec,idx):
    z=d['held'][idx]
    sel=d['selected'][idx]
    m=z.mean(2)
    score=m[:,:,0]
    modes=d['codes'][idx,sel[:,2],1]
    def metrics(a):
        cols=dict(zip(spec['metrics'],m[:,a].mean(0).tolist()))
        for key in ('wait','empty','rice','nori','lead'):
            cols[key+'_s']=cols.pop(key)/60
        cols['idle_s']=sum(cols[k+'_s'] for k in ('wait','empty','rice','nori'))
        cols['multiple_changes']=float((z[:,a,:,14]>=2).mean())
        return cols
    out=dict(n=len(idx),previous=int(d['previous'][idx].sum()),
             one=compare(score[:,1]-score[:,0]),multi=compare(score[:,2]-score[:,0]),
             last=compare(score[:,3]-score[:,0]),over_one=compare(score[:,2]-score[:,1]),
             over_last=compare(score[:,2]-score[:,3]),
             arms={name:metrics(a) for a,name in enumerate(spec['arms'])},
             modes=dict(Counter(map(str,modes))),changed=int((sel[:,2]!=sel[:,1]).sum()),
             first_changed=int((d['trace'][idx,2,0,0]!=d['original'][idx]).sum()),
             multi_changed=int((z[:,2,:,14]>=2).any(1).sum()))
    return out


def analyze(d,spec,counts,preview=False):
    s=dict(counts=counts,protocol=sha(OUT/'protocol.json'),groups={},sensitivity={})
    for g in GROUPS:
        idx=np.flatnonzero(d['group']==g)
        if not len(idx):continue
        t=s['groups'][g]=summarize(d,spec,idx)
        print(g,t['n'],*[round(t[k]['mean'],2) for k in ('one','multi','over_one','last')],
              np.round(t['over_one']['ci'],2),t['changed'],flush=True)
        if g in ('loop_full','nori'):
            keep=idx[d['seed'][idx]!=97049428] if g=='loop_full' else idx[~d['previous'][idx]]
            if len(keep):s['sensitivity'][g]=summarize(d,spec,keep)
    items=[]
    for i in range(len(d['seed'])):
        sel=d['selected'][i]
        values=d['held'][i,:,:,0]
        delta=values-values[0]
        screened=d['screen'][i,sel,:,0].mean(1)
        mode=int(d['codes'][i,sel[2],1])
        item=dict(group=str(d['group'][i]),mode=mode,**{k:int(d[k][i]) for k in
            ('seed','idx','event','frame','part','offset','rice_left')},
            screen=(screened-screened[0]).tolist(),gain=delta.mean(1).tolist(),
            selected=sel.tolist(),scores=values.tolist(),trace=d['trace'][i].tolist(),
            changes=d['held'][i,2,:,14].tolist())
        items.append(item)
    # Explicitly mark cases where the plan beats both comparators in both samples.
    good=[r for r in items if all(v[2]>=20 and v[2]-v[1]>=10 for v in (r['screen'],r['gain']))
          and max(r['changes'])>=2]
    stable=[r for r in items if all(v[2]>=20 for v in (r['screen'],r['gain']))]
    s['candidates']=dict(strict=len(good),stable=len(stable),by_group=dict(Counter(r['group'] for r in good)))
    if not preview:
        run=read(OUT/'progress.json')
        assert all(run[k]==counts[k] for k in ('parts','roots','screen','held','decisions'))
        s['run']=run
        s['pilot']=read(OUT/'pilot.json') if (OUT/'pilot.json').exists() else None
        if (OUT/'timing.json').is_file():s['timing']=read(OUT/'timing.json')
        write(OUT/'result.json',s)
        write(OUT/'candidates.json',dict(rule='Retrospective. Do not reuse for final evaluation.',
            stable_seeds=[r['seed'] for r in stable],strict=[{k:v for k,v in r.items() if k!='trace'} for r in good]))
    template=Path(__file__).with_name('phase3_view.html')
    if template.is_file():
        data=json.dumps(dict(s=s,rows=items),ensure_ascii=False,separators=(',',':'),allow_nan=False)
        (OUT/('preview.html' if preview else 'report.html')).write_text(
            template.read_text(encoding='utf8').replace('/*PHASE3*/null',data),encoding='utf8')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--preview',action='store_true')
    args=cli.parse_args()
    analyze(*load(args.preview),preview=args.preview)
