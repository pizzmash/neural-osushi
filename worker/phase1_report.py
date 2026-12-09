"""Summarize the frozen cohort, produce a searchable report and export replay locations."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from phase1_replay import OUT, read, write, sha, profile


def checked(path):
    meta=read(path.with_suffix('.json'))
    assert sha(path)==meta['sha256']
    with np.load(path) as f:
        return dict(f)


def data(spec,n):
    first=spec['first']
    combined=[]
    for seed in range(first,first+n,spec['part']):
        f=f'{seed}.npz'
        block=checked(OUT/'profiles'/f)
        games=checked(OUT/'games'/f)
        assert np.array_equal(games['seed'],block['seed'])
        assert read((OUT/'games'/f).with_suffix('.json'))['model']==spec['model']
        for k,v in zip(games['names'],games['metrics'].T):
            if k not in block: block[k]=v
        checks=checked(OUT/'checks'/f)
        sub=checks.pop('seed')-seed
        assert np.array_equal(sub,np.flatnonzero((block['longest_wait']>=120)|
                              (block['consecutive']>=3)|(block['late_option']>=0)))
        for k,v in checks.items():
            column=block[k]=np.full(spec['part'],0 if k in ('gain','tested') else -1,np.int32)
            column[sub]=v
        combined.append(block)
    d={k:np.concatenate([b[k] for b in combined]) for k in combined[0]}
    assert np.array_equal(d['seed'],np.arange(first,first+n))
    assert np.array_equal(d['score'],70*(d['delivered']-d['unpaid_serve'])+100*d['bonuses']-60*d['wrong'])
    assert np.all(d['prep_frames']+d['service_frames']+d['rice_frames']+d['nori_frames']+d['idle_frames']==10799)
    d['control']=np.zeros(n,dtype=bool)
    for label in ['expanded_mc','trajectory']:
        d[label]=np.full(n,-1,dtype=int)
    for start in range(first,first+n,10000):
        c=checked(OUT/'comparisons'/f'{start}.npz')
        idx=c['seed']-first
        assert len(np.unique(idx))==len(idx) and not np.any(d['trajectory'][idx]>=0)
        for label in ['expanded_mc','trajectory']:
            d[label][idx]=c[label][:,0]
        d['control'][idx]=c['control']
    design=read(OUT/'comparisons/design.json')
    expected=np.random.default_rng(design['random_seed']).choice(spec['count'],design['random_n'],replace=False)
    assert np.array_equal(np.sort(expected[expected<n]),np.flatnonzero(d['control']))
    expected=(d['control']|(d['score']<=7340)|(d['longest_wait']>=240)|(d['consecutive']>=5)|
              (d['nori_max']>=120)|(d['rice_max']>=360))
    assert np.array_equal(d['trajectory']>=0,expected)
    d['gap']=np.maximum(d['expanded_mc'],d['trajectory'])-d['score']
    d['tail']=np.zeros(n,dtype=bool)
    d['tail'][np.lexsort((d['seed'],d['score']))[:n//100]]=True
    assert np.all(d['trajectory'][d['tail']]>=0)
    return d


def groups(d):
    tail=d['tail']
    return dict(all=d['score']>=0,bottom1=tail,inclusive=d['score']<=d['score'][tail].max(),
        rest=~tail,above8000=d['score']>=8000,wait=d['longest_wait']>=120,wait4=d['longest_wait']>=240,
        nori=d['nori_max']>=120,rice=d['rice_frames']>=360,loops=d['consecutive']>=3,
        loops5=d['consecutive']>=5,loops10=d['consecutive']>=10,repeat10=d['repeated']>=10,
        full_wait=d['full_wait']>=120,no_bonus=d['unpaid_bonus']>0,
        direct=d['gain']>0,control=d['control'],compared=d['trajectory']>=0,large_gap=d['gap']>=300)


def summarize(d,spec):
    allgroups=groups(d)
    n=len(d['seed'])
    def subset(mask):
        if not mask.any(): return dict(n=0)
        def count(test):return int((mask&test).sum())
        def avg(k,div=1):return float(d[k][mask].mean()/div)
        report=dict(n=int(mask.sum()),mean=avg('score'),delivered=avg('delivered'),bonus=avg('bonuses')*100,
                    last10_bonus=avg('late_bonus'),unpaid_bonus=count(d['unpaid_bonus']>0),
                    unpaid_serve=count(d['unpaid_serve']>0),slices=avg('slices'),
                    prep_ahead=avg('prep_beyond_open_demand'),slices_no_rice=avg('no_rice_cuts'),
                    wrong=int(d['wrong'][mask].sum()),
                    seconds={k:avg(k+'_frames',60) for k in ('idle','prep','service','rice','nori')},
                    flags={k:count(m) for k,m in allgroups.items() if k not in ('rest','inclusive','all')},
                    late_available=count(d['late_option']>=0),direct_gain=avg('gain'),
                    wait_with_prep=count(d['can_prep']==1),wait_with_ready=count(d['has_ready']==1),
                    loop_start_no_rice=count(d['starts_no_rice']==1),loop_end_no_rice=count(d['ends_no_rice']==1),
                    loop_same_fish=count(d['same_fish']==1))
        have=mask&allgroups['compared']
        if have.any():
            report['other_policies']={k:dict(mean=float(d[k][have].mean()),
                 ahead_300=int((d[k][have]-d['score'][have]>=300).sum()),
                 tied=int((d[k][have]==d['score'][have]).sum()),
                 behind_300=int((d[k][have]-d['score'][have]<=-300).sum())) for k in ('expanded_mc','trajectory')}
        return report
    scores=d['score']
    quantiles={str(p):float(np.percentile(scores,p)) for p in (1,5,25,50,75,95,99)}
    controls=allgroups['control']
    comparisons={}
    for key in ('expanded_mc','trajectory'):
        diff=scores[controls]-d[key][controls]
        rng=np.random.default_rng(7341)
        estimate=np.concatenate([rng.choice(diff,(100,len(diff))).mean(1) for _ in range(50)])
        comparisons[key]=dict(n=len(diff),delta=float(diff.mean()),ci95=np.quantile(estimate,[.025,.975]).tolist(),
                               wins=int((diff>0).sum()),losses=int((diff<0).sum()),ties=int((diff==0).sum()))
    return dict(model=spec['model'],n=n,first=spec['first'],last=spec['first']+n-1,
        decisions=int(d['decisions'].sum()),mean_ci95=(scores.mean()+np.array([-1,1])*1.96*scores.std(ddof=1)/np.sqrt(n)).tolist(),
        lowest=int(scores.min()),highest=int(scores.max()),percentiles=quantiles,
        low_seeds=d['seed'][scores==scores.min()].tolist(),high_seeds=d['seed'][scores==scores.max()].tolist(),
        histogram={str(k):int(v) for k,v in zip(*np.unique(scores,return_counts=True))},
        by_group={k:subset(m) for k,m in allgroups.items()},random_paired=comparisons,
        last_action=dict(candidates=int(d['tested'].sum()),deltas=dict(Counter(d['gain'][d['gain']>0].tolist()))))


def action_list(seed,model='candidate'):
    primary=model=='candidate'
    size=2000 if primary else 10000
    file=OUT/('games' if primary else 'comparisons')/f'{seed//size*size}.npz'
    with np.load(file) as f:
        ix=np.flatnonzero(f['seed']==seed)
        if not len(ix): return None
        i=int(ix[0])
        prefix='' if primary else model+'_'
        left,right=f[prefix+'ptr'][i:i+2]
        return f[prefix+'actions'][left:right].tobytes()


def inspect(seed):
    report={}
    for label in ['candidate','expanded_mc','trajectory']:
        actions=action_list(seed,label)
        if actions is None:continue
        stats,trace=profile((seed,actions),detail=True)
        report[label]=dict(stats=stats,trace=trace)
        if label!='candidate':
            base=report['candidate']['trace']
            i=next((a['i'] for a,b in zip(base,trace) if a['action']!=b['action']),None)
            report[label]['first_difference']=i
    return report


def priority(d):
    g=groups(d)
    # Pick one primary decision for each type, including examples without low scores.
    return [
        ('wait',g['wait'],'longest_wait','wait_at'),
        ('nori',g['nori'],'nori_max','nori_at'),
        ('rice',g['rice'],'rice_max','rice_at'),
        ('loop_with_rice',g['loops']&(d['starts_no_rice']==0),'loop_frames','loop_at'),
        ('loop_without_rice',g['loops']&(d['starts_no_rice']==1),'loop_frames','loop_at'),
        ('late',g['direct'],'gain','decision'),
        ('gap',g['large_gap'],'gap',None),
        ('tail',g['bottom1'],'gap',None),
        ('control',g['control'],'seed',None)]


def export_cases(d,out):
    batches={}
    features=['seed','score','trajectory','expanded_mc','idle_frames','rice_frames','nori_frames',
              'consecutive','gain','decision','action','frames_left','late_at','longest_wait','loop_frames']
    for key,mask,rank,where in priority(d):
        ix=np.flatnonzero(mask)
        if key=='control':
            ix=np.random.default_rng(101).permutation(ix)
        else:
            ix=ix[np.lexsort((d['seed'][ix],d['score'][ix],-d[rank][ix]))]
        batches[key]=[]
        for i in ix:
            target=int(d[where][i]) if where else None
            item=dict(zip(features,[int(d[k][i]) for k in features]))
            item['index']=target
            if item['expanded_mc']<0:item['expanded_mc']=item['trajectory']=None
            batches[key].append(item)
    info=dict(indexing='Zero-based decision index. Null selects a whole game for review. All durations in frames at 60 Hz.',
              groups_overlap=True,counts={k:len(v) for k,v in batches.items()},cases=batches)
    import gzip
    with (out/'cases.json.gz').open('wb') as f:
        f.write(gzip.compress(json.dumps(info,separators=(',',':')).encode(),mtime=0))
    write(out/'examples.json',dict(counts=info['counts'],cases={k:v[:8] for k,v in batches.items()}))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int)
    p.add_argument('--preview',type=int)
    args=p.parse_args()
    spec=read(OUT/'protocol.json')
    assert sha(OUT.parent/'paired/candidate.pt')==spec['model']
    if args.seed is not None:
        assert spec['first']<=args.seed<spec['first']+spec['count']
        write(OUT/'examples'/f'{args.seed}.json',inspect(args.seed))
        return
    n=args.preview or spec['count']
    assert 0<n<=spec['count'] and n%10000==0
    out=OUT/'preview' if args.preview else OUT
    d=data(spec,n)
    summary=summarize(d,spec)
    if not args.preview:
        run=read(OUT/'progress.json')
        assert n==run['completed'] and summary['decisions']==run['decisions']
        summary['inference']=run
    write(out/'summary.json',summary)
    export_cases(d,out)
    print('Verified games',n,'mean',summary['by_group']['all']['mean'],'range',summary['lowest'],summary['highest'])
    from phase1_view import dashboard
    dashboard(d,summary,out,inspect)


if __name__=='__main__':
    main()
