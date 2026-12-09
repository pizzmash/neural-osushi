"""Independent-draw assessment of score and time costs. These are local effects."""
import argparse
from collections import Counter
import numpy as np

from phase1_replay import OUT as SOURCE, read, sha, write


OUT=SOURCE.parent/'phase2'
GROUPS=['random','wait','nori','rice','loop_empty','loop_full']
MODES=['A','B','C']


def load(preview=False):
    protocol=read(OUT/'protocol.json')
    sig=sha(OUT/'protocol.json')
    assert sha(SOURCE.parent/'paired/candidate.pt')==protocol['model']
    sample=read(OUT/'sample.json')
    assert sample['protocol']==sig
    expected=Counter((x['seed'],x['group'],x['event'],lag) for x in sample['groups']
                     for lag in ((0,) if x['group']=='random' else (0,4,10)) if x['event']>=lag)
    blocks=[]
    counts=Counter()
    for path in sorted((OUT/'parts').glob('*.json')):
        meta=read(path)
        src=path.with_suffix('.npz')
        assert meta['protocol']==sig and meta['sha256']==sha(src)
        with np.load(src) as f:
            block={k:f[k] for k in f.files if k not in ('state','x')}
        assert len(block['seed'])==meta['roots']
        block['part']=np.repeat(meta['part'],len(block['seed']))
        block['row']=np.arange(len(block['seed']))
        blocks.append(block)
        for k in ('roots','decisions','branches'):counts[k]+=meta[k]
    d={k:np.concatenate([v[k] for v in blocks]) for k in blocks[0]}
    actual=Counter(zip(d['seed'],d['group'],d['event'],d['lag']))
    assert not actual-expected and (preview or expected==actual)
    assert np.all(d['event']-d['lag']==d['idx'])
    r=d['outcomes']
    valid=d['options']>=0
    assert np.array_equal(d['original'],d['options'][:,0])
    assert np.all((r[:,:,:,0]>=0)==valid[:,:,None]) and np.all(r[valid]>=0)
    assert all(set(opts[opts>=0]).issubset(ids) and len(set(opts[opts>=0]))==int((opts>=0).sum())
               for opts,ids in zip(d['options'],d['ids']))
    assert np.all(r[valid][:,:,10]==0)
    assert valid.sum()*protocol['draws']==counts['branches']
    assert r.shape[2:]==(protocol['draws'],len(protocol['metrics']))
    assert np.all((r[:,:,:,2]+r[:,:,:,4]+r[:,:,:,5]+r[:,:,:,6])<=(10800-d['frame'][:,None,None]))
    counts['policy_mismatch']=int(np.sum(d['original']!=d['ids'][np.arange(len(r)),d['logits'].argmax(1)]))
    counts['episodes']=len(np.unique(d['seed']))
    counts['parts']=len(blocks)
    return d,protocol,dict(counts)


def outcomes(d,spec):
    y=d['outcomes'].astype(float)
    m={name:y[:,:,:,i] for i,name in enumerate(spec['metrics'])}
    m['idle_s']=sum(m[k+'_frames'] for k in ('wait','empty','rice','nori'))/60
    m['active_loss_s']=(m['wait_frames']+m['empty_frames'])/60
    n=spec['selection_draws']
    values={k:a[:,:,:n].mean(2) for k,a in m.items()}
    score=values['score']
    objectives={'A':score,'B':score-values['wait_actions']-2*values['empty_count'],
                'C':score-4*values['idle_s']}
    valid=d['options']>=0
    picks={k:np.where(valid,v,-np.inf).argmax(1) for k,v in objectives.items()}
    counter=np.arange(len(score))
    checks={k:a[:,:,n:] for k,a in m.items()}
    effects={}
    for label,choice in picks.items():
        diffs={k:(a[counter,choice]-a[:,0]).mean(1) for k,a in checks.items()}
        diffs['selected']=d['options'][counter,choice]
        diffs['selection_gain']=score[counter,choice]-score[:,0]
        diffs['changed']=choice!=0
        diffs['versus_A']=choice!=picks['A']
        effects[label]=diffs
    return effects


def interval(x):
    x=np.asarray(x,dtype=float)
    if len(x)==0:return None
    if x.min()==x.max():return [float(x[0])]*2
    rng=np.random.default_rng(723877)
    return np.quantile(np.concatenate([
        x[rng.integers(len(x),size=(100,len(x)))].mean(1) for _ in range(50)]),[.025,.975]).tolist()


def summary(mask,effects):
    out={'n':int(mask.sum())}
    for arm in MODES:
        v=effects[arm]
        delta=v['score'][mask]
        versus=delta-effects['A']['score'][mask]
        out[arm]=dict(score=float(delta.mean()),ci=interval(delta),
            changed=int(v['changed'][mask].sum()),different=int(v['versus_A'][mask].sum()),
            wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()),
            vs_A=float(versus.mean()),vs_A_ci=interval(versus),
            **{k:float(v[k][mask].mean()) for k in ('selection_gain','idle_s','active_loss_s',
                  'wait_actions','empty_count','delivered','bonus','remaining_slices')},
            **{k+'_s':float(v[k+'_frames'][mask].mean()/60) for k in ('wait','empty','rice','nori')})
        ref=effects['A']
        on_change=mask&v['versus_A']
        if on_change.any():
            diff=v['score'][on_change]-ref['score'][on_change]
            out[arm]['disputed']=dict(n=len(diff),mean=float(diff.mean()),ci=interval(diff),
                wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()),
                time_vs_A=float((v['idle_s'][on_change]-ref['idle_s'][on_change]).mean()),
                prepped_vs_A=float((v['remaining_slices'][on_change]-ref['remaining_slices'][on_change]).mean()),
                tied_at_selection=int(np.isclose(v['selection_gain'][on_change],ref['selection_gain'][on_change]).sum()))
    return out


def result(d,spec,counts,preview=False):
    effects=outcomes(d,spec)
    report=dict(protocol=sha(OUT/'protocol.json'),counts=counts,groups={},sensitivity={},paired_lags={},
                purpose='Effects of one intervention only, measured on unused draws. No retraining or model selection.')
    for group in GROUPS:
        buckets=report['groups'][group]={}
        for lag in [0,4,10]:
            mask=(d['group']==group)&(d['lag']==lag)
            if not mask.any():continue
            assert len(np.unique(d['seed'][mask]))==int(mask.sum())
            row=buckets[str(lag)]=summary(mask,effects)
            row['prior_cases']=int(d['previous'][mask].sum())
            row['one_choice']=int(((d['options'][:,1]<0)&mask).sum())
            if group=='loop_full':
                clean=mask&~d['previous']
                if clean.any():report['sensitivity']['new_only_'+str(lag)]=summary(clean,effects)
                clean=mask&(d['seed']!=97049428)
                if clean.any():report['sensitivity']['without_97049428_'+str(lag)]=summary(clean,effects)
        if len(buckets)==3:
            arrays=[np.flatnonzero((d['group']==group)&(d['lag']==lag)) for lag in [0,4,10]]
            arrays=[idx[np.argsort(d['seed'][idx])] for idx in arrays]
            assert all(np.array_equal(d['seed'][a],d['seed'][arrays[0]]) for a in arrays)
            test=effects['A']['score']
            pairs=report['paired_lags'][group]={}
            for lag,idx in zip((4,10),arrays[1:]):
                diff=test[idx]-test[arrays[0]]
                pairs[str(lag)]=dict(earlier_minus_event=float(diff.mean()),ci=interval(diff))
    controls=d['group']=='random'
    for name,mask in [('early',d['frame']<9300),('last25',d['frame']>=9300),
                      ('first_half_gain_20',effects['A']['selection_gain']>=20),
                      ('board',d['original']>=32),('menu',d['original']<32)]:
        if (controls&mask).any():report['sensitivity']['random_'+name]=summary(controls&mask,effects)
    # Split the last 30k source seeds from the earlier discovery subset. No model fitting.
    report['later_seeds']={}
    for group in GROUPS:
        mask=(d['group']==group)&(d['lag']==0)&(d['seed']>=97070000)
        if mask.any():report['later_seeds'][group]=summary(mask,effects)
    if not preview:
        report['run']=read(OUT/'progress.json')
        assert all(report['run'][k]==counts[k] for k in ('parts','roots','branches','decisions'))
    return report,effects


def emit(d,effects,report,preview=False):
    items=[]
    for i in range(len(d['seed'])):
        item={k:int(d[k][i]) for k in ('seed','idx','event','lag','part','row','frame','original')}
        item['group']=str(d['group'][i])
        item['previous']=bool(d['previous'][i])
        item['actions']=d['options'][i][d['options'][i]>=0].tolist()
        for arm,v in effects.items():
            item[arm]=dict(action=int(v['selected'][i]),selection=float(v['selection_gain'][i]),
                           gain=float(v['score'][i]),idle=float(v['idle_s'][i]),
                           unused=float(v['remaining_slices'][i]))
        items.append(item)
    # The second half is used here only to tag potential training examples AFTER the analysis.
    # These positions and draws must not serve as an independent post-training test.
    stable=[p for p in items if min(p['A']['selection'],p['A']['gain'])>=20]
    stable.sort(key=lambda p:-min(p['A']['selection'],p['A']['gain']))
    report['training_candidates']=dict(n=len(stable),unique_seeds=len({v['seed'] for v in stable}),
                                     groups=dict(Counter(p['group'] for p in stable)))
    if not preview:
        write(OUT/'decisions.json',items)
        write(OUT/'candidates.json',dict(rule='A gain >=20 points in both halves. Exploratory only. Preserve seed groups.',items=stable))
        write(OUT/'result.json',report)
    return items


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    d,protocol,counts=load(args.preview)
    report,effects=result(d,protocol,counts,args.preview)
    print(counts)
    for group,buckets in report['groups'].items():
        print(group,[(k,v['n'],*[round(v[a]['score'],2) for a in MODES]) for k,v in buckets.items()])
    items=emit(d,effects,report,args.preview)
    from pathlib import Path
    import json
    template=Path(__file__).with_name('phase2_view.html')
    if template.is_file() and all('0' in g for g in report['groups'].values()):
        target=OUT/('preview.html' if args.preview else 'report.html')
        payload=json.dumps(dict(results=report,rows=items),separators=(',',':'),allow_nan=False)
        target.write_text(template.read_text(encoding='utf8').replace('/*P2*/null',payload),encoding='utf8')
