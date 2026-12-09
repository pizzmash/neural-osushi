"""Standalone learning curve, held-out game distributions and paired outcomes."""
import json
from pathlib import Path
import numpy as np
from phase4_eval import OUT,ARMS,MODEL,DEV,TEST,SELECT,cache_path,sha,read,write,interval


def native():
    path=OUT/'native.json'
    if not path.exists():return None
    rows=read(path)
    if len(rows)<16:return None
    assert len(rows)==16 and all(r['charged'] and r['audio']=='muted' for r in rows)
    ordered=[]
    for stage in ['paired','phase4']:
        group=sorted([r for r in rows if r['model']==f'../expanded-strategy/{stage}/candidate.pt'],
                     key=lambda r:r['seed'])
        assert [r['seed'] for r in group]==list(range(211700000,211700008))
        ordered.append(group)
    scores=np.array([[r['score'] for r in group] for group in ordered])
    diff=scores[1]-scores[0]
    result=dict(parent=sha(MODEL),candidate=sha(OUT/'candidate.pt'),n=8,delta=float(diff.mean()),
                ci=interval(diff),wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()),
                rows=[[r['seed'],r['score'],s['score']] for r,s in zip(*ordered)])
    for k,group in zip(['baseline','student'],ordered):
        ms=np.concatenate([r['bridge_ms'] for r in group])
        result[k]=dict(mean=float(np.mean([r['score'] for r in group])),
                       wrong=sum(r['incorrect'] for r in group),decisions=sum(r['decisions'] for r in group),
                       ms=float(ms.mean()),p95=float(np.quantile(ms,.95)))
    write(OUT/'native-summary.json',result)
    return result


def build():
    summary=read(OUT/'result.json')
    selected=read(OUT/'selection.json')
    behavior=read(OUT/'behavior.json')
    parity=read(OUT/'deployment-parity.json')
    assert sha(OUT/'candidate.pt')==summary['sha256']==selected['sha256']==behavior['model']==parity['sha256']
    assert sha(MODEL)==summary['parent']==selected['parent']
    with np.load(OUT/'behavior.npz') as f:
        rows=np.stack([f['seed'],f['score'][:,0],f['score'][:,1],f['first']],axis=1).astype(int)
        assert np.array_equal(rows[:,0],np.arange(TEST[0],sum(TEST)))
        for j,model in enumerate([MODEL,OUT/'candidate.pt']):
            with np.load(cache_path(model,TEST)) as db:
                np.testing.assert_array_equal(rows[:,1+j],db['metrics'][:,0])
    curves={k:read(OUT/k/'curve.json') for k in ARMS}
    for name,curve in curves.items():
        assert curve['complete'] and curve['best_sha']==selected['comparison'][name]['sha256']
    doc=dict(result=summary,selection=selected,behavior=behavior,curves=curves,parity=parity,native=native(),
             dev=DEV[1],select=SELECT[1],rows=rows.tolist())
    src=Path(__file__).with_name('phase4_view.html').read_text(encoding='utf8')
    html=src.replace('/*REPORT*/null',json.dumps(doc,allow_nan=False,separators=(',',':')))
    (OUT/'report.html').write_text(html,encoding='utf8')


if __name__=='__main__':build()
