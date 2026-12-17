"""Inspect candidate coverage and adoption of search improvements on excluded episode seeds."""
import numpy as np
import torch
from offline_eval import read
from offline_model import load_direct
from offline_preferences import STAGES,BASELINE,OUT,ROOT,SOURCE
from search_core import publish


def main():
    torch.set_num_threads(1)
    model=ROOT/read(OUT/'selection.json')['winner']['model']
    base=load_direct(BASELINE,'cuda');student=load_direct(model,'cuda')
    report={}
    for group in STAGES:
        total=legal_count=tested=both=strong=picked=changed=changes_with_labels=0
        gains=[];seeds=[]
        for marker in sorted((SOURCE/group).glob('shard-*.json')):
            file=marker.with_suffix('.npz')
            with np.load(file) as data, np.load(OUT/'features'/group/file.name) as extra:
                ix=np.flatnonzero(data['seeds']%13==0)
                if len(ix)==0:continue
                inputs=[torch.as_tensor(v[ix],device='cuda') for v in (data['state'],extra['x'].astype('f'),data['ids'])]
                with torch.inference_mode():
                    a=base(*inputs)[0].argmax(1).cpu().numpy()
                    b=student(*inputs)[0].argmax(1).cpu().numpy()
                options=data['options'][ix];q=data['returns'][ix];ids=data['ids'][ix]
                mask=options>=0;total+=len(ix);legal_count+=int((ids>=0).sum());tested+=int(mask.sum())
                a_seen=(options==a[:,None]).any(1);b_seen=(options==b[:,None]).any(1)
                c=a_seen&b_seen;both+=int(c.sum());changed+=int((a!=b).sum());changes_with_labels+=int(((a!=b)&c).sum())
                row=np.arange(len(ix));ai=(options==a[:,None]).argmax(1);bi=(options==b[:,None]).argmax(1)
                qmean=np.nan_to_num(q).mean(2);l,r=np.array_split(np.nan_to_num(q),2,2)
                best=np.where(mask,qmean,-np.inf).argmax(1)
                difference=q[row,best]-q[row,ai]
                firm=a_seen&(best!=ai)&(difference.mean(1)-1.5*difference.std(1,ddof=1)/np.sqrt(q.shape[2])>15)
                firm&=((l[row,best]-l[row,ai]).mean(1)>0)&((r[row,best]-r[row,ai]).mean(1)>0)
                strong+=int(firm.sum());picked+=int((firm&b_seen&(bi==best)).sum())
                gains.extend((qmean[row,bi]-qmean[row,ai])[c]);seeds.extend(data['seeds'][ix][c])
        keys,idx=np.unique(seeds,return_inverse=True)
        sums=np.bincount(idx,weights=gains);counts=np.bincount(idx)
        rng=np.random.default_rng(91377);ratios=[]
        for _ in range(100):
            choices=rng.integers(len(keys),size=(100,len(keys)))
            ratios.extend(sums[choices].sum(1)/counts[choices].sum(1))
        report[group]=dict(roots=total,mean_legal=legal_count/total,mean_compared=tested/total,both_scored=both,
             changed=changed,changed_and_scored=changes_with_labels,strong_alternative=strong,chose_strong=picked,
             mean_gain_recorded=float(np.mean(gains)),episode_cluster_ci=np.quantile(ratios,[.025,.975]).tolist())
    publish(OUT/'heldout-action-coverage.json',report)
    print(report['trajectory4'])


if __name__=='__main__':main()
