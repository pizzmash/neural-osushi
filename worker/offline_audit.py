"""Separate a changed action's value from downstream changes in the learned policy."""
import numpy as np
from offline_eval import DirectInference,read
from offline_preferences import OUT,ROOT,BASELINE
from search_core import Inference,branch_matrix,collect_positions,digest,publish
from search_report import interval


def action_type(a,b):
    if max(a,b)<28:
        if a//4==b//4:return "same_fish_new_plate"
        if a%4==b%4:return "same_plate_new_fish"
        return "changed_fish_and_plate"
    if {a,b}=={32,33}:return "additional_cut_or_leave"
    if 31 in (a,b):return "wait_or_work"
    return "preparation_or_delivery"


def main():
    selected=read(OUT/'selection.json')['winner']
    path=ROOT/selected['model'];assert digest(path)==selected['sha256']
    student=DirectInference(path);reference=Inference(BASELINE)
    rows=[];total=0;branches=0
    for first in range(11200000,11200000+3072,96):
        roots=collect_positions(reference,range(first,first+96),first+748193)
        if not roots:continue
        s,a,z,_=student.observe([p for _,p,*_ in roots])
        assert np.array_equal(s,np.stack([r[2] for r in roots]))
        opts=[];changed=[]
        for j,r in enumerate(roots):
            assert np.array_equal(a[j],r[3])
            original=int(r[4].argmax());new=int(z[j].argmax())
            if original!=new:opts.append([original,new]);changed.append(r)
        total+=len(roots)
        if not changed:continue
        _,scores,_=branch_matrix(reference,changed,2,40,800,np.random.default_rng(first+3317),option_sets=opts)
        for r,ix,q in zip(changed,opts,scores):
            i,p,_,ids,*_=r;e=p.env
            old,new=map(int,ids[ix]);delta=q[1]-q[0]
            rows.append(dict(seed=first+i,remaining_s=(10800-e.frame)/60,original=old,student=new,
                category=action_type(old,new),change_points=float(delta.mean()),
                halves=[float(k.mean()) for k in np.array_split(delta,2)],stock=list(e.stock),
                orders=e.orders,given=e.given,fillets=e.fillets))
        branches+=80*len(changed)
    def summarize(rr):
        d=[x['change_points'] for x in rr]
        return dict(n=len(d),mean=float(np.mean(d)),ci=interval(d))
    cats={k:summarize([x for x in rows if x['category']==k]) for k in sorted({r['category'] for r in rows})}
    publish(OUT/'action-audit.json',dict(model=selected['sha256'],first_seed=11200000,
        games=3072,roots=total,changed=len(rows),draws=40,branches=branches,
        changes=summarize(rows) if rows else None,categories=cats,rows=rows))


if __name__=='__main__':main()
