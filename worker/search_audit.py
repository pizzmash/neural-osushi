"""Check the student's changed decisions using fresh hidden futures and a common continuation policy."""
import argparse
import numpy as np
from search_core import CHAMPION,RUN,Inference,branch_matrix,collect_positions,digest,publish
from search_report import interval

def main(a):
    teacher=Inference();student=Inference(a.model)
    rows=[];tested=0;same=0;branches=0;total_steps=0
    for first in range(a.seed,a.seed+a.count,96):
        seeds=np.arange(first,min(first+96,a.seed+a.count))
        roots=collect_positions(teacher,seeds,first+149297)
        z,_=student.arrays(np.stack([r[2] for r in roots]),np.stack([r[3] for r in roots]))
        active=[];opts=[];tested+=len(roots)
        for r,score in zip(roots,z):
            old=int(r[4].argmax());new=int(score.argmax())
            if new==old:same+=1;continue
            active.append(r);opts.append([old,new])
        _,q,steps=branch_matrix(teacher,active,2,a.draws,800,np.random.default_rng(first+794195),option_sets=opts)
        branches+=2*a.draws*len(active);total_steps+=steps
        for r,opt,table in zip(active,opts,q):
            d=table[1]-table[0];e=r[1].env
            rows.append(dict(seed=int(seeds[r[0]]),remaining_s=round((10800-e.frame)/60,3),
                teacher=int(r[3][opt[0]]),student=int(r[3][opt[1]]),difference=float(d.mean()),split=[float(g.mean()) for g in np.array_split(d,2)],
                stock=list(map(int,e.stock)),tray=list(map(int,e.fillets)),orders=e.orders,served=e.given,
                board=e.board,intent=e.intent,due_s=[None if t is None else round((t-e.frame)/60,3) for t in e.due_frame]))
        dif=[r["difference"] for r in rows]
        publish(RUN/(a.output+'.json'),dict(model=digest(a.model),first_seed=a.seed,total_roots=tested,agreements=same,
            changes=len(rows),futures=a.draws,branches=branches,decisions=total_steps,rows=rows,
            mean_changed=float(np.mean(dif)) if dif else None,changed_ci=interval(dif) if dif else None,
            all_roots_mean=sum(dif)/tested))
        print("audit",tested,len(rows),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",required=True);p.add_argument('--output',default='preference-audit');p.add_argument("--seed",type=int,default=7090000)
    p.add_argument("--count",type=int,default=1920);p.add_argument("--draws",type=int,default=64);main(p.parse_args())
