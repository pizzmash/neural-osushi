"""Replay severe waits in the selection cohort and inspect the actual available alternatives."""
import numpy as np
from offline_eval import DirectInference,read
from offline_preferences import BASELINE,OUT
from search_core import END_FRAME,ObservationHistory,PlanningEnv,Position,publish


def trace(model,seeds):
    net=DirectInference(model);out=[]
    for seed in seeds:
        p=Position(PlanningEnv(),ObservationHistory());e=p.env;e.reset(seed)
        longest=[];segment=[]
        while e.frame<END_FRAME:
            _,a,z,_=net.observe([p]);ids=a[0];chosen=int(z[0].argmax())
            act=int(ids[chosen]);frame=e.frame
            if act==31:
                legal=ids>=0;rank=np.argsort(-z[0,legal],kind='stable')
                segment.append(dict(frame=frame,score=e.points,stock=list(e.stock),orders=e.orders.copy(),given=[list(v) for v in e.given],
                    fillets=e.fillets.copy(),legal=ids[legal].tolist(),top=[int(ids[c]) for c in rank[:3]],
                    margin=round(float(z[0,rank[0]]-z[0,rank[1]]),4) if len(rank)>1 else None))
            e.step(act)
            if act==31:segment[-1]['end']=e.frame
            if act!=31 or e.frame>=END_FRAME:
                if segment and (not longest or segment[-1]['end']-segment[0]['frame']>longest[-1]['end']-longest[0]['frame']):
                    longest=segment
                segment=[]
        if longest:
            inventory_events=sum(r['stock']!=s['stock'] for r,s in zip(longest,longest[1:]))
            out.append(dict(seed=seed,score=e.points,longest_s=(longest[-1]['end']-longest[0]['frame'])/60,
                count=len(longest),always_had_alternative=all(len(r['legal'])>1 for r in longest),stock_changes=inventory_events,
                first=longest[0],last=longest[-1]))
    return out


if __name__=='__main__':
    table=read(OUT/'selection/iteration.json')['rows']
    affected=[r['seed'] for r in table if r['score']<6500]
    r=dict(criterion='Selection cohort, iteration below 6500',seeds=affected)
    for name,path in [('iteration',OUT/'iteration/best.pt'),('baseline',BASELINE),('average',OUT/'average/best.pt')]:
        r[name]=trace(path,affected)
    publish(OUT/'wait-trace.json',r)
    print([(z['seed'],z['score'],z['longest_s'],z['always_had_alternative']) for z in r['iteration']])
