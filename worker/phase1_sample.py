"""Do the individual failure hypotheses hold outside the four motivating examples?"""
import numpy as np
import torch

from phase1_replay import OUT, read, write, sha
from phase1_report import data,action_list
from fresh_trim_self import StudentInference
from planning_env import PlanningEnv
from search_core import Position, branch_matrix
from search_report import interval
from token_state import ObservationHistory


def main():
    torch.set_num_threads(1)
    protocol=read(OUT/'protocol.json')
    model=OUT.parent/'paired/candidate.pt'
    assert sha(model)==protocol['model']
    # Freeze this extra diagnostic sample at the first 70k fully audited episodes.
    d=data(protocol,70000)
    omit=np.isin(d['seed'],[97049428,97007989,97006703,97019761])
    net=StudentInference(model)
    run=dict(first=protocol['first'],n=70000,exclude=d['seed'][omit].tolist(),draws=8,
             sampler=43166,model=protocol['model'],groups={})
    rng=np.random.default_rng(run['sampler'])
    for label,metric,mask in [
            ('wait','wait_at',d['longest_wait']>=240),
            ('nori','nori_at',d['nori_max']>=120),
            ('rice_available','loop_at',d['starts_no_rice']==0),
            ('rice_pending','loop_at',d['starts_no_rice']==1)]:
        ids=np.flatnonzero(mask&~omit)
        chosen=rng.choice(ids,min(len(ids),64),replace=False)
        roots,options,records,skipped=[],[],[],[]
        for i in chosen:
            seed=int(d['seed'][i])
            index=int(d[metric][i])+int(metric=='loop_at')
            actions=action_list(seed)
            pos=Position(PlanningEnv(trim_decisions=True),ObservationHistory(True))
            pos.env.reset(seed)
            for a in actions[:index]:
                pos.observe()
                pos.env.step(a)
            state,codes,z,v=[x[0] for x in net.observe([pos])]
            picked=actions[index]
            if picked!=codes[z.argmax()]:
                skipped.append([seed,'inference mismatch'])
                continue
            if metric=='loop_at':
                assert picked==32 and pos.env.first_cut_ticks is not None and not pos.env.visit_trim
                alt=33
            else:
                alt=next((int(codes[j]) for j in np.argsort(-z)
                          if 0<=codes[j]<31 and codes[j]!=picked
                          and (label!='nori' or codes[j]//4 not in (3,4))),None)
            if alt is None or not np.any(codes==alt):
                skipped.append([seed,'no eligible alternative'])
                continue
            roots.append((seed,pos,state,codes,z,v))
            options.append([int(z.argmax()),int(np.flatnonzero(codes==alt)[0])])
            records.append(dict(seed=seed,index=index,selected=picked,alternative=alt))
        _,q,_=branch_matrix(net,roots,2,run['draws'],1200,rng,option_sets=options)
        delta=q[:,1]-q[:,0]
        x=delta.mean(axis=1).astype(float)
        for rec,diff in zip(records,delta):
            rec.update(differences=diff.tolist(),mean=float(diff.mean()))
        g=dict(eligible_cases=len(ids),sampled=len(chosen),evaluated=len(records),skipped=skipped,
               mean=float(x.mean()),ci95=interval(x),median=float(np.median(x)),
               positive=int((x>0).sum()),negative=int((x<0).sum()),tied=int((x==0).sum()))
        print(label,{k:v for k,v in g.items() if k!='skipped'},flush=True)
        run['groups'][label]=dict(**g,records=records)
        write(OUT/'diagnostic-sample.json',run)


if __name__=='__main__':
    main()
