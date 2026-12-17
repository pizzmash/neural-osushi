"""A small, separately validated calibration experiment for voluntary waiting."""
import numpy as np
import torch
from offline_eval import read,evaluate
from offline_model import load_direct
from offline_preferences import BASELINE,OUT,ROOT
from search_core import digest,publish
from search_report import pair,stats
from token_rollout import Pool
from train_tokens import make_agent


def run(pool):
    protocol=read(OUT/'wait-protocol.json')
    arm=read(OUT/'selection.json')['winner']
    if arm['name']!=protocol['parent']:raise ValueError('Secondary study parent changed')
    parent=ROOT/arm['model'];assert digest(parent)==arm['sha256']
    ck=torch.load(parent,map_location='cpu')
    original=ck['state']['prior'].clone()
    out=OUT/'wait-calibration';out.mkdir(exist_ok=True);evaluations=[];base=None
    for scale in protocol['scales']:
        model=load_direct(parent,'cuda')
        # Feature 3 occurs exclusively on the wait action. Moving its hidden
        # weights opposite the output vector monotonically reduces only wait
        # logits, preserving the ordering of all cooking and delivery choices.
        with torch.no_grad():
            bias=model.prior[-1].clone();model.prior[3].sub_(scale*bias/bias.square().sum().clamp_min(1.e-6))
        agent=make_agent(model,'cuda','greedy',None,torch)
        start=protocol['dev_seed'];count=protocol['dev_n']
        vals=np.concatenate([pool.run(range(start+j,start+j+pool.n),False,agent)[0] for j in range(0,count,pool.n)])
        rr=[dict(seed=start+j,score=int(row[0])) for j,row in enumerate(vals)]
        if base is None:base=rr
        rec=dict(scale=scale,mean=float(vals[:,0].mean()),minimum=int(vals[:,0].min()),wrong=int(vals[:,1].sum()),
                 long_waits=int((vals[:,5]>0).sum()),paired=pair(rr,base))
        evaluations.append(rec)
        print('wait',scale,rec['paired']['delta'],rec['long_waits'],flush=True)
    ref=evaluations[0]
    keep=[r for r in evaluations[1:] if r['paired']['delta']>=3 and not r['wrong'] and
          r['long_waits']<=ref['long_waits'] and r['minimum']>=ref['minimum']]
    result=dict(reference=arm['sha256'],dev=evaluations,passed_screen=bool(keep))
    if not keep:
        publish(out/'result.json',result);return
    chosen=max(keep,key=lambda r:r['mean']);scale=chosen['scale']
    bias=original[-1]
    ck['state']['prior'][3]=original[3]-scale*bias/bias.square().sum().clamp_min(1.e-6)
    file=out/'best.pt';tmp=out/'best.tmp';torch.save(ck,tmp);tmp.replace(file)
    result.update(scale=scale,model=str(file.relative_to(ROOT)),sha256=digest(file))
    publish(out/'screen.json',result)
    runs=[]
    for name,model in [('round4',BASELINE),('parent',parent),('adjusted',file)]:
        runs.append(evaluate(name,model,'wait-final',protocol['independent_seed'],protocol['independent_n'])['rows'])
    result['vs_round4']=pair(runs[2],runs[0]);result['vs_parent']=pair(runs[2],runs[1])
    result['risk']={label:dict(**stats(rows),long_waits=sum(x['longest_wait_s']>=2 for x in rows),
                   traps=sum(x['trap_s']>=2 for x in rows),wrong=sum(x['wrong'] for x in rows))
                     for label,rows in zip(('round4','parent','adjusted'),runs)}
    result['native_eligible']=all(result[k]['ci'][0]>0 for k in ('vs_parent','vs_round4'))
    publish(out/'result.json',result);print('secondary confirmation',result['vs_parent'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);pool=Pool(128,4)
    try:run(pool)
    finally:pool.close()
