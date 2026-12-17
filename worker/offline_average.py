"""Check whether averaging neighboring direct Transformers improves deployment stability."""
import time
import numpy as np
import torch
from offline_preferences import OUT,BASELINE,EXPECTED,DEV
from offline_iteration import score
from offline_model import load_direct
from search_core import digest,publish
from token_evaluation import paired
from token_rollout import Pool


def run(pool):
    torch.set_num_threads(1)
    candidates=[OUT/n/'best.pt' for n in ('residual','trajectory','iteration')]
    sources=[torch.load(p,map_location='cpu') for p in candidates]
    if any(k['arch']!='transformer' for k in sources):raise ValueError('Incompatible parameterization')
    folder=OUT/'average';folder.mkdir(exist_ok=True)
    ref=score(load_direct(BASELINE,'cuda'),pool);best=-np.inf
    log=dict(baseline=EXPECTED,parents=[digest(p) for p in candidates],dev_seed=DEV,curve=[])
    start=time.monotonic()
    for step,weights in enumerate(((.5,.5,0.),(.25,.25,.5))):
        state={k:sum(w*m['state'][k] for w,m in zip(weights,sources) if w) for k in sources[0]['state']}
        net=load_direct(candidates[0],'cuda');net.load_state_dict(state)
        s=score(net,pool)
        gain=paired(s,ref)
        log['curve'].append(dict(step=step,weights=weights,mean=float(s.mean()),paired=gain,
            minimum=int(s.min()),p05=float(np.quantile(s,.05)),seconds=time.monotonic()-start))
        if s.mean()>best:
            best=float(s.mean());log['best_step']=step
            tmp=folder/'best.tmp';torch.save(dict(arch='transformer',forecast=False,state=state),tmp);tmp.replace(folder/'best.pt')
        print('average',weights,gain['mean'],flush=True)
    log['finished']=True;publish(folder/'curve.json',log)


if __name__=='__main__':
    pool=Pool(128,4)
    try:run(pool)
    finally:pool.close()
