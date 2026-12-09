"""Average nearby PPO checkpoints within each independently trained network."""
import argparse
import json
import numpy as np
from fresh_trim_train import RUN, BATCH, DEV, Pool, saved, checkpoint, evaluate, write, digest


def average(pool, arms):
    import torch
    folder=RUN/'averaged'
    folder.mkdir(exist_ok=True)
    if (folder/'curve.json').exists():
        raise FileExistsError(folder/'curve.json')
    log=dict(stage='within-run weight average',dev=[],curve=[])
    best=-np.inf
    for arm in arms:
        root=RUN/arm
        data=json.loads((root/'curve.json').read_text())
        assert data['complete']
        paths=sorted(root.glob('ppo-*.pt'),key=lambda p:int(p.stem.split('-')[1]))
        if len(paths)<3:
            continue
        step=data['best']['step']
        close=sorted(paths,key=lambda p:abs(int(p.stem.split('-')[1])-step))[:3]
        # Keep half of the best greedy checkpoint, which need not land on a save interval.
        groups=[close,paths[-min(5,len(paths)):],[root/'best.pt',root/'best.pt',*close[:2]]]
        seen=set()
        for candidates in groups:
            key=frozenset(candidates)
            if key in seen:
                continue
            seen.add(key)
            model=saved(candidates[0])
            states=[torch.load(p,map_location='cpu')['state'] for p in candidates]
            model.load_state_dict({k:torch.stack([s[k] for s in states]).mean(0) for k in states[0]})
            rows=evaluate(model,pool,DEV,512)
            mean=float(np.mean([r['score'] for r in rows]))
            rec=dict(phase='averaged',mean=mean,sources=[p.relative_to(RUN).as_posix() for p in candidates],
                     hashes=[digest(p) for p in candidates],dev_n=512)
            log['dev'].append(rec)
            if mean>best:
                best=mean
                log['best']=rec
                checkpoint(model,folder/'best.pt','averaged',len(log['dev']))
            print('Averaged',rec['sources'],mean,flush=True)
    assert log['dev']
    log['complete']=True
    write(folder/'curve.json',log)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('arms',nargs='+')
    args=cli.parse_args()
    pool=Pool(BATCH,6,trim_decisions=True,preserve_parent=True)
    try:
        import torch
        torch.set_num_threads(1)
        average(pool,args.arms)
    finally:
        pool.close()
