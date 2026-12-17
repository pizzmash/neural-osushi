"""Check the saved student's player protocol against greedy simulator inference."""
import subprocess
import sys
import numpy as np
import torch
from averaged_mc_fit import ROOT, saved, digest, read
from planning_env import PlanningEnv, END_FRAME
from search_core import publish
from token_state import simulation_state, ObservationHistory, pack
from token_verify import player_observation


def main(stage=None):
    torch.set_num_threads(1)
    folder=ROOT if stage is None else ROOT.parent/'expanded-strategy'/stage
    path=folder/('candidate.pt' if stage in ('paired','phase4') else 'best.pt')
    selection=read(folder/'selection.json')
    assert digest(path)==selection['winner' if stage=='ppo-final' else 'sha256']
    label='../'+str(path.relative_to(ROOT.parent)).replace('\\','/')
    model=saved(path)
    assert sum(p.numel() for p in model.parameters())==98146
    results=[]
    player=ROOT.parent.parent/'worker/token_native.py'
    with subprocess.Popen([sys.executable,'-u',str(player),'predict'],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True) as proc:
        def request(seed,packet):
            proc.stdin.write(f'{seed}\t{label}\t{packet}\n')
            proc.stdin.flush()
            return proc.stdout.readline().strip()
        def csv(items):
            return ','.join(map(str,items))
        try:
            assert proc.stdout.readline().strip()=='ready' and request(0,'prepare')=='ready-preserved'
            first = {None:73700000, 'paired':95100000, 'phase4':211600000}.get(stage,82500000)
            for seed in range(first,first+3):
                env=PlanningEnv(trim_decisions=True)
                env.reset(seed)
                history=ObservationHistory(True)
                steps=0
                while env.frame<END_FRAME:
                    actions,rows=env.candidates(44)
                    x,a=pack(rows,actions)
                    s=simulation_state(env,history,False)
                    with torch.inference_mode():
                        logits,_=model(*(torch.as_tensor(v[None],device='cuda') for v in (s,x,a)))
                    expected=int(a[logits.argmax().item()])
                    obs=np.asarray([*player_observation(env),*env.trimmed,env.visit_cuts,env.visit_trim],dtype=int)
                    intent=env.intent if env.intent is not None else -1
                    packet=f'{env.board}|{intent}|{csv(obs)}|{csv(actions)}|{csv(np.asarray(rows).ravel())}'
                    answer=int(request(seed,packet))
                    if expected!=answer:
                        raise ValueError((seed,env.frame,expected,answer))
                    env.step(answer)
                    steps+=1
                assert request(seed,'close')=='closed'
                results.append(dict(seed=seed,decisions=steps,score=env.points))
        finally:
            proc.stdin.close()
    publish(folder/'deployment-parity.json',dict(sha256=digest(path),parameters=98146,
            source='simulated packets through the actual CPU player predictor',games=results))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--expanded-stage',choices=('ppo-final','mc','paired','phase4'))
    main(parser.parse_args().expanded_stage)
