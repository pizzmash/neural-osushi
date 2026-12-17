"""Regression checks for resampling, isolation, legal choices and score parity."""
import copy
import os
from unittest.mock import patch
from collections import Counter
from concurrent.futures import Future
from types import SimpleNamespace
import time
import numpy as np
from search_core import branch_matrix, Inference, ObservationHistory, PlanningEnv, Position, collect_positions, publish, RUN
from search_eval import play,PRESETS
from search_planner import Planner,Config

def check():
    net=Inference()
    roots=collect_positions(net,range(6030000,6030008),34771)
    assert len(roots)>=6
    for _,p,s,a,z,v in roots:
        before=copy.deepcopy(p.env.__dict__)
        rng_state=p.env.rng.getstate()
        x=p.fork(12);y=p.fork(12)
        for _ in range(12):
            if not x.env.actions():break
            choice=x.env.actions()[0]
            x.env.step(choice);y.env.step(choice)
            assert x.env.observe()==y.env.observe()
        assert p.env.rng.getstate()==rng_state
        assert all(value==before[key] for key,value in vars(p.env).items() if key!="rng")
        assert x.history.since is not p.history.since
    def run(cfg):
        planner=Planner(net,cfg)
        return planner.choose(roots,[np.random.default_rng(413+i) for i in range(len(roots))])
    policies=[Config("mc",draws=3,horizon=4),Config("nested",draws=3,horizon=4),Config("puct",budget=10,horizon=3),
              Config('racing',width=2,draws=3,horizon=4,screen_width=4,screen_draws=3,screen_horizon=2)]
    first=[run(c) for c in policies]
    for _,p,_,_,_,_ in roots:p.env.rng.seed(999555)
    for cfg,expected in zip(policies,first):assert run(cfg)==expected
    # These archived scores predate the Unity order stream and tap timing.
    with patch.dict(os.environ, SUSHI_SIMULATOR_MODE="legacy"):
        rows,_=play(net,PRESETS["policy"],range(2410000,2410008))
    import json
    from search_core import TOKEN_RUN
    ref=next(iter(json.loads((TOKEN_RUN/"final-scale.json").read_text())["arms"].values()))["per_seed"]
    assert [r["score"] for r in rows]==[r[0] for r in ref[:8]]
    for cfg,acts in zip(policies,first):
        assert all(a in r[1].env.actions() for a,r in zip(acts,roots))
    from search_prefix import PrefixPlanner
    errors=[]
    for horizon in (6,16,800):
        cfg=Config('mc',width=3,draws=4,horizon=horizon);planner=PrefixPlanner(net,cfg)
        for i,r in enumerate(roots):
            options,qs=planner.samples(r,np.random.default_rng(920+i))
            opt,table,_=branch_matrix(net,[r],3,4,horizon,np.random.default_rng(920+i),False)
            assert np.array_equal(opt[0,:len(options)],options)
            error=float(np.max(np.abs(qs-r[1].env.points-table[0,:len(options)])))
            assert error<.04,(horizon,i,error)
            errors.append(error)
    from search_native import LiveSearch
    agent=LiveSearch.__new__(LiveSearch);agent.virtual_clock=True
    e=roots[0][1].env;ids=e.actions();sig=agent.signature(e);now=time.perf_counter()
    work=dict(queries=1,branches=1,decisions=1,seconds=.001,changed=1)
    for eligible,fingerprint,elapsed,expect in ((True,sig,.01,True),(True,(),.01,False),(False,sig,.01,False),(True,sig,2.,False)):
        f=Future();f.set_result((ids[-1],work,now+elapsed));agent.ahead_stats={'test':Counter()}
        agent.pending={'test':(f,fingerprint,1,e.frame,e.frame-60,now)}
        act,used=agent.consume('test',SimpleNamespace(e=e),ids,1,e.frame,eligible,ids[0])
        assert used==expect and act==(ids[-1] if expect else ids[0])
    publish(RUN/"checks.json",dict(prefetch_guards=4,prefix_max_error_points=max(errors),prefix_root_budgets=len(errors),roots=len(roots),rng_independent=[p.method for p in policies],
                                  matched_archived_scores=[r["score"] for r in rows]))
    print("Passed fork isolation, matching seeded futures, hidden RNG independence, legality and eight archived episodes.")

if __name__=="__main__":check()
