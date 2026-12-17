"""Describe the longest observed waiting streak on the earlier worst-case evaluation seed."""
import numpy as np
import torch
from planning_env import PlanningEnv,END_FRAME
from token_rollout import BASE,RUN
from token_state import ObservationHistory,pack,simulation_state
from token_policy import Policy
from train_tokens import write

def trace(seed,name):
    ck=torch.load(RUN/name,map_location="cpu")
    net=Policy(ck["arch"],np.loadtxt(BASE,delimiter=",")).eval();net.load_state_dict(ck["state"])
    env=PlanningEnv();env.reset(seed)
    hist=ObservationHistory()
    longest={"seconds":0.}
    streak=None
    while env.frame<END_FRAME:
        options,x=env.candidates(44)
        rows,ids=pack(x,options)
        state=simulation_state(env,hist,ck["forecast"])
        with torch.inference_mode():
            logits,_=net(*(torch.from_numpy(v[None]) for v in (state,rows,ids)))
        z=logits[0,:len(options)].numpy()
        action=options[int(z.argmax())]
        if action==31 and streak is None:
            streak=dict(start=env.now,score_before=env.points,stock=env.stock.copy(),ready=env.fillets.copy(),
                        refill=env.refilling.copy(),orders=env.orders.copy(),given=[list(g) for g in env.given],
                        ranked=[(options[i],float(z[i])) for i in np.argsort(-z)[:4]])
        if action!=31:streak=None
        env.step(action)
        if streak is not None:
            length=env.now-streak["start"]
            if length>longest["seconds"]:
                longest=dict(streak,seconds=length)
    return dict(score=env.points,wrong=env.wrong,longest_wait=longest)

if __name__=="__main__":
    torch.set_num_threads(1)
    seed=1930382
    models=["raw-observation-long/best.pt","raw-observation-30k/best.pt"]
    if (RUN/"scale-selection-eval.json").exists():models.append("raw-observation-scale/best.pt")
    write(RUN/"stall-example.json",dict(seed=seed,source="earlier 1536-seed evaluation, diagnostic only",
                                       models={m:trace(seed,m) for m in models}))
