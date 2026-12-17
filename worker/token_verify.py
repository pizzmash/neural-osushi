"""Check probability equivalence, observation adapters and accelerator deployment parity."""
import json
import numpy as np
import torch
from planning_env import PlanningEnv, END_FRAME, REMAINING, probabilities
from token_state import next_plate, player_state, simulation_state, ObservationHistory, pack
from token_policy import Policy
from token_rollout import BASE, RUN
from train_tokens import write

def player_observation(e):
    o=np.full(94,-1,int)
    o[0]=round(float(REMAINING[e.frame])*1000.)
    o[3:6]=e.raw_cursor,e.tray_cursor,e.plate_cursor
    o[8:12]=e.stock[7],e.refilling[7],e.stock[8],e.refilling[8]
    o[13]=e.board
    o[14]=e.stock[e.board] if e.board>=0 else -1
    o[18:32:2]=e.stock[:7];o[19:32:2]=e.refilling[:7]
    o[32:42]=e.fillets
    for p,order in enumerate(e.orders):
        j=42+13*p
        o[j]=order is not None
        if order is not None:o[j+1:j+13:4]=order
        for k,f in enumerate(e.given[p]):o[j+3+4*k]=f
    return o

def run():
    torch.set_num_threads(1)
    base=np.loadtxt(BASE,delimiter=",").astype(np.float32)
    states=[];xs=[];acts=[]
    error=prob_error=0.
    rng=np.random.default_rng(13871)
    e=PlanningEnv()
    for seed in range(3):
        e.reset(seed)
        sh,ph=ObservationHistory(),ObservationHistory()
        while e.frame<END_FRAME:
            ids,x=e.candidates(44)
            data=simulation_state(e,sh,True)
            native=player_state(player_observation(e),e.board,e.intent,ph,True)
            error=max(error,float(abs(native-data).max()))
            if rng.random()<.06:
                for p in range(4):
                    key=e._other(p)
                    prob_error=max(prob_error,float(abs(probabilities(key)-next_plate(key)).max()))
            rows,a=pack(x,ids)
            xs.append(rows);acts.append(a);states.append(data)
            rank=np.tanh(x@base[:-1]) @ base[-1]
            act=ids[int(rank.argmax())] if rng.random()<.8 else int(rng.choice(ids))
            e.step(act)
    if error>1e-4 or prob_error>1e-11:
        raise ValueError((error,prob_error))
    report=dict(adapter_checks=len(acts),max_observation_error=error,max_probability_error=prob_error,models={})
    files=[p/"refined.pt" for p in RUN.glob("*-long") if (p/"refined.pt").is_file()]
    files += [p/"best.pt" for p in RUN.glob("raw-*") if p.name.endswith(("-long","-30k","-scale")) and (p/"best.pt").is_file()]
    for file in sorted(files):
        name=file.parent.name
        ck=torch.load(file,map_location="cpu")
        cpu=Policy(ck["arch"],base).eval();cpu.load_state_dict(ck["state"])
        gpu=Policy(ck["arch"],base).cuda().eval();gpu.load_state_dict(ck["state"])
        st=np.array(states)
        if not ck["forecast"]:st[:,:,24:38]=0.
        t,r,a=map(torch.as_tensor,(st,np.asarray(xs),np.asarray(acts)))
        with torch.inference_mode():
            z,v=cpu(t,r,a)
            gz,gv=gpu(t.cuda(),r.cuda(),a.cuda())
            dz=float((z-gz.cpu()).abs().max());dv=float((v-gv.cpu()).abs().max())
            mismatch=int((z.argmax(1)!=gz.cpu().argmax(1)).sum())
            reorder=torch.randperm(r.shape[1],generator=torch.Generator().manual_seed(213))
            flip=cpu(t,r[:,reorder],a[:,reorder])[0]
            permutation_error=float((z[:,reorder]-flip).abs().max())
            if cpu.raw_only:
                absent,_=cpu(t,torch.zeros_like(r),a)
                if not torch.equal(z,absent): raise ValueError("Raw model consulted engineered candidate rows")
        if dz>.001 or dv>.001 or mismatch or permutation_error>.0001:
            raise ValueError((name,dz,dv,mismatch,permutation_error))
        report["models"][name]=dict(max_logit_error=dz,max_value_error=dv,action_disagreements=mismatch,
                                    permutation_error=permutation_error,raw_ignores_candidate_features=cpu.raw_only)
    if (RUN/"raw-observation-scale/best.pt").exists():
        start=torch.load(RUN/"raw-observation/update-0.pt",map_location="cpu")["state"]
        end=torch.load(RUN/"raw-observation-scale/best.pt",map_location="cpu")["state"]
        delta={k:float((end[k]-v).norm()) for k,v in start.items()}
        groups=("token.","encoder.0.","encoder.1.","query.","kv.","actor.","critic.","action.")
        if any(not np.isfinite(v) for v in delta.values()) or any(
            not any(v>0 for k,v in delta.items() if k.startswith(g)) for g in groups):
            raise RuntimeError("A policy or value module did not update in PPO")
        report["raw_ppo_parameter_tensor_change"]=delta
    write(RUN/"parity.json",report)
    print(json.dumps(report),flush=True)

if __name__=="__main__":run()
