"""Check the primitive-action interface and measure inventory and realized batch sizes."""
import argparse
from pathlib import Path
import json
from kitchen_env import KitchenEnv
from experiment import save


def rollout(worker,seed,action_fn,visible=False,paired=False,guide_weights=None,record=False):
    with KitchenEnv(worker,visible=visible,paired=paired,guide_weights=guide_weights) as env:
        state,info=env.reset(seed)
        total=0
        steps=[]
        max_fillets=0
        rice_seen=set()
        nori_seen=set()
        batches=[]
        cuts=0
        previous_stock=0
        decision_trace=[]
        while True:
            count=sum(state[f"fillet_{i}"]>=0 for i in range(10))
            if count>previous_stock:
                cuts+=count-previous_stock
            if cuts and (count<previous_stock or state["phase"]!=3):
                batches.append(cuts)
                cuts=0
            previous_stock=count
            max_fillets=max(max_fillets,count)
            rice_seen.add((state["rice"],state["rice_refill"]))
            nori_seen.add((state["nori"],state["nori_refill"]))
            action,training=action_fn(state,info)
            if record:
                decision_trace.append(dict(state=state,action=action,guide=info["guide"]))
            state,reward,done,_,info=env.step(action)
            total+=reward
            steps.append((training,reward))
            if done: break
        if cuts: batches.append(cuts)
        if total!=env.result["score"]:
            raise ValueError("Step rewards do not sum to the real score")
        summary=dict(env.result,loopback_rx_bytes=env.received,loopback_tx_bytes=env.sent,max_fillets=max_fillets,batches=batches,
                     rice=sorted(rice_seen),nori=sorted(nori_seen),trace_path=str(env.out))
        if record: save(env.out/"decisions.json",decision_trace)
        save(env.out/"kitchen-result.json",summary)
        return summary,steps


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("worker",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seed",type=int,default=78)
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--visible",action="store_true")
    args=p.parse_args()
    def pilot(s,info):
        action=info["guide"]
        f=s["board_raw"]
        if s["phase"]==3 and f>=0 and s["board_raw_count"]>0 and sum(s[f"fillet_{i}"]==f for i in range(10))<args.batch_size:
            action=5
        return action,None
    result,_=rollout(args.worker,args.seed,pilot,visible=args.visible,paired=True,record=True)
    save(args.out,result)
    print(json.dumps(result))
