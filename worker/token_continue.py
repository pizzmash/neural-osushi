"""Promote the longer run only on a fresh paired improvement and stable lower tail."""
from token_rollout import RUN
from token_report import read
from train_tokens import write

def select():
    data=read(RUN/"holdout-extension.json")
    parent="transformer-without-long/refined.pt"
    child="transformer-extended/best.pt"
    delta=data["paired"][child+" vs "+parent]
    arms=data["arms"]
    promote=delta["ci95"][0]>0 and arms[child]["p05"]>=arms[parent]["p05"]
    result=dict(selected=child if promote else parent,child=child,parent=parent,paired=delta,
                p05_child=arms[child]["p05"],p05_parent=arms[parent]["p05"],
                n=data["count"],first_seed=data["first_seed"],
                rule="paired bootstrap 95% lower bound > 0 and p05 at least as high as parent")
    write(RUN/"continuation-selection.json",result)
    print(result,flush=True)

if __name__=="__main__":select()
