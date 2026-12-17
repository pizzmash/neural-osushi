"""Freeze production variants from a shared validation cohort before final testing."""
from token_rollout import RUN
from token_report import read
from train_tokens import write

def select():
    validation=read(RUN/"raw-selection-eval.json")
    if (RUN/"scale-selection-eval.json").exists():
        extra=read(RUN/"scale-selection-eval.json")
        if (extra["count"],extra["first_seed"])!=(validation["count"],validation["first_seed"]):
            raise ValueError("Scaling candidates must use the same validation cohort")
        validation["arms"].update(extra["arms"])
    rankings={}
    for name,arm in validation["arms"].items():
        scores=[r[0] for r in arm["per_seed"]]
        penalty=2*sum(max(0,6500-s) for s in scores)/len(scores)
        rankings[name]=dict(mean=arm["mean"],minimum=arm["minimum"],p01=arm["p01"],p05=arm["p05"],
                            below_goal=sum(s<6500 for s in scores),criterion=arm["mean"]-penalty)
    def best(names):
        return max(names,key=lambda k:rankings[k]["criterion"])
    hybrid="transformer-without-long/refined.pt"
    raw=best([name for name in rankings if name.startswith(("raw-observation","raw-forecast"))])
    mlp=best(["mlp-without-long/refined.pt","raw-mlp-long/best.pt"])
    choices={"transformer":best([hybrid,raw]),"mlp":mlp,"transformer-hybrid":hybrid,
             "transformer-raw":raw,"mlp-raw":"raw-mlp-long/best.pt"}
    record=dict(first_seed=validation["first_seed"],count=validation["count"],rankings=rankings,choices=choices,
                criterion="mean(score - 2 * max(6500 - score, 0))")
    write(RUN/"raw-selection.json",record)
    write(RUN/"selection.json",choices)
    print(choices,flush=True)

if __name__=="__main__":select()
