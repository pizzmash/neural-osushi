"""Score distributions, uncertainty on paired policy differences, and order-censoring sensitivity."""
import json
import hashlib
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from planning_env import END_FRAME, OUT, PlanningEnv
from planning_eval import data, orders, write
from transfer_selection import scores

NAMES = {"basic":"strategy-generation-1.csv", "stock":"strategy-input-stock.csv",
         "candidate":"transfer-candidate.csv"}


class AuditEnv(PlanningEnv):
    def reset(self, *args, **kwargs):
        self.first_missing = None
        self.fill = False
        return super().reset(*args, **kwargs)

    def _order(self, plate):
        if self.external is not None and not self.external[plate]:
            if self.first_missing is None:
                self.first_missing = (self.frame, self.points, plate)
            if self.fill:
                self.external_exhaustions += 1
                return self._generate_order(plate)
        return super()._order(plate)


def rollout(g, network, seed, stream, supply, tail_seed=None):
    e = AuditEnv()
    initial, queues = stream
    e.reset(seed, initial, None if supply=="initial" else queues)
    if tail_seed is not None:
        e.rng.seed(tail_seed)
    e.fill = supply=="fill"
    # The first policy decision is observed before any stock has moved.
    e.frame = int(np.searchsorted(-g["frames"][:,0],-g["obs"][0,0]))+1
    i = 0
    prefix = True
    first_difference = None
    history = hashlib.sha256()
    while e.frame < END_FRAME:
        ids, x = e.candidates(len(network)-1)
        a = ids[int((np.tanh(x@network[:-1])@network[-1]).argmax())]
        if prefix and (i >= len(g["acts"]) or a != g["acts"][i]):
            prefix = False
            first_difference = [i, e.frame]
        if e.first_missing is None:
            history.update(e.frame.to_bytes(2,"little") + int(a).to_bytes(1,"little"))
        e.step(a)
        i += 1
    missed = e.first_missing
    if missed:
        f,points,plate = missed
        native = int(g["frames"][min(f-1,len(g["frames"])-1),1])
        missed = dict(frame=f, plate=plate, sim_points=points, native_points=native,
                      preceding_actions_and_frames=history.hexdigest())
    return dict(score=e.points, first_missing=missed, first_difference=first_difference, draws_missing=e.external_exhaustions)


def summary(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),mean=float(a.mean()),sd=float(a.std(ddof=1)),median=float(np.median(a)),
                p10=float(np.quantile(a,.1)),p90=float(np.quantile(a,.9)),min=int(a.min()),max=int(a.max()))


def comparison(a,b,seed_groups=None):
    a,b=np.asarray(a),np.asarray(b)
    delta=a-b
    rng=np.random.default_rng(11612)
    if seed_groups is None:
        boot=delta[rng.integers(len(delta),size=(20000,len(delta)))].mean(axis=1)
    else:
        ids, groups=np.unique(seed_groups,return_inverse=True)
        sums=np.bincount(groups,weights=delta)
        counts=np.bincount(groups)
        draw=rng.integers(len(ids),size=(20000,len(ids)))
        boot=sums[draw].sum(axis=1)/counts[draw].sum(axis=1)
    return dict(mean=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                wins=int(sum(delta>0)),ties=int(sum(delta==0)),losses=int(sum(delta<0)),
                n=len(delta),mae=float(np.abs(delta).mean()),maximum=float(np.abs(delta).max()))


def independent_interval(d_native,d_generated):
    # These cohorts use disjoint seeds. Pair policies only within each environment.
    rng=np.random.default_rng(308)
    def bs(data):
        data=np.array(data)
        return data[rng.integers(len(data),size=(20000,len(data)))].mean(axis=1)
    return np.quantile(bs(d_generated)-bs(d_native),[.025,.975]).tolist()


def standalone():
    seeds=list(range(51000,51512))
    models={p:np.loadtxt(OUT/file,delimiter=",") for p,file in NAMES.items()}
    rows={p:scores(net,seeds).tolist() for p,net in models.items()}
    write("transfer-generated.json",dict(seeds=seeds,scores=rows))


def analyze():
    models={p:np.loadtxt(OUT/file,delimiter=",") for p,file in NAMES.items()}
    rows=[]
    groups = ["transfer-pairs","transfer-candidate"]
    if (OUT/"transfer-extension.npz").is_file():
        groups.append("transfer-extension")
    for ds in groups:
        manifest=json.loads((OUT/(ds+".json")).read_text())
        with np.load(OUT/(ds+".npz")) as ar:
            for rec in manifest["runs"]:
                key,seed,p=rec["case_id"],rec["seed"],rec["policy"]
                g=data(ar,key)
                stream=orders(g["frames"])
                assert int(g["terminal"][1])==rec["score"]
                row=dict(policy=p,seed=seed,native=rec["score"])
                blank=rollout(g,models[p],seed,stream,"blank")
                row["blank"]=blank
                if blank["first_missing"]:
                    # Draw several completions for precisely the same censored trajectory.
                    fill=[rollout(g,models[p],seed,stream,"fill",tail_seed=seed+7919*j) for j in range(8)]
                    assert all(r["first_missing"]==blank["first_missing"] for r in fill)
                else:
                    fill=[blank]*8
                row["fill"]=[r["score"] for r in fill]
                row["initial"]=rollout(g,models[p],seed,stream,"initial")["score"]
                row["initial_tickets"]=stream[0]
                rows.append(row)
    generated=json.loads((OUT/"transfer-generated.json").read_text())["scores"]
    seeds=sorted({r["seed"] for r in rows})
    grouped={p:sorted((r for r in rows if r["policy"]==p),key=lambda r:r["seed"]) for p in NAMES}
    assert all([r["seed"] for r in sub]==seeds for sub in grouped.values())
    for trio in zip(*grouped.values()):
        assert all(r["initial_tickets"]==trio[0]["initial_tickets"] for r in trio)
    methods={}
    for mode in ("native","blank","fill","initial","generated"):
        def values(p):
            if mode=="generated": return generated[p]
            if mode=="blank": return [r["blank"]["score"] for r in grouped[p]]
            if mode=="fill": return [np.mean(r["fill"]) for r in grouped[p]]
            return [r[mode] for r in grouped[p]]
        methods[mode]=dict(distributions={p:summary(values(p)) for p in NAMES},
                           versus_basic={p:comparison(values(p),values("basic")) for p in ("stock","candidate")})
    bias={}
    for p in NAMES:
        group=grouped[p]
        bias[p]=comparison([r["blank"]["score"] for r in group],[r["native"] for r in group])
    unexhausted=[r for r in rows if r["blank"]["first_missing"] is None]
    exhausted=[r for r in rows if r["blank"]["first_missing"] is not None]
    sensitivity={}
    for name,sub in (("whole",rows),("complete_orders",unexhausted),("exhausted_orders",exhausted)):
        if sub:
            obs=[r["native"] for r in sub]
            clusters=[r["seed"] for r in sub]
            sensitivity[name]=dict(blank_vs_native=comparison([r["blank"]["score"] for r in sub],obs,clusters),
                generated_tail_vs_native=comparison([np.mean(r["fill"]) for r in sub],obs,clusters),
                mean_change_from_filling=float(np.mean([np.mean(r["fill"])-r["blank"]["score"] for r in sub])),
                mean_absolute_tail_change=float(np.mean([np.mean(abs(np.array(r["fill"])-r["blank"]["score"])) for r in sub])))
    if exhausted:
        before=[r["blank"]["first_missing"] for r in exhausted]
        sensitivity["first_missing"]=dict(already_different=sum(v["sim_points"]!=v["native_points"] for v in before),
                    n=len(before), mean_absolute_score_gap=float(np.mean([abs(v["sim_points"]-v["native_points"]) for v in before])))
    gaps={}
    for p in ("stock","candidate"):
        native=[r["native"]-b["native"] for r,b in zip(grouped[p],grouped["basic"])]
        gen=np.array(generated[p])-generated["basic"]
        gaps[p]=dict(generated_minus_native_mean=float(gen.mean()-np.mean(native)),
                     ci95=independent_interval(native,gen))
    cohorts = {}
    for block in (range(31000,31032),range(31300,31332)):
        if block.start not in seeds: continue
        blockrows = {p:[r["native"] for r in grouped[p] if r["seed"] in block] for p in NAMES}
        cohorts[str(block.start)]={p:comparison(blockrows[p],blockrows["basic"]) for p in ("stock","candidate")}
    write("transfer-scores.json",dict(seeds=seeds,methods=methods,order_sensitivity=sensitivity,native_blocks=cohorts,
          conditional_errors=bias,transfer_gaps=gaps,cases=rows))
    for m,v in methods.items():print(m,v["versus_basic"],flush=True)
    print("sensitivity",sensitivity,"gap",gaps,flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--generate",action="store_true")
    if parser.parse_args().generate: standalone()
    else: analyze()
