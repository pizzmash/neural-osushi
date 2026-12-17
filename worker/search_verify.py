"""Audit sealed evaluation coverage, research data integrity and the morning playback paths."""
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/"results/search-v1"
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    protocol=read(RUN/"protocol.json");spec=read(RUN/"selection.json")
    assert sha(ROOT/protocol["reference"])==protocol["sha256"]==spec["reference_sha256"]
    for k in ('pure','online','native_online'):
        code='native_sha256' if k=='native_online' else k+'_sha256'
        assert sha(ROOT/spec[k])==spec[code]
    assert all(sha(ROOT/'worker'/f)==h for f,h in spec['implementation_sha256'].items())
    domains={};shards=roots=0
    for directory in RUN.iterdir():
        if not directory.is_dir():continue
        episodes=set()
        for mark in directory.glob("shard-*.json"):
            doc=read(mark);file=mark.with_suffix(".npz")
            assert sha(file)==doc["sha256"]
            with np.load(file) as d:
                ids=d["ids"];options=d["options"];good=options>=0
                rr,cc=np.nonzero(good);assert (ids[rr,options[rr,cc]]>=0).all()
                assert np.isfinite(d["returns"][good]).all()
                assert len(ids)==doc["roots"] and np.isfinite(d["returns"]).sum()==doc["branches"]
                assert len(list(d["seeds"]))==len(set(zip(d["seeds"],d["frame"])))
                current=set(map(int,d["seeds"]));assert not episodes.intersection(current)
                episodes.update(current);roots+=len(ids);shards+=1
        if episodes:domains[directory.name]=episodes
    for name in ('guided3','guided4'):
        record=read(RUN/name/'curve.json')
        count=sum(row['episodes'] for row in record['curve'])
        domains[name]=set(range(record['train_start'],record['train_start']+count))
    selection_sets={}
    for group,start in (('dev',7300000),('confirm',7400000),('selection',7600000)):
        current=set()
        for f in (RUN/group).glob('*.json'):
            record=read(f)
            if 'rows' not in record:continue
            seeds=[row['seed'] for row in record['rows']]
            assert len(seeds)==len(set(seeds)) and min(seeds)>=start and max(seeds)<start+100000
            current.update(seeds)
        assert current
        selection_sets[group]=current
    final_seeds=set(range(spec['sim_seed'],spec['sim_seed']+spec['sim_count'])) | set(range(spec['native_seed'],spec['native_seed']+spec['native_count']))
    assert all(final_seeds.isdisjoint(s) for s in [*domains.values(),*selection_sets.values()])
    for k,seeds in domains.items():
        for j,other in domains.items():
            if k!=j:assert seeds.isdisjoint(other)
        assert all(seed<7000000 for seed in seeds) and all(seeds.isdisjoint(s) for s in selection_sets.values())
    for mode,key,n in (("base","reference_sha256",spec["sim_count"]),("pure","pure_sha256",spec["sim_count"]),
                        ("search","online_sha256",spec["search_count"])):
        doc=read(RUN/"final"/(mode+".json"))
        assert doc["config"]["sha256"]==spec[key]
        if mode=='search':assert doc['config'].get('leaf_sha256')==spec.get('leaf_sha256')
        assert [r["seed"] for r in doc["rows"]]==list(range(spec["sim_seed"],spec["sim_seed"]+n))
        assert all(r["score"]%10==0 and r["score"]>=0 for r in doc["rows"])
    for name,model in spec["watch"].items():
        candidate=model.split("/",2)[2] if model.startswith("@plan/") else model
        assert (ROOT/"results/token-policy-v1"/candidate).is_file()
    native={};base='raw-observation-scale/best.pt';student=spec['watch']['search'];online=spec['watch']['search-online']
    required={'native-final':(spec['native_count'],{base,student}),
              'native-final-search':(spec['native_search_count'],{online}),
              'native-final-latency':(spec['native_search_count'],{base,student,spec['native_proposal'],online})}
    if '~process/' in online or '~ahead/' in online:
        required['native-final-clock']=(spec['native_search_count'],{online.replace('~process/','~pclock/').replace('~ahead/','~clock/')})
    for name,(count,models) in required.items():
        file=RUN/(name+'.json')
        rows=read(file);assert all(r["audio"]=="muted" and r["served"]>0 for r in rows)
        pairs={(r["seed"],r["model"]) for r in rows};assert len(pairs)==len(rows)
        assert pairs=={(seed,m) for seed in range(spec['native_seed'],spec['native_seed']+count) for m in models}
        assert all(bool(r['charged'])==(name in ('native-final-latency','native-final-clock')) for r in rows)
        assert all(spec["native_seed"]<=r["seed"]<spec["native_seed"]+spec["native_count"] for r in rows)
        native[file.stem]=len(rows)
    result=dict(sha256=protocol["sha256"],verified_shards=shards,training_roots=roots,unused_final_seed_domains=True,
                ppo_games={g:len(domains[g]) for g in ("guided3","guided4")},
                selection_domains={g:len(s) for g,s in selection_sets.items()},native_rows=native,watch_models_present=True)
    dest=RUN/"verification.json";dest.write_text(json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":main()
