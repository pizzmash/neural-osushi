"""Seal the selected weights, order-independent search settings and sample sizes before final evaluation."""
import argparse
from pathlib import Path
from search_study import ROOT,RUN,BASE,execute,read,save,sha
TOKEN=ROOT/"results/token-policy-v1"
def seal(a):
    import os
    from datetime import datetime,timezone
    from dataclasses import asdict
    from search_eval import PRESETS
    if a.from_selections:
        online_choice=read(RUN/'online-selection.json');native_choice=read(RUN/'native-finalist-selection.json')
        a.online_model=ROOT/online_choice['winner'];a.leaf_model=ROOT/online_choice['leaf'] if online_choice.get('leaf') else None
        a.native_model=ROOT/native_choice['selected'];a.native=native_choice['preset'];a.preset='racing'
    pure=ROOT/read(RUN/(a.phase+"-selection.json"))["winner"]["model"]
    online=Path(a.online_model).resolve() if a.online_model else pure
    native=Path(a.native_model).resolve() if a.native_model else pure
    spec=dict(pure=str(pure.relative_to(ROOT)),pure_sha256=sha(pure),phase=a.phase,
        online=str(online.relative_to(ROOT)),online_sha256=sha(online),preset=a.preset,parameters=asdict(PRESETS[a.preset]),
        leaf=str(Path(a.leaf_model).resolve().relative_to(ROOT)) if a.leaf_model else None,
        leaf_sha256=sha(a.leaf_model) if a.leaf_model else None,
        native_online=str(native.relative_to(ROOT)),native_sha256=sha(native),native_preset=a.native,
        reference=str(BASE.relative_to(ROOT)),reference_sha256=sha(BASE),
        sim_seed=9100000,sim_count=a.count,search_count=a.search_count,sim_workers=a.workers,
        native_seed=9300000,native_count=a.native_count,native_search_count=a.native_search_count,
        native_proposal=os.path.relpath(native,TOKEN).replace('\\','/'),compare_search_to_own_proposal=True,
        watch={'search':os.path.relpath(pure,TOKEN).replace('\\','/'),
               'search-online':'@plan/'+a.native+'/'+os.path.relpath(native,TOKEN).replace('\\','/')})
    code=['planning_env.py','search_core.py','search_eval.py','search_planner.py','search_gate.py','search_native.py','search_network.py',
          'search_prefix.py','token_native.py','token_policy.py','token_state.py','EngineAgent.cs','StrategyPolicy.cs',
          'search_final.py','search_player_final.py','search_parallel.py','token_evaluation.py']
    spec['implementation_sha256']={f:sha(ROOT/'worker'/f) for f in code}
    file=RUN/"selection.json"
    if file.exists():
        old=read(file);old.pop("sealed_at_utc")
        if old!=spec:raise ValueError("The final experiment is already sealed")
        return
    native_outputs=('native-final.json','native-final-latency.json','native-final-search.json','native-final-clock.json')
    if any((RUN/"final").glob("*.json")) or any((RUN/name).exists() for name in native_outputs):raise ValueError("Final results already exist")
    save("selection",dict(sealed_at_utc=datetime.now(timezone.utc).isoformat(),**spec))
def evaluate():
    s=read(RUN/"selection.json")
    if any(sha(ROOT/'worker'/f)!=fingerprint for f,fingerprint in s['implementation_sha256'].items()):
        raise ValueError('Sealed evaluation implementation changed')
    for k,key in (("reference","reference_sha256"),("pure","pure_sha256"),("online","online_sha256")):
        if sha(ROOT/s[k])!=s[key]:raise ValueError("Sealed model changed")
    if s.get('leaf') and sha(ROOT/s['leaf'])!=s['leaf_sha256']:raise ValueError('Sealed value estimator changed')
    for name,field in (("base","reference"),("pure","pure")):
        args=["policy","final/"+name,"--model",ROOT/s[field],"--seed",s["sim_seed"],"--count",s["sim_count"],"--batch",128]
        if name=="pure":args+=["--reference","final/base"]
        execute("search_eval.py",args)
    if s['online_sha256'] not in (s['reference_sha256'],s['pure_sha256']):
        execute('search_eval.py',['policy','final/proposal','--model',ROOT/s['online'],'--seed',s['sim_seed'],
            '--count',s['search_count'],'--batch',128,'--reference','final/base'])
    execute("search_parallel.py",[s["preset"],"final/search","--model",ROOT/s["online"],"--seed",s["sim_seed"],
                    "--count",s["search_count"],"--batch",32,"--workers",s["sim_workers"],"--reference","final/base",
                    *(['--leaf-model',ROOT/s['leaf']] if s.get('leaf') else [])])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=("seal","evaluate"))
    p.add_argument('--from-selections',action='store_true');p.add_argument("--phase",default="round3");p.add_argument("--online-model");p.add_argument('--leaf-model');p.add_argument("--native-model");p.add_argument("--preset",default="mid40")
    p.add_argument("--native",default="live-end");p.add_argument("--count",type=int,default=2048);p.add_argument("--search-count",type=int,default=512)
    p.add_argument("--workers",type=int,default=2);p.add_argument("--native-count",type=int,default=96);p.add_argument("--native-search-count",type=int,default=64)
    a=p.parse_args();seal(a) if a.task=="seal" else evaluate()
