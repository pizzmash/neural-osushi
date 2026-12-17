"""One additional selection cohort for a fixed, small shortlist before the untouched final test."""
import argparse
from search_study import ROOT,RUN,BASE,execute,read,save,sha,rank

def main(a):
    file=RUN/"shortlist.json";options=[]
    for label in a.candidates:
        model=BASE if label=='base' else RUN/label/"best.pt"
        result=read(RUN/"confirm"/(label+".json"))
        s=result["summary"]
        if s['n']!=1024:raise ValueError("Incomplete confirmation set: "+label)
        if s['avg']['wrong']!=0 or s['tray_stall_rate']>.01:continue
        options.append((s['mean'],label,str(model.relative_to(ROOT)),sha(model),tuple(r['score'] for r in result['rows'])))
    candidates=[];seen=set()
    for mean,label,path,fingerprint,scores in sorted(options,key=lambda r:-r[0]):
        if label=='base' or scores in seen:continue
        candidates.append(dict(label=label,path=path,sha256=fingerprint));seen.add(scores)
        if len(candidates)==3:break
    specification=dict(first_seed=7600000,count=4096,candidates=candidates,source_candidates=a.candidates)
    if file.exists():
        if read(file)!=specification:raise ValueError("Shortlist was already sealed")
    else:save("shortlist",specification)
    execute("search_eval.py",["policy","selection/base","--model",BASE,"--seed",7600000,"--count",4096,"--batch",128])
    entries=[(BASE,'selection/base')]
    for c in candidates:
        name="selection/"+c['label'];model=ROOT/c['path']
        execute("search_eval.py",["policy",name,"--model",model,"--seed",7600000,"--count",4096,"--batch",128,"--reference","selection/base"])
        entries.append((model,name))
    rank("deployment-selection",entries)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument('candidates',nargs='+');main(p.parse_args())
