"""Choose the live-search checkpoint on native development seeds before the sealed native evaluation."""
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from search_report import ROOT,RUN,pair,read,save,stats
def main():
    if os.name!='nt':raise RuntimeError("Run native validation with Windows Python")
    best=ROOT/read(RUN/'deployment-selection.json')['winner']['model']
    guide=RUN/'guided3/best.pt';preset=read(RUN/'native-plan-selection.json')['preset']
    clock=preset.replace('~process','~pclock')
    label='native-dev-guided-mid-clock' if preset.startswith('mid40') else 'native-dev-racing-clock'
    ref=[r for r in read(RUN/(label+'.json')) if r['model'].startswith('@')]
    out=dict(preset=preset,reference=str(guide.relative_to(ROOT).as_posix()),simulation_winner=str(best.relative_to(ROOT).as_posix()))
    if best.read_bytes()!=guide.read_bytes():
        name=os.path.relpath(best,ROOT/'results/token-policy-v1').replace('\\','/')
        model='@plan/'+clock+'/'+name
        deadline=datetime.fromisoformat(read(RUN/'protocol.json')['deadline_utc'].replace('Z','+00:00')).timestamp()
        subprocess.run([sys.executable,'-u',str(ROOT/'worker/token_native.py'),'evaluate',name,model,'--count','32','--seed','9430000',
            '--output','../search-v1/native-dev-finalist','--resume','--charge-latency','--deadline',str(deadline)],check=True,cwd=ROOT)
        rr=[r for r in read(RUN/'native-dev-finalist.json') if r['model']==model]
        if len(rr)!=32:raise ValueError('Incomplete finalist trial')
        delta=pair(rr,ref);out.update(paired=delta,finalist_mean=stats(rr)['mean'],reference_mean=stats(ref)['mean'])
        selected=guide if delta['delta']<-10 or sum(r['incorrect'] for r in rr)>0 else best
    else:selected=best
    out['selected']=str(selected.relative_to(ROOT).as_posix())
    out['criterion']='Prefer the strongest pure finalist unless its live-search development mean trails the earlier student by over ten points or it has a wrong delivery.'
    save('native-finalist-selection.json',out);print(out)
if __name__=='__main__':main()
