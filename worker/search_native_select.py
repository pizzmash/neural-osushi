"""Select a real-time search budget using two motor-window trials of the same proposal on identical development seeds."""
import json
from pathlib import Path
import numpy as np
from search_report import RUN,pair,read,save,telemetry
def main():
    arms={};records={};stats=telemetry()
    for preset,name in [('mid40','native-dev-guided-mid-clock'),('racing','native-dev-racing-clock')]:
        rr=[r for r in read(RUN/(name+'.json')) if r['model'].startswith('@plan/')]
        if [r['seed'] for r in rr]!=list(range(9430000,9430032)):raise ValueError('Incomplete native development cohort')
        records[preset]=rr;work=[stats[r['episode']]['prefetch'] for r in rr]
        arms[preset]=dict(mean=float(np.mean([r['score'] for r in rr])),wrong=sum(r['incorrect'] for r in rr),
            used_per_game=float(np.mean([x.get('used',0) for x in work])),
            background_s=sum(x.get('seconds',0) for x in work)/len(work),
            charged_s=float(np.mean([np.maximum(0,np.ceil(np.array(r['bridge_ms'])*.06)-1).sum()/60 for r in rr])))
    delta=pair(records['racing'],records['mid40'])
    # Spend more CPU only for a material observed gain. The per-seed uncertainty is reported.
    choice='racing' if delta['delta']>=10 and arms['racing']['wrong']==0 else 'mid40'
    save('native-plan-selection.json',dict(proposal='guided3',count=32,comparison=delta,arms=arms,
         preset=choice+'~process',criterion='Require at least ten additional mean points and zero wrong deliveries for the costlier planner.'))
if __name__=='__main__':main()
