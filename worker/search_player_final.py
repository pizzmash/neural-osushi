"""Silent four-worker native evaluation of the pre-registered policies. Run with Windows Python."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results/search-v1"
def main(a):
    if os.name!='nt':raise RuntimeError("The licensed reference player requires Windows")
    spec=json.loads((RUN/'selection.json').read_text())
    protocol=json.loads((RUN/'protocol.json').read_text())
    deadline=datetime.fromisoformat(protocol['deadline_utc'].replace('Z','+00:00')).timestamp()
    base="raw-observation-scale/best.pt";student=spec['watch']['search'];online=spec['watch']['search-online']
    for stage in a.stages:
        n=spec["native_search_count"]
        if stage=='fixed':models=[base,student];n=spec["native_count"];file="native-final"
        elif stage=='search':models=[online];file="native-final-search"
        elif stage=='charged':models=[base,student,spec['native_proposal'],online];file="native-final-latency"
        else:
            if not any(x in online for x in ('~ahead/','~process/')):continue
            models=[online.replace('~ahead/','~clock/').replace('~process/','~pclock/')];file="native-final-clock"
        command=[sys.executable,'-u',str(ROOT/'worker/token_native.py'),'evaluate',*dict.fromkeys(models),
                 '--count',str(n),'--seed',str(spec['native_seed']),'--output','../search-v1/'+file,
                 '--resume','--deadline',str(deadline)]
        if stage in ('charged','motor-window'):command.append('--charge-latency')
        subprocess.run(command,cwd=ROOT,check=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stages",nargs='+',choices=('fixed','search','charged','motor-window'))
    main(p.parse_args())
