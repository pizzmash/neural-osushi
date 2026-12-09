"""Standalone, offline viewer for the numeric diagnostics. No model or game is loaded."""
import json
from pathlib import Path

import numpy as np

from phase1_replay import OUT, read, write


def dashboard(d,summary,out,inspect):
    keys=('seed','score','expanded_mc','trajectory','delivered','idle_frames','rice_frames','nori_frames',
          'consecutive','loop_frames','starts_no_rice','longest_wait','unpaid_bonus','gain','tail',
          'has_ready','bonuses','full_wait','late_bonus','late_option','control','nori_max')
    # Each row contains integers only. No external assets or network access.
    rows=np.column_stack([d[k] for k in keys]).astype(np.int32).tolist()
    examples=[]
    checks=[read(p) for p in sorted((OUT/'spotchecks').glob('*.json'))]
    for s in sorted(checks,key=lambda r:-r['mean_delta']):
        if not summary['first']<=s['seed']<=summary['last']:continue
        details=inspect(s['seed'])
        e=details['candidate']['trace'][s['index']]
        assert e['action']==s['selected'] and s['alternative'] in e['choices']
        assert s['logged_order_scores'][0]==int(d['score'][s['seed']-summary['first']])
        examples.append(dict(**{k:v for k,v in s.items() if k!='pairs'},orders=e['orders'],
                             given=e['given'],tray=e['tray'],board=e['board']))
        write(out/'examples'/f"{s['seed']}.json",details)
    early=np.flatnonzero(d['gain']>0)
    if len(early):
        j=int(early[np.argmax(d['gain'][early])])
        seed=int(d['seed'][j])
        write(out/'examples'/f'{seed}.json',inspect(seed))
    sample={}
    if (OUT/'diagnostic-sample.json').exists():
        src=read(OUT/'diagnostic-sample.json')
        assert src['model']==summary['model']
        sample={k:{col:val for col,val in v.items() if col not in ('records','skipped')}
                for k,v in src['groups'].items()}
    payload=dict(summary=summary,examples=examples,rows=rows,sample=sample)
    template=Path(__file__).with_name('phase1_view.html').read_text(encoding='utf8')
    html=template.replace('/*PHASE1_DATA*/null',json.dumps(payload,allow_nan=False,separators=(',',':')))
    (out/'report.html').write_text(html,encoding='utf8')
