"""Evaluate the locked policy once on complete unseen games, without online search."""
import numpy as np
from phase4_eval import OUT,MODEL,TEST,protocol,pool,evaluate,brief,read,write,sha,cache_path,interval


def main():
    settings=protocol()
    lock=read(OUT/'selection.json')
    candidate=OUT/'candidate.pt'
    assert sha(candidate)==lock['sha256'] and sha(MODEL)==lock['parent']==settings['model']
    assert sha(OUT/lock['winner']/'best.pt')==lock['sha256']
    p=pool()
    try:
        base=evaluate(p,MODEL,TEST)
        student=evaluate(p,candidate,TEST)
    finally:p.close()
    ref=brief(base)
    new=brief(student,base)
    delta=student['score']-base['score']
    def detail(data,stats,file):
        score=data['score']
        meta=read(cache_path(file,TEST).with_suffix('.json'))
        stats.update(max_seed=TEST[0]+int(score.argmax()),min_seed=TEST[0]+int(score.argmin()),
                     mean_ci=interval(score),seconds=meta['seconds'],fps=TEST[1]/meta['seconds'],
                     distribution={str(int(v)):int(n) for v,n in zip(*np.unique(score,return_counts=True))})
    detail(base,ref,MODEL)
    detail(student,new,candidate)
    report=dict(sha256=sha(candidate),parent=sha(MODEL),winner=lock['winner'],
                step=lock['comparison'][lock['winner']]['step'],first=TEST[0],n=TEST[1],
                baseline=ref,candidate=new,improvement_supported=bool(new['ci'][0]>0 and new['wrong']==0),
                biggest_gain_seed=TEST[0]+int(delta.argmax()),biggest_loss_seed=TEST[0]+int(delta.argmin()),
                trimmed_1pct_delta=float(np.sort(delta)[len(delta)//100:-(len(delta)//100)].mean()),
                median_delta=float(np.median(delta)))
    for name in ('bonus_points','wait_s','reentry_returns','finish_last10','delivered','fresh_returns'):
        v=student[name]-base[name]
        report[name]=dict(delta=float(v.mean()),ci=interval(v))
    assert report['sha256']==lock['sha256'] and report['parent']==lock['parent']
    write(OUT/'result.json',report)
    print('final',lock['winner'],ref['mean'],new['mean'],new['delta'],new['ci'],new['wrong'])


if __name__=='__main__':
    main()
