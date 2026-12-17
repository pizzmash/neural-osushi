"""Plot checkpoint learning curves and optionally compare the final policy in the local player."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/expanded-strategy'


def read(f):
    return json.loads(f.read_text())


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    has_mc=any((OUT/'mc').glob('*/curve.json'))
    fig,axes=plt.subplots(2 if has_mc else 1,2,figsize=(11.4,7.7 if has_mc else 4.3),
                          squeeze=False,constrained_layout=True)
    colors=['#007c86','#b44522','#6955a5','#344f73']
    for key,color in zip(('low-rate','anchored','scratch-continuation','polish'),colors):
        path=OUT/key/'progress.json'
        if not path.exists():
            continue
        history=read(path)['validation']
        games=[r['step']*128 for r in history]
        for ax,k in zip(axes[0],('mean','average_mean')):
            label='polish (separate seeds)' if key=='polish' else key
            offset=history[0][k] if k=='average_mean' else 0
            ax.plot(games,[r[k]-offset for r in history],marker='.',color=color,label=label,
                    linestyle='--' if key=='polish' else '-')
    for ax,title,ylabel in zip(axes[0],('PPO checkpoints','PPO weight averages'),
                                ('Mean score on 384 development seeds','Score gain over the same starting policy')):
        ax.set(title=title,xlabel='Additional training games',ylabel=ylabel)
        ax.legend(fontsize=8)
    for ax,mode in zip(axes[1] if has_mc else (),('returns','trajectory')):
        for path in sorted((OUT/'mc').glob(f'{mode}-*/curve.json')):
            r=read(path)
            steps=[0]+[v['step'] for v in r['curve']]
            gain=[0]+[max(v['mean'],v['average_mean'])-r['baseline'] for v in r['curve']]
            ax.plot(steps,gain,marker='.',label=f"{r['games']:,} games, seed {r['draw']}")
        ax.axhline(0,color='gray',lw=.8)
        title='Distillation from terminal scores' if mode=='returns' else 'Distillation with search trajectories'
        ax.set(title=title,xlabel='Gradient updates',ylabel='Score gain over PPO (better of raw and averaged)')
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.18)
    fig.savefig(OUT/'learning.png',dpi=155)
    plt.close(fig)


def summarize():
    arms={}
    for name in ('low-rate','anchored','scratch-continuation','polish'):
        path=OUT/name/'progress.json'
        if path.exists():
            progress=read(path)
            curve=progress['curve']
            games=sum(r['games'] for r in curve)
            seconds=sum(r['seconds'] for r in curve)
            arms[name]=dict(games=games,decisions=sum(r['decisions'] for r in curve),
                            rollout_and_update_seconds=seconds,games_per_second=games/seconds,
                            stop=progress.get('stop'),complete=progress['complete'])
    mc=OUT/'mc'
    marks=[read(f) for f in sorted((mc/'search').glob('part-*.json'))]
    timings=[read(f) for f in sorted((mc/'timing').glob('*.json'))]
    covered=[i for block in timings for i in block['indexes']]
    if len(set(covered))!=len(covered):
        raise ValueError('Search collection intervals overlap')
    work={key:sum(r[key] for r in marks) for key in ('games','roots','screen','confirm','decisions','anchors','changes','first_slice')}
    work.update(branches=work['screen']+work['confirm'],wall_seconds=sum(r['seconds'] for r in timings),
                timed_shards=len(covered),completed_shards=len(marks))
    fits={}
    for file in sorted(mc.glob('*/curve.json')):
        r=read(file)
        fits[file.parent.name]=dict(games=r['games'],training_roots=r['training_roots'],
                                   checkpoint=r['best_step'],steps=r['curve'][-1]['step'],
                                   seconds=r['curve'][-1]['seconds'],complete=r.get('complete',False))
    result=dict(ppo=arms,ppo_games=sum(r['games'] for r in arms.values()),search=work,distillation=fits)
    path=OUT/'work-summary.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(path)


def plot_paired():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm

    folder = OUT/'paired'
    font = Path('/mnt/c/Windows/Fonts/YuGothM.ttc')
    if font.exists():
        fm.fontManager.addfont(font)
        plt.rcParams['font.family'] = fm.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    result = read(folder/'result.json')
    names = {'pair':'両モデルの2候補','three':'第3候補を追加','three-gentle':'3候補・更新幅を縮小'}
    colors = ['#176d77','#ad4a23','#6546a3']
    fig, (ax, scores) = plt.subplots(1,2,figsize=(12,4.4),constrained_layout=True)
    for (key,label), color in zip(names.items(),colors):
        rows = read(folder/key/'curve.json')['curve']
        ax.plot([0]+[r['step'] for r in rows], [0]+[r['vs_parent']['delta'] for r in rows],
                marker='o',markersize=4,label=label,color=color)
    ax.axhline(0,color='#516271',lw=.8)
    ax.set(xlabel='勾配更新回数',ylabel='expanded-mc との平均得点差（点）',
           title='開発用1,024シードでの学習経過')
    ax.legend(frameon=False,fontsize=9,loc='lower right',bbox_to_anchor=(1,.11))
    ax.grid(axis='y',alpha=.2)
    labels = ['expanded-mc\n8,192試合','trajectory\n8,192試合']
    comparisons = [result['vs']['expanded_mc'],result['vs']['trajectory']]
    if (folder/'confirmation.json').exists():
        labels.insert(1,'expanded-mc\n追試16,384試合')
        comparisons.insert(1,read(folder/'confirmation.json')['paired'])
    color = colors[list(names).index(result['winner'])]
    for i,diff in enumerate(comparisons):
        low,high = diff['ci']
        scores.plot([low,high],[i,i],lw=3,color=color)
        scores.scatter(diff['delta'],i,color=color,s=54)
        scores.annotate(f"{diff['delta']:+.2f}  [{low:+.2f}, {high:+.2f}]",(diff['delta'],i),
                        xytext=(0,14),textcoords='offset points',ha='center',fontsize=10,
                        bbox=dict(facecolor='white',edgecolor='none',pad=1))
    scores.axvline(0,color='#516271',ls='--',lw=.9)
    scores.set(yticks=range(len(labels)),yticklabels=labels,ylim=(len(labels)-.5,-.55),
               xlabel='追加学習後の平均得点差と95%信頼区間（点）',
               title='未使用シードでの最終評価')
    scores.margins(x=.30)
    for axis in (ax,scores):
        axis.spines[['right','top']].set_visible(False)
    fig.suptitle('探索なしの方策比較　／　採用候補　'+names[result['winner']],fontsize=15)
    fig.savefig(folder/'learning.png',dpi=150)
    plt.close(fig)


def heldout_search_games():
    import torch
    from expanded_mc_study import GAMES, PARENT, ROOT as MC, SIZES, TRAIN
    from expanded_strategy_study import scores
    from fresh_trim_train import Pool, digest
    from search_core import publish
    from search_report import pair, stats

    result=read(MC/'selection.json')
    student=MC/'best.pt'
    assert digest(student)==result['sha256'] and digest(PARENT)==result['parent']
    search=[]
    for index in range(SIZES[-1]):
        shard=read(MC/'search'/f'part-{index:03}.json')
        assert shard['parent']==result['parent'] and shard['first']==TRAIN+index*GAMES
        search.extend(dict(seed=shard['first']+i,score=score) for i,score in enumerate(shard['scores']))
    torch.set_num_threads(1)
    pool=Pool(128,6,trim_decisions=True,preserve_parent=True)
    try:
        groups={'online_search':search,'ppo':scores(pool,PARENT,TRAIN,len(search)),
                'student':scores(pool,student,TRAIN,len(search))}
    finally:
        pool.close()
    held={k:[r for r in rows if r['seed']%13==0] for k,rows in groups.items()}
    assert all([r['seed'] for r in rows]==[r['seed'] for r in held['ppo']] for rows in held.values())
    publish(MC/'heldout-search-games.json',dict(sha256=result['sha256'],parent=result['parent'],
            models={k:stats(rows) for k,rows in held.items()},
            student_vs_ppo=pair(held['student'],held['ppo']),
            search_vs_ppo=pair(held['online_search'],held['ppo']),
            search_vs_student=pair(held['online_search'],held['student'])))


def native(phase):
    from search_report import pair,stats
    # The checkpoint is already locked at selection; native trials can overlap
    # the fixed-policy simulator confirmation without influencing selection.
    result=read(OUT/phase/('result.json' if phase=='ppo' else 'selection.json'))
    expected=result['winner' if phase=='ppo' else 'sha256']
    models=dict(candidate=f'../expanded-strategy/{phase}/best.pt',trajectory='../preserved-trim/fallback.pt')
    if phase=='mc':
        models['guided']='../trajectory-guided-student/ordinary/best.pt'
        if result['parent']!=expected:
            models['ppo']='../expanded-strategy/ppo-final/best.pt'
    if phase=='paired':
        models=dict(candidate='../expanded-strategy/paired/candidate.pt',
                    expanded_mc='../expanded-strategy/mc/best.pt')
        assert hashlib.sha256((OUT/'mc/best.pt').read_bytes()).hexdigest()==result['parent']
    ck=OUT/phase/('candidate.pt' if phase=='paired' else 'best.pt')
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==expected
    first,n={'ppo':82450000,'mc':82400000,'paired':95000000}[phase],48
    name='native-'+phase
    subprocess.run([sys.executable,'-u',str(ROOT/'worker/token_native.py'),'evaluate',*models.values(),
                    '--count',str(n),'--seed',str(first),'--charge-latency','--resume',
                    '--output','../expanded-strategy/'+name],cwd=ROOT,check=True)
    rows=read(OUT/(name+'.json'))
    groups={k:sorted([r for r in rows if r['model']==name],key=lambda r:r['seed']) for k,name in models.items()}
    for group in groups.values():
        assert [r['seed'] for r in group]==list(range(first,first+n))
        assert all(r['charged'] and r['audio']=='muted' for r in group)
    report=dict(first=first,n=n,sha256=expected,
                models={k:dict(**stats(v),incorrect=sum(r['incorrect'] for r in v)) for k,v in groups.items()},
                vs={k:pair(groups['candidate'],v) for k,v in groups.items() if k!='candidate'})
    path=OUT/(name+'-comparison.json')
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2)+'\n')
    tmp.replace(path)
    print(report['vs'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('plot','plot-paired','summary','heldout-search-games','native','native-ppo','native-paired'))
    args=parser.parse_args()
    if args.mode=='plot':
        plot()
    elif args.mode=='plot-paired':
        plot_paired()
    elif args.mode=='summary':
        summarize()
    elif args.mode=='heldout-search-games':
        heldout_search_games()
    else:
        native({'native-ppo':'ppo','native':'mc','native-paired':'paired'}[args.mode])
