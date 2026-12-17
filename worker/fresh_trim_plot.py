"""Plot greedy scores on the development games, separately from the final test."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker

ROOT=Path(__file__).resolve().parents[1]/'results/fresh-trim'


def read(path):
    return json.loads((ROOT/path).read_text())


def series(name):
    data=read(name+'/curve.json')
    lengths={}
    for item in data['curve']:
        lengths[item['phase']]=max(lengths.get(item['phase'],0),item['step'])
    return [((lengths.get('demo',0) if r['phase']=='ppo' else 0)+r['step'],r['mean']) for r in data['dev']]


def main():
    font=Path('/mnt/c/Windows/Fonts/meiryo.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    fig,(left,right)=plt.subplots(1,2,figsize=(11.6,4.3),layout='constrained',width_ratios=(1.2,1))
    colors=['#17628a','#cb681d']
    for name,label,col in [('scratch','教師なしPPO',colors[0]),('guided','模倣・分岐比較＋PPO',colors[1]),
                           ('curriculum','模倣の探索率を漸減＋PPO','#257e60')]:
        seq=series(name)
        x,y=zip(*seq)
        left.plot([it*128 for it in x],y,color=col,label=label,lw=2)
        if name=='scratch' and (ROOT/'scratch-long/curve.json').exists():
            x2,y2=zip(*series('scratch-long'))
            offset=read('scratch/curve.json')['best']['step']
            left.plot([(offset+it)*128 for it in x2],y2,color=col,lw=2)
    dev=read('dev-reference.json')
    left.axhline(dev['mean'],label='trajectory',color='#393e43',ls='--',lw=1.4)
    left.set(title='開発用256シード・探索なしの学習曲線',xlabel='学習試合数',ylabel='平均得点（点）')
    left.xaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    left.set_ylim(0,8000)
    left.legend(loc='lower right',fontsize=8,frameon=False)
    sel=read('selection.json')['candidates']
    labels={'scratch':'教師なし・初期','scratch-long':'教師なし・継続','guided':'模倣＋PPO',
            'refine':'低学習率PPO','search-fit':'過去の探索で学習','self-fit':'自分の局面で学習',
            'selective-fit':'点差のある手で学習','averaged':'近接した重みの平均','greedy-fit':'試合得点で最終調整'}
    labels['curriculum']='探索率を漸減して学習'
    for i,row in enumerate(sel):
        d=row['paired']
        right.plot(d['ci'],[i,i],color='#227b69',lw=2)
        right.scatter(d['delta'],i,color='#227b69',s=29,zorder=2)
    right.set_yticks(range(len(sel)),[labels[r['model'].split('/')[0]] for r in sel])
    right.axvline(0,color='#393e43',ls='--',lw=1.2)
    right.invert_yaxis()
    right.set(title='選定用1,024シード・同じ試合での比較',xlabel='trajectory との平均点差（95%信頼区間）')
    for ax in (left,right):
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.18)
    fig.savefig(ROOT/'learning.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    main()
