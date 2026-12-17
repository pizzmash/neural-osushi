"""Plot development curves and paired comparisons with the averaged parent."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT=Path(__file__).resolve().parents[1]/'results/averaged-mc'


def read(path):
    return json.loads(path.read_text())


def main():
    font=Path('/mnt/c/Windows/Fonts/meiryo.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    names={'whole':'全層・点差の蒸留','clock':'終盤の得点差','exact':'終局まで再評価＋全層',
           'archive':'過去の探索手も利用','mirror':'行動確率を更新','gain':'行動価値を推定',
           'combined':'学習済み重みの統合','terminal-all':'全局面の終局得点で追加学習'}
    colors={'whole':'#33628c','exact':'#b05b24','archive':'#317d64','terminal-all':'#8456a7'}
    selected=read(ROOT/'selection.json')
    result=read(ROOT/'result.json')
    fig,(a,b)=plt.subplots(1,2,figsize=(12,4.8),layout='constrained',width_ratios=(1.16,1))
    for key,color in colors.items():
        path=ROOT/f'{key}-32'/'curve.json'
        if not path.exists():
            continue
        points=[r for r in read(path)['curve'] if isinstance(r['step'],int)]
        a.plot([r['step'] for r in points],[r['paired']['delta'] for r in points],
               marker='o',ms=3,color=color,label=names[key])
    a.set(xlabel='勾配更新の回数',ylabel='蒸留前との平均点差',
          title='開発用512シード・探索なし')
    a.axhline(0,ls='--',color='#575f63',lw=1)
    a.legend(frameon=False,fontsize=9)
    labels=[]
    for i,(key,value) in enumerate(selected['choices'].items()):
        mode=next(name for name in names if key.startswith(name+'-'))
        labels.append(names[mode]+('（予備）' if key=='whole-8' else ''))
        delta=value['paired']
        b.plot(delta['ci'],[i,i],color='#4c7780',lw=2)
        b.scatter(delta['delta'],i,color='#315b66',s=22,zorder=2)
    i=len(labels)
    delta=result['paired']['averaged']
    labels.append('選定モデル・最終評価')
    b.plot(delta['ci'],[i,i],color='#a24624',lw=3)
    b.scatter(delta['delta'],i,color='#a24624',s=32,zorder=2)
    b.set_yticks(range(len(labels)),labels)
    b.invert_yaxis()
    b.axvline(0,ls='--',color='#575f63',lw=1)
    b.set(title='選定1,536シード・最終4,096シード',xlabel='蒸留前との平均点差（対応95%信頼区間）')
    for ax in (a,b):
        ax.grid(alpha=.16)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(ROOT/'learning.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    main()
