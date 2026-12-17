"""Publication-style study plots from completed paired evaluations; selection and test are separate."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
RUN=Path(__file__).resolve().parents[1]/"results/search-v1"
for f in (Path("/mnt/c/Windows/Fonts/meiryo.ttc"),Path("C:/Windows/Fonts/meiryo.ttc")):
    if f.exists():
        font_manager.fontManager.addfont(str(f));plt.rcParams['font.family']=font_manager.FontProperties(fname=f).get_name();break
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,
                     "axes.edgecolor":"#a6b6c2","text.color":"#203546","savefig.facecolor":"white"})
def read(f):return json.loads(f.read_text())
def finish(ax):
    ax.set_axisbelow(True);ax.grid(axis="y",color="#dce4e9",lw=.7)
def curves():
    fig,axes=plt.subplots(2,2,figsize=(11,7.2),sharey=True,layout="constrained")
    groups=[("round1","初回の終局探索"),("round2","全合法手の予備選考を追加"),
            ("round3","探索で対局した局面から蒸留"),("round4","改善した方策から再探索")]
    baseline=read(RUN/"dev/base.json")["summary"]["mean"]
    colors={"soft":"#15748a","pair":"#cd703b","imitation":"#5955a2","imitate":"#5955a2","ranking":"#38814d","mirror":"#bd4279"}
    for ax,(group,title) in zip(axes.flat,groups):
        for f in sorted(RUN.glob(group+"-*/curve.json")):
            arm=f.parent.name.split("-",1)[1];curve=read(f)["curve"]
            ax.plot([r["epoch"] for r in curve],[r["mean"]-baseline for r in curve],marker="o",ms=3,
                    color=colors.get(arm),lw=1.7,label=arm)
        ax.axhline(0,lw=.8,color="#546674",ls="--");finish(ax);ax.set_title(title,loc="left",fontsize=11)
        ax.set_xlabel("学習エポック")
        if ax.lines and ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8,frameon=False)
    axes[0,0].set_ylabel("凍結モデルとの平均点差");axes[1,0].set_ylabel("凍結モデルとの平均点差")
    fig.suptitle("探索からの方策学習　｜　共通の開発用512シード",fontsize=16)
    fig.savefig(RUN/"learning.png",dpi=165);plt.close(fig)
def budgets():
    summary=read(RUN/"summary.json")['development']
    names=[k for k in ("short","mc","mc12","nested","puct12","puct36","puct-wide","endmc","endpuct","endwide","short40","mid40","mid80","deep65","racing","live-end","live-critical","rollout-fast") if k in summary]
    names.sort(key=lambda k:summary[k]['seconds']/summary[k]['n'])
    fig,axes=plt.subplots(1,2,figsize=(10.7,max(4,1.6+.3*len(names))),sharey=True,layout="constrained")
    for i,name in enumerate(names):
        r=summary[name];gain=r['paired']['mean'];lo,hi=r['paired']['ci95']
        color="#987344" if "puct" in name or name=="nested" else "#167d8f"
        axes[0].errorbar(gain,i,xerr=[[gain-lo],[hi-gain]],fmt='o',ms=4,color=color,capsize=2)
        axes[1].barh(i,r['seconds']/r['n'],height=.42,color=color)
    axes[0].axvline(0,color="#8a979f",ls="--",lw=1);axes[0].set_yticks(range(len(names)),labels=names)
    axes[0].set_xlabel("対応のある平均点差と95%区間");axes[1].set_xlabel("1試合あたりのワーカー秒")
    axes[0].set_title("探索なしからの改善",loc="left",fontsize=11);axes[1].set_title("探索とゲーム進行の合計",loc="left",fontsize=11)
    for ax in axes:ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle("読みの深さと計算コスト　｜　開発用シード",fontsize=16);fig.savefig(RUN/"search-cost.png",dpi=165);plt.close(fig)
def guided():
    runs=[(name,read(RUN/name/'curve.json')) for name in ('guided3','guided4') if (RUN/name/'curve.json').exists()]
    if not runs:return
    baseline=read(RUN/'dev/base.json')['summary']['mean']
    fig,(top,bot)=plt.subplots(2,1,figsize=(8.8,5.7),sharex=True,layout="constrained")
    for (name,r),color in zip(runs,('#137d90','#ab653a')):
        x=np.cumsum([f['episodes'] for f in r['curve']]);y=np.array([f['train_mean'] for f in r['curve']])
        smooth=[np.mean(y[max(0,i-3):i+1]) for i in range(len(y))]
        top.plot(x,smooth,color=color,lw=2,label=name)
        bot.plot([f['episodes'] for f in r['validation']],[f['mean']-baseline for f in r['validation']],
                 color=color,lw=1.5,marker='o',ms=4)
    top.set_ylabel("探索的に行動した試合の平均点");bot.set_ylabel("決定的方策の平均点差");bot.set_xlabel("追加の学習試合数")
    bot.axhline(0,ls='--',color='#647482',lw=.9);top.legend(frameon=False)
    for a in (top,bot):finish(a)
    fig.suptitle("探索データを併用したPPO　｜　開発用512シードで定期評価",fontsize=14)
    fig.savefig(RUN/'guided.png',dpi=165);plt.close(fig)
def distribution():
    files=[RUN/"final"/(x+".json") for x in ("base","pure","search")]
    if not all(f.exists() for f in files):return
    series=[read(f)["rows"] for f in files];n=min(map(len,series))
    fig,ax=plt.subplots(figsize=(8.8,4.6),layout="constrained")
    for rows,label,c in zip(series,("凍結Transformer","探索を蒸留したTransformer","対局中も探索"),("#80909b","#127b88","#b26836")):
        d=np.sort([r["score"] for r in rows[:n]]);ax.step(d,np.arange(1,n+1)/n,where="post",label=label,color=c,lw=2)
    ax.axvline(8000,ls=":",color="#73818e");ax.set_xlabel("得点");ax.set_ylabel("その点数以下の試合の割合")
    ax.set_title(f"最終評価の得点分布　｜　共通の未使用{n:,}シード",loc="left",fontsize=15)
    finish(ax);ax.legend(frameon=False);fig.savefig(RUN/"heldout.png",dpi=165);plt.close(fig)
def native_distribution():
    fixed=RUN/'native-final.json';charged=RUN/'native-final-latency.json';motor=RUN/'native-final-clock.json'
    if not all(p.exists() for p in (fixed,charged,motor)):return
    spec=read(RUN/'selection.json');baseline='raw-observation-scale/best.pt';pure=spec['watch']['search']
    online=spec['watch']['search-online'];proposal=spec['native_proposal']
    def scores(rows,model):
        return np.sort([r['score'] for r in rows if r['model']==model])
    def draw(ax,series):
        for values,label,color in series:
            if len(values):ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',label=label,color=color,lw=1.8)
        ax.axvline(8000,ls=':',color='#73818e');ax.set_xlabel('実機得点');finish(ax);ax.legend(frameon=False,fontsize=9)
    fixed_rows=read(fixed);charged_rows=read(charged);clock_rows=read(motor)
    fig,(left,right)=plt.subplots(1,2,figsize=(11.3,4.9),sharey=True,layout='constrained')
    draw(left,[(scores(fixed_rows,baseline),'凍結Transformer','#80909b'),(scores(fixed_rows,pure),'探索を蒸留したTransformer','#127b88')])
    draw(right,[(scores(charged_rows,proposal),'同じ重みで探索なし','#80909b'),(scores(charged_rows,online),'高速実機で間に合った先読み','#127b88'),
                (np.sort([r['score'] for r in clock_rows]),'通常速度相当の操作時間で先読み','#b26836')])
    left.set_ylabel('その点数以下の試合の割合')
    left.set_title(f"探索なし　｜　共通{spec['native_count']}シード",loc='left',fontsize=12)
    right.set_title(f"入力遅延を計上　｜　共通{spec['native_search_count']}シード",loc='left',fontsize=12)
    fig.suptitle('高速ヘッドレス実機での最終得点分布',fontsize=16)
    fig.savefig(RUN/'native-distribution.png',dpi=165);plt.close(fig)

if __name__=="__main__":curves();budgets();guided();distribution();native_distribution()
