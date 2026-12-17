"""Render progress directly from checkpoints, including the switch of validation cohorts."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager,ticker
ROOT=Path(__file__).resolve().parents[1]/"results/token-policy-v1"
FONT=Path("/mnt/c/Windows/Fonts/meiryo.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams.update({"axes.unicode_minus":False,"axes.spines.right":False,"axes.spines.top":False,
                     "axes.edgecolor":"#b3c0cc","text.color":"#172b3b","axes.labelcolor":"#334958",
                     "xtick.color":"#486070","ytick.color":"#486070","savefig.facecolor":"white"})
fig,ax=plt.subplots(2,1,figsize=(10.4,6.8),sharex=True)
fig.subplots_adjust(left=.095,right=.97,top=.84,bottom=.15,hspace=.37)
fig.text(.095,.95,"PPOの学習曲線",size=19,weight="bold")
names=[("transformer-without","Transformer  確率なし","#00739b","o"),
       ("transformer-with","Transformer  確率あり","#bd5827","s"),
       ("mlp-without","拡張MLP  確率なし","#6a53a3","^")]
for name,label,color,mark in names:
    for suffix,offset in (("",0),("-long",2304)):
        file=ROOT/(name+suffix)/"progress.json"
        if not file.exists():continue
        doc=json.loads(file.read_text())
        batch=doc["batch"]
        records=[r for r in doc["curve"] if r["kind"]=="ppo"]
        if not records:continue
        x=np.array([offset+r["update"]*batch for r in records])
        values=[r["mean"] for r in records]
        # Do not smooth across a restart from an earlier validation winner.
        sm=[np.mean(values[max(0,i-3):i+1]) for i in range(len(x))]
        ax[0].plot(x,sm,color=color,lw=2.,label=label if not suffix else None)
        v=doc["validation"]
        if v:
            xs=[offset+r["update"]*batch for r in v]
            ys=[r["paired_delta"] for r in v]
            if suffix:
                xs=[offset]+xs;ys=[doc["initial_dev_mean"]-doc["reference_mean"]]+ys
            ax[1].plot(xs,ys,color=color,marker=mark,ms=4.4,lw=1.5)
for a in ax:
    a.grid(axis="y",color="#dfe6eb",linewidth=.8)
    a.axvline(2304,ls=":",lw=1.1,color="#627481")
    a.tick_params(length=0,pad=6)
    a.set_axisbelow(True)
ax[1].axhline(0,lw=1,color="#354958",ls="--")
ax[0].set_title("探索ありの学習試合   ｜   バッチ平均点の直近4回平均",loc="left",size=11)
ax[1].set_title("探索なしの検証試合   ｜   同じシードの第4段階MLPとの平均点差",loc="left",size=11)
ax[0].set_ylabel("平均点");ax[1].set_ylabel("点差")
ax[1].set_xlabel("累計PPO試合数")
ax[1].xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
fig.legend(*ax[0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.09,.925),
           ncol=3,frameon=False,fontsize=9,borderaxespad=0)
fig.text(.095,.035,"縦線で第1段階の最良モデルから再開。検証は前半96シード、後半192シード。最終テストは含まない。",size=9,color="#526675")
fig.savefig(ROOT/"learning-curve.png",dpi=152)
plt.close(fig)
extra=ROOT/"transformer-extended/progress.json"
if extra.exists():
    doc=json.loads(extra.read_text())
    cohort=doc["reference_mean"]
    xs=[9984]+[9984+r["update"]*doc["batch"] for r in doc["validation"]]
    ys=[doc["initial_dev_mean"]-cohort]+[r["paired_delta"] for r in doc["validation"]]
    fig,axis=plt.subplots(figsize=(8.4,3.1))
    fig.subplots_adjust(left=.10,right=.96,top=.8,bottom=.28)
    axis.plot(xs,ys,color="#00739b",marker="o")
    axis.axhline(ys[0],ls=":",color="#667581",label="継続前のTransformer")
    axis.axhline(0,color="#354958",ls="--",label="第4段階MLP")
    axis.set_ylim(min(0,min(ys))-2,max(ys)+4)
    axis.grid(axis="y",color="#e1e7ea")
    axis.set_ylabel("平均点差")
    axis.set_xlabel("累計PPO試合数")
    axis.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    axis.set_title("追加学習   ｜   同じ384シードでの第4段階MLPとの平均点差",loc="left",size=12)
    axis.legend(loc="lower left",ncol=2,frameon=False,fontsize=8)
    fig.savefig(ROOT/"learning-extension.png",dpi=150)
    plt.close(fig)

if (ROOT/"raw-observation/progress.json").exists():
    fig,(early,later)=plt.subplots(1,2,figsize=(10.8,4.1),gridspec_kw={"width_ratios":[1.45,1]})
    fig.subplots_adjust(left=.09,right=.97,top=.74,bottom=.22,wspace=.24)
    fig.text(.09,.94,"直接観測で学ぶ方策の検証曲線",size=18,weight="bold")
    for prefix,label,color,marker in (("raw-observation","Transformer  確率なし","#00739b","o"),
            ("raw-forecast","Transformer  確率あり","#bd5827","s"),("raw-mlp","拡張MLP  確率なし","#6a53a3","^")):
        for suf,offset,axis in (("",0,early),("-long",3072,early),("-30k",9984,later),("-scale",30144,later)):
            f=ROOT/(prefix+suf)/"progress.json"
            if not f.exists():continue
            doc=json.loads(f.read_text())
            x=[offset+r["update"]*doc["batch"] for r in doc["validation"]]
            y=[r["paired_delta"] for r in doc["validation"]]
            if "initial_dev_mean" in doc:
                x=[offset]+x;y=[doc["initial_dev_mean"]-doc["reference_mean"]]+y
            if x:axis.plot(x,y,marker=marker,color=color,lw=1.8,ms=4.5,label=label if not suf else None)
    early.axvline(3072,ls=":",lw=1,color="#84939d")
    if (ROOT/"raw-observation-scale/progress.json").exists(): later.axvline(30144,ls=":",lw=1,color="#84939d")
    for a,title in ((early,"同一の学習予算で比較"),(later,"確率なしTransformerの追加学習")):
        a.axhline(0,color="#354958",ls="--",lw=1)
        a.set_title(title,loc="left",size=10.5)
        a.grid(axis="y",color="#dfe6eb")
        a.set_xlabel("累計PPO試合数")
        a.xaxis.set_major_locator(ticker.MaxNLocator(5))
        a.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    early.set_ylabel("第4段階MLPとの平均点差")
    fig.legend(*early.get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.085,.90),
               ncol=3,frameon=False,fontsize=9,borderaxespad=0)
    fig.text(.09,.038,"各段階の選定用シードで測定（256 → 192 → 384 → 768）。蒸留3,072試合は横軸に含まない。",size=9,color="#526675")
    fig.savefig(ROOT/"raw-learning-curve.png",dpi=155)
    plt.close(fig)

summary=ROOT/"strategy-outcome.json"
if summary.exists():
    outcome=json.loads(summary.read_text())
    if "final2048" in outcome:
        data=outcome["final2048"]
        fig,(left,right)=plt.subplots(1,2,figsize=(10.6,3.9))
        fig.subplots_adjust(left=.09,right=.96,top=.75,bottom=.2,wspace=.22)
        fig.text(.09,.93,"未使用2,048シードの得点分布",size=17,weight="bold")
        models=[("stage-4","第4段階MLP","#71838b"),(outcome["selection"]["mlp"],"拡張MLP","#755a9a"),
                ("raw-observation-30k/best.pt","Transformer  3万","#cd6e38"),
                (outcome["selection"]["transformer"],"観戦用Transformer","#00739b")]
        for name,label,color in models:
            hist=data["arms"][name]["histogram"]
            points=np.array(sorted((int(k),v) for k,v in hist.items()))
            xs=points[:,0];ys=np.cumsum(points[:,1])*100/data["n"]
            for axis in (left,right):
                start=6500 if axis is right else 6980
                axis.step(np.r_[start,xs],np.r_[0,ys],where="post",label=label,color=color,lw=1.7)
        left.set(xlabel="得点",ylabel="その得点以下の試合（%）",ylim=(-2,102),title="全試合")
        right.set(xlabel="得点",ylim=(-.2,10.2),xlim=(6500,7460),title="下位10%の拡大")
        for axis in (left,right):
            axis.grid(axis="y",color="#e0e6eb")
            axis.xaxis.set_major_locator(ticker.MaxNLocator(5))
        fig.legend(*left.get_legend_handles_labels(),ncol=4,frameon=False,loc="upper left",bbox_to_anchor=(.08,.895),fontsize=9)
        fig.savefig(ROOT/"score-distribution.png",dpi=150)
        plt.close(fig)
