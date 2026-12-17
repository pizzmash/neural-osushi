"""Plot training and compare freely chosen actions on the same held-out simulator seeds."""
from collections import Counter
import math
import numpy as np

from experiment import save
from planning_env import END_FRAME,PlanningEnv
from simulator_ppo import RUN,PARENT,model_path,read_json


def behavior(name,weights,parent,seeds,expected):
    totals=Counter()
    e=PlanningEnv(record_events=True)
    initial_scores=[]
    for i,seed in enumerate(seeds):
        e.reset(seed)
        while e.frame<END_FRAME:
            ids,x=e.candidates(len(weights)-1)
            action=ids[int((np.tanh(x@weights[:-1])@weights[-1]).argmax())]
            totals["decisions"]+=1
            if len(ids)>1:
                base=ids[int((np.tanh(x@parent[:-1])@parent[-1]).argmax())]
                totals["multi_choice"]+=1
                totals["different_from_parent"]+=int(base!=action)
            if action in (32,33) and e.stock[7]>0:
                totals["wet_board_choices"]+=1
                totals["wet_continue"]+=int(action==33)
            if action==31:totals["wait_choices"]+=1
            if 28<=action<=30:totals["prep_choices"]+=1
            e.step(action)
        assert e.points==expected[i],(name,seed,e.points,expected[i])
        totals["wrong"]+=e.wrong
        totals["delivered"]+=e.deliveries
        for t,kind,points in e.journal:
            if kind=="points":
                totals[f"awards_{points}"]+=1
                if t>=165:totals["last15_points"]+=points
        initial_scores.append(e.points)
    per_game={k:v/len(seeds) for k,v in totals.items()}
    return dict(mean=float(np.mean(initial_scores)),per_game=per_game,
         different_from_parent_fraction=totals["different_from_parent"]/totals["multi_choice"],
         continue_when_rice_fraction=totals["wet_continue"]/max(1,totals["wet_board_choices"]))


def chart(training):
    from reportlab.lib import colors
    import pypdfium2 as pdfium
    from reportlab.graphics import renderPDF,renderSVG
    from reportlab.graphics.shapes import Drawing,Line,String,Circle
    from reportlab.graphics.charts.lineplots import LinePlot
    parent=np.mean(training["parent_dev"])
    dev=[(0,float(parent))]+[(r["training_episodes"],r["development_mean"]) for r in training["curve"] if "development_mean" in r]
    rollout=[(r["training_episodes"],r["rollout_mean"]) for r in training["curve"]]
    total=dev[-1][0]
    ymin=50*math.floor((min(y for _,y in dev+rollout)-15)/50)
    ymax=50*math.ceil((max(y for _,y in dev+rollout)+15)/50)
    d=Drawing(820,420)
    d.add(String(57,388,"Full-network PPO in the independent simulator",fontName="Helvetica-Bold",fontSize=21))
    d.add(String(58,366,"Mean game score",fillColor=colors.HexColor("#374151"),fontSize=12))
    chart=LinePlot();chart.x=66;chart.y=67;chart.width=720;chart.height=260
    chart.data=[rollout,dev,[(0,float(parent)),(total,float(parent))]]
    chart.xValueAxis.valueMin=0;chart.xValueAxis.valueMax=total;chart.xValueAxis.valueSteps=[0,1536,3072,4608,6144,7680,9216]
    chart.yValueAxis.valueMin=ymin;chart.yValueAxis.valueMax=ymax;chart.yValueAxis.valueStep=50
    chart.yValueAxis.visibleGrid=True;chart.yValueAxis.gridStrokeColor=colors.HexColor("#e2e8f0")
    for axis in (chart.xValueAxis,chart.yValueAxis):
        axis.labels.fontSize=10;axis.strokeColor=colors.HexColor("#74808b")
    palette=["#bc7746","#17638f","#555d63"]
    for i,col in enumerate(palette):
        chart.lines[i].strokeColor=colors.HexColor(col);chart.lines[i].strokeWidth=2 if i<2 else 1
    chart.lines[2].strokeDashArray=[4,4];d.add(chart)
    for stage in training["stages"]:
        ep=training["curve"][stage["iteration"]-1]["training_episodes"]
        x=66+720*ep/total; y=67+260*(np.mean(stage["dev_scores"])-ymin)/(ymax-ymin)
        d.add(Circle(x,y,3.8,fillColor=colors.HexColor(palette[1]),strokeColor=colors.white))
        d.add(String(x,y+9,"S"+str(stage["stage"]),textAnchor="middle",fontName="Helvetica-Bold",fontSize=9))
    for x,col,label in zip((76,340,558),palette,("On-policy training (192 games)","Greedy validation (128 seeds)","Imitation starting policy")):
        d.add(Line(x,346,x+21,346,strokeColor=colors.HexColor(col),strokeWidth=2))
        d.add(String(x+26,342,label,fontSize=10))
    d.add(String(425,25,"Training episodes",textAnchor="middle",fontSize=12))
    svg=renderSVG.drawToString(d)
    (RUN/"learning-curve.svg").write_bytes(("\n".join(line.rstrip() for line in svg.splitlines())+"\n").encode("utf-8"))
    with pdfium.PdfDocument(renderPDF.drawToString(d)) as document:
        document[0].render(scale=1.6).to_pil().save(RUN/"learning-curve.png")


def tail_example(test):
    scores3=np.array(test["stage-3"]["scores"])
    index=int(scores3.argmin());seed=960000+index;details={}
    for stage in (3,4):
        w=np.loadtxt(model_path(stage),delimiter=",")
        e=PlanningEnv();e.reset(seed);waits=seconds=run=longest=0
        while e.frame<END_FRAME:
            ids,x=e.candidates(len(w)-1)
            a=ids[int((np.tanh(x@w[:-1])@w[-1]).argmax())]
            before=e.frame
            e.step(a)
            if a==31:
                waits+=1;seconds+=(e.frame-before)/60;run+=1;longest=max(longest,run)
            else:
                run=0
        assert e.points==test[f"stage-{stage}"]["scores"][index]
        details[stage]=dict(score=e.points,waits=waits,seconds_in_wait=seconds,max_consecutive_waits=longest)
    return dict(seed=seed,selection="Lowest stage-3 score on the fresh test cohort",models=details)


if __name__=="__main__":
    training=read_json(RUN/"learning.json");test=read_json(RUN/"holdout.json")
    chart(training)
    parent=np.loadtxt(PARENT,delimiter=",")
    seeds=test["seeds"][:256]
    stats={"parent":behavior("parent",parent,parent,seeds,test["parent"])}
    for stage in (1,2,3):
        weights=np.loadtxt(model_path(stage),delimiter=",")
        stats[str(stage)]=behavior(str(stage),weights,parent,seeds,test["stages"][str(stage)]["scores"])
    save(RUN/"behavior.json",dict(seeds=seeds,models=stats))
    if (RUN/"counterfactual.json").exists():
        cf=read_json(RUN/"counterfactual.json");beg,end=cf["test_range"]
        seeds=list(range(beg,beg+256));models={}
        for stage in (3,4):
            w=np.loadtxt(model_path(stage),delimiter=",")
            models[stage]=behavior(str(stage),w,parent,seeds,cf["test"][f"stage-{stage}"]["scores"])
        save(RUN/"refinement-behavior.json",dict(seeds=seeds,models=models,tail=tail_example(cf["test"])))
