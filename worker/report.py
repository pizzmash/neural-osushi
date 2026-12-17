"""Summarize actual Unity results and preserve numerical serving events for transfer checks."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import statistics
import numpy as np
from experiment import ROOT, save

OUT=ROOT/"results"
def read(name):
    return json.loads((OUT/name).read_text(encoding="utf-8-sig"))

def summarize(runs):
    scores=[r["score"] for r in runs]
    return dict(n=len(runs),mean=statistics.mean(scores),median=statistics.median(scores),low=min(scores),
                high=max(scores),target=sum(s>=6500 for s in scores),served=sum(r["served"] for r in runs),
                wrong=sum(r["incorrect"] for r in runs))

def mean(runs,key):
    return statistics.mean(r[key] for r in runs)

def events(run):
    path=ROOT/run["path"]
    lines=(path/"player.log").read_text(encoding="utf-8",errors="replace").splitlines()
    delivered=[x.removeprefix("SUSHI served ").split("|") for x in lines if x.startswith("SUSHI served ")]
    dishes=[[round(float(t),3),int(plate),int(slot),int(fish),int(mark)] for t,plate,slot,fish,mark in delivered]
    with (path/"trace.csv").open() as f:
        rows=csv.DictReader(f)
        first=next(rows)
        scores=[[float(first["time"]),int(first["score"])]]
        for row in rows:
            if int(row["score"])!=scores[-1][1]: scores.append([float(row["time"]),int(row["score"])])
    if scores[-1][1]!=run["score"]: scores.append([0.,run["score"]])
    return dict(seed=run["seed"],visible=run["visible"],orders=first["orders"],dishes=dishes,scores=scores)

def build():
    fresh=read("release-held-out.json")
    frozen=fresh["policy"]
    control=fresh["control"]
    random_runs=read("release-random-seeds.json")["runs"]
    live=read("release-visible.json")
    main=read("inventory-development.json")
    if [r["seed"] for r in frozen]!=[r["seed"] for r in control]:
        raise ValueError("Unpaired inventory comparison")
    delta=np.asarray([a["score"]-b["score"] for a,b in zip(frozen,control)])
    bootstrap=np.random.default_rng(20261207).choice(delta,(10000,len(delta)),replace=True).mean(axis=1)
    ci=np.quantile(bootstrap,[.025,.975])
    groups={"観戦モデル・描画なし（連番9500～9515）":frozen,"同じ16シード・補充中の仕込みと切り切りを無効":control,
            "観戦モデル・描画なし（別の無作為32シード）":random_runs,"観戦モデル・画面あり実時間（9500～9502）":live}
    groups_stats={k:summarize(v) for k,v in groups.items()}
    compare=[]
    compact=[]
    for r in live:
        sim=next(x for x in frozen if x["seed"]==r["seed"])
        a,b=events(sim),events(r)
        compact.extend((a,b))
        same_order=a["orders"]==b["orders"]
        ev1,ev2=a["dishes"],b["dishes"]
        first_diff=next((i for i,(u,v) in enumerate(zip(ev1,ev2)) if u[1:]!=v[1:]),min(len(ev1),len(ev2)))
        compare.append(dict(seed=r["seed"],visible=r["score"],headless=sim["score"],visible_dishes=r["served"],
                        incorrect=r["incorrect"],sim_actions=sim["actions"],visible_actions=r["actions"],
                        same_first_orders=same_order,common_serving_prefix=first_diff))
    with gzip.open(OUT/"release-events.json.gz","wt",encoding="utf-8") as f: json.dump(compact,f,separators=(",",":"))
    summary=dict(groups=groups_stats,delta_mean=delta.mean(),delta_bootstrap_95=ci.tolist(),paired_transfer=compare)
    save(OUT/"release-summary.json",summary)
    text=["# 観戦モデルの評価","", "目標はゲーム内180秒で6,500点。すべて購入済みSteam版の研究用コピーで採点した。学習と開発に使ったシードは以下の最終評価から除外した。","",
          "| 条件 | 回数 | 平均点 | 中央値 | 最低～最高 | 6,500点以上 | 誤配／提供 |","|---|---:|---:|---:|---:|---:|---:|"]
    for label,s in groups_stats.items():
        text.append(f'| {label} | {s["n"]} | {s["mean"]:,.1f} | {s["median"]:,.0f} | {s["low"]:,}～{s["high"]:,} | {s["target"]}/{s["n"]} | {s["wrong"]}/{s["served"]} |')
    text+=["","[16シード・対応のある対照実験](results/release-held-out.json)・[無作為32シード](results/release-random-seeds.json)・[画面ありの結果](results/release-visible.json)","",
           "## 画面あり・実時間への移行","","| シード | 描画なし | 画面あり | 差 | 画面ありの提供／誤配 | 判断回数（描画なし／画面あり） |","|---|---:|---:|---:|---:|---:|"]
    for p in compare:
        text.append(f'| {p["seed"]} | {p["headless"]:,} | {p["visible"]:,} | {p["visible"]-p["headless"]:+,} | {p["visible_dishes"]}／{p["incorrect"]} | {p["sim_actions"]}／{p["visible_actions"]} |')
    text+=["","同じシードで初期注文を比較し、提供先・品種・得点のイベントを保存した。通常の観戦では描画フレームの実時間とゲームの受付を使う。17ミリ秒は判断を開始できる最短間隔で、実際はフレーム境界に丸められる。固定時計と自然な表示で全手順の一致は要求していない。[対応表](results/release-summary.json)・[数値イベント](results/release-events.json.gz)","",
           "## シャリ待ちと柵の最後の1切れ","",
           f'修正後の同じ16シードで、シャリ補充中に握る工程で待った時間は平均{mean(control,"make_without_rice_s"):.1f}秒から{mean(frozen,"make_without_rice_s"):.1f}秒へ変化した。同じ補充時間帯に増えた切り身は平均{mean(control,"fillets_added_during_refill"):.1f}枚と{mean(frozen,"fillets_added_during_refill"):.1f}枚。仕込みと切り切りを合わせた得点差は平均{delta.mean():+,.1f}点（同一シードでの差を再標本化した95%区間 {ci[0]:+,.0f}～{ci[1]:+,.0f}点）。',"",
           "下表は空き枠対策を追加する前の開発用6シード。各行で同じ注文を使用した。シャリなしのときに切れるネタへ移る判断と、残り1切れを追加で切る判断を別にした。","",
           "| 最短間隔 | 補充中に仕込み | 残り1切れを切る候補 | 平均点 | シャリ待ちの握り工程（秒） | 終了時の余り（枚） |","|---:|---|---|---:|---:|---:|"]
    for name in ("baseline","finish","rice","rice_finish","fast","fast_finish","fast_rice","fast_rice_finish"):
        d=main["means"][name]
        text.append(f'| {17 if name.startswith("fast") else 35} ms | {"有" if "rice" in name else "無"} | {"有" if "finish" in name else "無"} | {d["score"]:,.1f} | {d["make_without_rice_s"]:.1f} | {d["terminal_fillets"]:.1f} |')
    text+=["","17 msでシャリ待ちを仕込みに使った2候補は平均6,990点で同点。事前に並べた候補の順で切り切り有りを採用した。イカを含む切るタイプ全体の比較で、イカ単独の効果は分離していない。残り時間8秒以下、空き枠不足などでは追加仕込みを見送る。[組み合わせ比較](results/inventory-development.json)","",
           "## 何を学習したか","","実得点と誤配数を使い、注文・在庫・移動を評価する11個の係数をクロスエントロピー法で探索した。各世代8候補を同じ2シードで評価し、上位3候補から次の分布を作る。その後、固定した第2世代の候補でシャリ補充中の行動・切り切り・入力間隔を上の6シードで選んだ。観戦モデルは線形方策で、深層ニューラルネットは使用していない。","",
           "| 世代 | 8候補の平均目的値 | 最上位の目的値 |","|---:|---:|---:|"]
    train=read("menu-training.json")["curve"]
    for i,batch in enumerate(train,1):
        text.append(f'| {i} | {statistics.mean(batch["utilities"]):,.1f} | {max(batch["utilities"]):,.1f} |')
    elapsed=sum(epoch["seconds"] for epoch in train)
    text+=["",f'世代ごとに注文シードは異なる。5世代80プレイに{elapsed:.1f}秒、更新を含め毎秒{80/elapsed:.3f}プレイ、ゲーム内時間換算で実時間の{80*180/elapsed:.1f}倍。35 ms設定で毎回3,600判断なら毎秒{80*3600/elapsed:.0f}判断相当。並行実験を含むこのPCでの実測。[チェックポイントとゲーム別成績](results/menu-training.json)',"",
           "35 ms・全7種の別のモデル選択では、手作り初期値（誤配制限なし）と選出モデル（誤配制限あり）が同じ未使用16回で平均6,298.1点と6,390.0点。初期の3種モデルと8操作の方策勾配の結果も実験記録に保存した。[実験記録](EXPERIMENTS.md)・[モデル選択](results/menu-development.json)",""]
    if (OUT/"rebuilt-visible.json").is_file():
        built=read("rebuilt-held-out.json")
        again=read("rebuilt-visible.json")
        stats=summarize(built)
        changed=[(x["seed"],x["score"],y["score"]) for x,y in zip(frozen,built) if x["score"]!=y["score"]]
        text+=["## 再ビルド後の確認","",
               f'同じ方策の重みと2枠の確保を明示した最終ビルドで同じ16シードを再評価した。平均{stats["mean"]:,.1f}点、最低{stats["low"]:,}点、最高{stats["high"]:,}点、6,500点以上{stats["target"]}/16回、{stats["served"]}貫中誤配{stats["wrong"]}件。既定の観戦コマンドでシード{again["seed"]}は{again["score"]:,}点、{again["served"]}貫中誤配{again["incorrect"]}件。', "",
               "初回ビルドから得点が変わったシード（初回→再ビルド）は"+"、".join(f"{seed}（{first:,}→{second:,}）" for seed,first,second in changed)+"。再ビルド後の描画なしの繰り返しでは、9500は3回とも6,620点、9501は3回とも7,130点。9500は初回ビルドと再ビルドで残り172.185秒、まな板で次に切るか戻るかが初めて分岐した。高速操作の全ビルド・全フレームでの完全一致は確認できていない。[最終ビルドの16回](results/rebuilt-held-out.json)・[引数なしの観戦](results/rebuilt-visible.json)・[繰り返し](results/repeat-fast.json)・[実行ファイルのハッシュ](results/builds.json)",""]
        summary.update(rebuilt=stats,rebuilt_watch=dict(seed=again["seed"],score=again["score"],incorrect=again["incorrect"]),changed=changed)
        save(OUT/"release-summary.json",summary)
    if (OUT/"release-benchmark.json").is_file():
        text+=["## 観戦モデルを描画なしで実行した速度","","| 並列数 | 判断／秒 | 完了プレイ／秒 | 実時間倍率 | CPUコア相当 |","|---:|---:|---:|---:|---:|"]
        for row in read("release-benchmark.json"):
            text.append(f'| {row["workers"]} | {row["decisions_per_second"]:.1f} | {row["episodes_per_second"]:.3f} | {row["realtime_factor"]:.2f} | {row["mean_cpu_cores"]:.2f} |')
        text+=["","起動・終了込み。各ワーカーのピークメモリは約219～221 MiB。GPU使用率は機器全体の値。[生のベンチマーク](results/release-benchmark.json)",""]
    (ROOT/"RESULTS.md").write_text("\n".join(text),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False))

if __name__=="__main__": build()
