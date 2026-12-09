"""Aggregate paired scores, actual search work, risk and query cost from immutable run outputs."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/"results/search-v1"
def read(file):return json.loads(file.read_text())
def save(name,obj):
    dest=RUN/name;tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n");tmp.replace(dest)
def interval(d):
    d=np.asarray(d,dtype=float);rng=np.random.default_rng(7381)
    means=np.concatenate([d[rng.integers(len(d),size=(125,len(d)))].mean(1) for _ in range(80)])
    return list(map(float,np.quantile(means,[.025,.975])))
def stats(rows):
    d=np.array([r["score"] for r in rows])
    top=rows[int(np.argmax(d))];bot=rows[int(np.argmin(d))]
    return dict(n=len(d),mean=float(d.mean()),mean_ci=interval(d),minimum=int(d.min()),minimum_seed=bot["seed"],
                p01=float(np.quantile(d,.01)),p05=float(np.quantile(d,.05)),at_least_8000=float((d>=8000).mean()),
                maximum=int(d.max()),maximum_seed=top["seed"])
def pair(rows,base):
    b={r["seed"]:r["score"] for r in base};d=np.array([r["score"]-b[r["seed"]] for r in rows])
    return dict(n=len(d),delta=float(d.mean()),ci=interval(d),wins=int(sum(d>0)),ties=int(sum(d==0)),losses=int(sum(d<0)))
def sim(folder):
    result={}
    for f in sorted((RUN/folder).glob("*.json")):
        d=read(f)
        if "rows" not in d:continue
        b=d["batches"];s=d["summary"];n=s["n"];q=sum(r["queries"] for r in b)
        result[f.stem]=dict(**stats(d["rows"]),paired=d.get("paired"),behavior=s["avg"],long_wait_rate=s["long_wait_rate"],
            tray_stall_rate=s["tray_stall_rate"],preset=d["config"]["preset"],seconds=sum(r["total_s"] for r in b),
            search_per_game=q/n,changed_per_game=sum(r["changed"] for r in b)/n,branch_per_game=sum(r["branches"] for r in b)/n,
            max_tree_depth=max(r["deepest_tree"] for r in b),sim_decisions=sum(r["decisions"] for r in b),
            amortized_query_ms=1000*sum(r["seconds"] for r in b)/max(q,1))
    return result
def telemetry():
    dest=RUN/'telemetry.json.gz'
    records=json.loads(gzip.decompress(dest.read_bytes())) if dest.exists() else {}
    for f in (RUN/'live-telemetry').glob('*.json'):records[f.stem]=read(f)
    if records:
        tmp=dest.with_suffix('.tmp');tmp.write_bytes(gzip.compress(json.dumps(records,sort_keys=True,separators=(',',':')).encode(),mtime=0));tmp.replace(dest)
    return records

def native():
    logs=telemetry()
    result={};baseline="raw-observation-scale/best.pt"
    all_rows=[]
    for file in sorted(RUN.glob("native-*.json")):
        data=read(file)
        if isinstance(data,list):all_rows.extend((file.stem,r) for r in data)
    for label in dict.fromkeys(k for k,_ in all_rows):
        series={};rows=[r for k,r in all_rows if k==label]
        for name in dict.fromkeys(r["model"] for r in rows):
            rr=[r for r in rows if r["model"]==name]
            seeds={x["seed"] for x in rr}
            bb=[r for _,r in all_rows if r["model"]==baseline and r["seed"] in seeds
                and bool(r.get("charged"))==bool(rr[0].get("charged"))]
            local=[r for r in rows if r['model']==baseline]
            if local:bb=local
            latencies=[v for r in rr for v in r.get("bridge_ms",[])]
            tele=[logs[r['episode']] for r in rr if r['episode'] in logs]
            s=dict(**stats(rr),incorrect=sum(r["incorrect"] for r in rr),delivered=float(np.mean([r["served"] for r in rr])),
                   seconds_per_game=float(np.mean([r["seconds"] for r in rr])),long_wait_rate=float(np.mean([r["long_waits"]>0 for r in rr])),
                   mean_wait_s=float(np.mean([r["wait_s"] for r in rr])),audio=sorted(set(r["audio"] for r in rr)),
                   bridge_mean_ms=float(np.mean(latencies)),bridge_p95_ms=float(np.quantile(latencies,.95)),
                   bridge_p99_ms=float(np.quantile(latencies,.99)),
                   equivalent_lost_seconds=float(np.mean([np.maximum(0,np.ceil(np.array(r['bridge_ms'])*.06)-1).sum()/60 for r in rr])),
                   charged=rr[0].get("charged",False))
            if {r['seed'] for r in rr}.issubset({r['seed'] for r in bb}):s['paired']=pair(rr,bb)
            if all('trap_s' in r for r in rr):s['tray_stall_rate']=float(np.mean([r['trap_s']>=2 for r in rr]))
            if tele:
                q=sum(x["planner"]["queries"] for x in tele)
                s.update(visible_state_agreement=sum(x["valid"] for x in tele)/sum(x["observations"] for x in tele),
                         queries_per_game=q/len(tele),changed_per_game=sum(x["planner"]["changed"] for x in tele)/len(tele),
                         search_seconds_per_game=sum(x["planner"]["seconds"] for x in tele)/len(tele),
                         mean_search_ms=1000*sum(x["planner"]["seconds"] for x in tele)/max(1,q))
            ahead=[x['prefetch'] for x in tele if x.get('prefetch')]
            if ahead:
                s['prefetch']=dict(scheduled=sum(x.get('scheduled',0) for x in ahead),computed=sum(x.get('queries',0) for x in ahead),
                    used=sum(x.get('used',0) for x in ahead),changed=sum(x.get('used_changes',0) for x in ahead),
                    not_ready=sum(x.get('not_ready',0) for x in ahead),unmatched=sum(x.get('unmatched',0) for x in ahead),
                    background_seconds=sum(x.get('seconds',0) for x in ahead))
                pre=s['prefetch'];s['queries_per_game']=pre['used']/len(rr);s['changed_per_game']=pre['changed']/len(rr)
                s['search_seconds_per_game']=pre['background_seconds']/len(rr)
                s['mean_search_ms']=1000*pre['background_seconds']/max(1,pre['computed'])
            series[name]=s
        result[label]=series
    return result
def search_data():
    groups={}
    for folder in sorted(x for x in RUN.iterdir() if x.is_dir()):
        ss=[read(f) for f in sorted(folder.glob("shard-*.json"))]
        if not ss:continue
        n=sum(s["roots"] for s in ss)
        groups[folder.name]=dict(shards=len(ss),roots=n,episodes=sum(s["episodes"] for s in ss),
            compared_branches=sum(s["branches"] for s in ss),screen_branches=sum(s.get("screen_branches",0) for s in ss),
            puct_branches=sum(s.get("tree",{}).get("branches",0) for s in ss),
            continuation_decisions=sum(s["decisions"]+s.get("screen_decisions",0)+s.get("tree",{}).get("decisions",0) for s in ss),
            worker_seconds=sum(s["seconds"] for s in ss),crossfit_delta=sum(s["roots"]*s["crossfit_delta"] for s in ss)/n,
            half_winner_agreement=sum(s["half_agreement"] for s in ss)/n,draws=ss[0]["config"]["draws"],
            horizon=ss[0]["config"]["horizon"])
        reference=RUN/'training'/(folder.name+'-parent.json')
        if reference.exists() and all('behavior_scores' in s for s in ss):
            rows=[dict(seed=s['config']['seed']+s['shard']*s['episodes']+i,score=v) for s in ss for i,v in enumerate(s['behavior_scores'])]
            groups[folder.name]['search_behavior_vs_parent']=pair(rows,read(reference)['rows'])
    return groups
def preference_changes():
    path=RUN/'preference-audit.json'
    if not path.exists():return {}
    audit=read(path);groups={}
    for row in audit['rows']:
        old,new=row['teacher'],row['student']
        if old<28 and new<28:
            if old//4==new//4:key='same_fish_different_plate'
            elif old%4==new%4:key='same_plate_different_fish'
            else:key='different_fish_and_plate'
        elif old in (32,33) and new in (32,33):key='another_cut_or_serve'
        elif old==31 or new==31:key='wait_or_work'
        else:key='preparation_or_delivery'
        groups.setdefault(key,[]).append(row['difference'])
    return dict(roots=audit['total_roots'],changes=audit['changes'],future_samples=audit['futures'],
        mean_changed=audit['mean_changed'],changed_ci=audit['changed_ci'],
        groups={k:dict(n=len(vals),mean=float(np.mean(vals))) for k,vals in groups.items()})

def tables(result):
    lines=["# 探索と蒸留の比較","","## 探索に使った局面と計算量","",
           "| データ | 試合 | 局面 | 候補×未来 | 予備選考分岐 | PUCT反復 | 継続を含む判断数 |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,r in result['training'].items():
        lines.append(f"| {key} | {r['episodes']:,} | {r['roots']:,} | {r['compared_branches']:,} | {r['screen_branches']:,} | {r['puct_branches']:,} | {r['continuation_decisions']:,} |")
    lines+=["","## シミュレータの最終評価","",
        "| 方策 | シード数 | 平均点 | 凍結モデルとの差 [95%区間] | 最低 | 下位1% | 下位5% | 8,000点以上 | 2秒以上の待機 | トレイ詰まり | 誤配/試合 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    def ci(d):
        if not d:return "基準"
        lo,hi=d.get("ci95",d.get("ci"))
        delta=d.get("mean",d.get("delta"))
        return f"{delta:+.1f} [{lo:+.1f}, {hi:+.1f}]"
    for key in ('base','pure','search'):
        if key not in result['final']:continue
        r=result['final'][key];avg=r['behavior']
        lines.append(f"| {key} | {r['n']:,} | {r['mean']:.1f} | {ci(r['paired'])} | {r['minimum']} | {r['p01']:.1f} | {r['p05']:.1f} | {r['at_least_8000']:.2%} | {r['long_wait_rate']:.2%} | {r['tray_stall_rate']:.2%} | {avg['wrong']:.3f} |")
    if 'common_final' in result:
        lines += ['', '3方策を同じ試合だけで比較した場合の平均点。', '', '| 方策 | 共通シード数 | 平均点 | 凍結モデルとの差 [95%区間] |', '| --- | ---: | ---: | ---: |']
        for k,r in result['common_final'].items():lines.append(f"| {k} | {r['n']} | {r['mean']:.1f} | {ci(r['paired'])} |")
    lines+=["","探索ありの点差は同じシードの凍結モデルと比較した。下位分位は線形補間。トレイ詰まりは、トレイが満杯で待機以外の選択肢がない時間が合計2秒以上の試合。","","## 開発用シードでの探索予算比較","",
            "| 条件 | 試合 | 平均点差 [95%区間] | 探索/試合 | 分岐/試合 | 最大木深さ | ワーカー秒/試合 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k,r in result['development'].items():
        lines.append(f"| {k} | {r['n']} | {ci(r['paired'])} | {r['search_per_game']:.1f} | {r['branch_per_game']:.0f} | {r['max_tree_depth']} | {r['seconds']/r['n']:.3f} |")
    crossed=[(k,r) for k,r in result['confirmation'].items() if k.startswith('racing-')]
    if crossed:
        lines+=['','## 深い探索で使う方策とValue Headの確認','','| 設定 | シード数 | 平均点 | 凍結モデル単体からの差 [95%区間] |','| --- | ---: | ---: | ---: |']
        for k,r in crossed:lines.append(f"| {k} | {r['n']} | {r['mean']:.1f} | {ci(r['paired'])} |")
    lines+=["","複数シードをバッチ処理したときの経過時間を試合数で割った。単一ゲームで入力を返すまでの遅延は実機欄を見る。","","## 高速ヘッドレス実機","",
            "| 評価 | 方策 | 入力遅延計上 | シード数 | 平均点 | 凍結モデルとの差 [95%区間] | 最低 | 下位1% | 下位5% | 8,000点以上 | 誤配 | 推論・通信 p95 ms |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,variants in result['native'].items():
        for k,r in variants.items():
            label=k.replace('raw-observation-scale/best.pt','凍結モデル').replace('../search-v1/','').replace('/best.pt','')
            lines.append(f"| {name} | {label} | {'あり' if r['charged'] else 'なし'} | {r['n']} | {r['mean']:.1f} | {ci(r.get('paired'))} | {r['minimum']} | {r['p01']:.1f} | {r['p05']:.1f} | {r['at_least_8000']:.2%} | {r['incorrect']} | {r['bridge_p95_ms']:.2f} |")
    if result.get("native_online_pairs"):
        lines+=["","入力遅延を計上した同一シードでの比較。","","| 比較 | シード数 | 平均点差 [95%区間] |","| --- | ---: | ---: |"]
        for key,label in (("fast_process_vs_pure","高速実機で間に合った先読み − 探索なし"),("motor_window_vs_pure","通常速度相当の操作時間を与えた先読み − 探索なし"),("motor_window_vs_fast","通常速度相当の入力猶予 − 高速実機の入力猶予"),("fast_vs_own_proposal","高速実機の先読み − 同じ重みで探索なし"),("motor_window_vs_own_proposal","通常速度相当の先読み − 同じ重みで探索なし")):
            r=result["native_online_pairs"][key]
            lines.append(f"| {label} | {r['n']} | {ci(r)} |")
    if 'common_final' in result:
        lines+=["","## 同じ最終シードで観察した戦略","","1試合あたりの平均。仕込みは単独の切り出しを数え、追加切りは提供前に同じ魚をもう1枚切る行動を数えた。先行仕込みは切る直前にその魚の切り身が見えている未提供注文数以上だった場合。","","| 行動 | 凍結 | 蒸留後 | 対局中も探索 |","| --- | ---: | ---: | ---: |"]
        for k,label in (("delivered","提供数"),("finish","注文皿の完成"),("finish_last10","終盤10秒に完成"),("prep","単独の切り出し"),("advance_cut","提供前の追加切り"),("speculative_prep","見えている注文を超えた仕込み"),("other_refill_serves","別のネタを補充中に提供"),("wait_s","待機秒"),("trap_s","トレイが満杯で待機した秒")):
            cols=[result["common_final"][m]["behavior"][k] for m in ("base","pure","search")]
            lines.append(f"| {label} | {cols[0]:.3f} | {cols[1]:.3f} | {cols[2]:.3f} |")
    audit=result['preference_audit']
    if audit:
        lines+=["","## 独立した局面で行動を変えた内訳","",f"凍結方策で訪れた{audit['roots']:,}局面で蒸留モデルが選択を変えたのは{audit['changes']}局面。最初の行動だけを切り替え、同じ{audit['future_samples']}通りの将来注文で凍結方策を終局まで使った場合の点差を示す。","","| 変更内容 | 局面数 | 変更した手の平均点差 |","| --- | ---: | ---: |"]
        labels={'same_fish_different_plate':'魚は同じで提供先を変更','same_plate_different_fish':'提供先は同じで魚を変更','different_fish_and_plate':'魚と提供先を変更','another_cut_or_serve':'まな板で追加切りと提供を切り替え','wait_or_work':'待機と作業を切り替え','preparation_or_delivery':'仕込みの選択を変更'}
        for k,row in sorted(audit['groups'].items(),key=lambda x:-x[1]['n']):
            lines.append(f"| {labels[k]} | {row['n']} | {row['mean']:+.2f} |")
    lines+=["","chargedの試行では推論時間から算出したフレーム数だけ入力を遅らせた。並列ワーカーが同じ推論器を待つ時間は含まない。各試行のシード、結果、モデル識別子は対応するJSONにある。"]
    (RUN/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
def main():
    result=dict(preference_audit=preference_changes(),training=search_data(),development=sim("dev"),confirmation=sim("confirm"),final=sim("final"),native=native())
    if (RUN/"final/pure.json").exists() and (RUN/"final/search.json").exists():
        docs={k:read(RUN/'final'/(k+'.json'))['rows'] for k in ('base','pure','search')}
        n=min(map(len,docs.values()));ref=docs['base'][:n]
        result['common_final']={k:dict(**stats(v[:n]),paired=pair(v[:n],ref)) for k,v in docs.items()}
        metrics=result['final']['base']['behavior']
        for name,rows in docs.items():
            result['common_final'][name]['behavior']={k:float(np.mean([r[k] for r in rows[:n]])) for k in metrics}
        result['final']['search']['vs_student']=pair(docs['search'][:n],docs['pure'][:n])
        spec=read(RUN/'selection.json')
        if spec['online_sha256']==spec['reference_sha256']:proposal=docs['base']
        elif spec['online_sha256']==spec['pure_sha256']:proposal=docs['pure']
        else:proposal=read(RUN/'final/proposal.json')['rows']
        result['final']['search']['vs_proposal']=pair(docs['search'][:n],proposal[:n])
    result['latency_effects']={}
    for fixed,charged in [('native-dev-mid40','native-dev-charged'),('native-final-search','native-final-latency')]:
        f=RUN/(fixed+'.json');c=RUN/(charged+'.json')
        if not (f.exists() and c.exists()):continue
        raw=read(f);delayed=read(c)
        for model in {r['model'] for r in raw}&{r['model'] for r in delayed}:
            before=[r for r in raw if r['model']==model];seeds={r['seed'] for r in before}
            after=[r for r in delayed if r['model']==model and r['seed'] in seeds]
            if after:result['latency_effects'][fixed+' '+model]=pair(after,before)
    charged_file=RUN/'native-final-latency.json'
    clock_file=RUN/'native-final-clock.json'
    if charged_file.exists() and clock_file.exists():
        charged=read(charged_file);clock=read(clock_file);spec=read(RUN/'selection.json')
        pure=[r for r in charged if r['model']==spec['watch']['search']]
        live=[r for r in charged if r['model']==spec['watch']['search-online']]
        proposal=[r for r in charged if r['model']==spec['native_proposal']]
        if len(pure)==len(live)==len(clock)==spec['native_search_count']:
            result['native_online_pairs']={'fast_process_vs_pure':pair(live,pure),
                'motor_window_vs_pure':pair(clock,pure),'motor_window_vs_fast':pair(clock,live),
                'fast_vs_own_proposal':pair(live,proposal),'motor_window_vs_own_proposal':pair(clock,proposal)}
    save("summary.json",result);tables(result)
if __name__=="__main__":main()
