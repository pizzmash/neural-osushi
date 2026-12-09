"""Render a self-contained local research report; no server or remote assets."""
import json
from oracle_audit import OUT, read

ROOT = OUT/'test'
PAGE = """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>未来の注文を知ると、何点伸びるか</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f6f1;color:#192f35;font:15px/1.7 system-ui,'Yu Gothic',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:44px 24px 70px}h1,h2,h3,p{margin:0 0 12px}h1{font-size:clamp(24px,3.6vw,38px);letter-spacing:-.035em}h2{font-size:21px}h3{font-size:16px}
small,.note,footer{color:#54656a;font-size:13px}header{margin-bottom:24px}
.label{color:#087460;font-weight:700;font-size:12px;letter-spacing:.12em;margin-bottom:8px}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}section,.tile{border:1px solid #dce2dc;background:#fff;border-radius:14px;padding:22px;margin-bottom:18px;min-width:0}
.tile strong{display:block;font-size:32px;line-height:1.5}.accent{background:#103e3a;color:white}.accent small{color:#d5eee9}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;padding:8px 11px;border-bottom:1px solid #e4e9e5;font-size:14px}th{font-size:12px;background:#f3f6f3;color:#4c5c61}
th:first-child,td:first-child{text-align:left}tr.focus{color:#006a5a;font-weight:700;background:#eff9f5}table+p,.scroll+p{margin-top:12px}
.tools{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:baseline}select,input{background:#fff;padding:7px 10px;font:inherit;border:1px solid #b5c8c4;border-radius:7px;color:#194841;max-width:100%}
.chart{display:flex;gap:8px;align-items:end;height:200px;border-bottom:1px solid #bcc8c7;margin-top:16px}
.pair{flex:1;display:flex;gap:2px;align-items:end;height:100%;justify-content:center}.bar{width:40%;position:relative;min-width:7px;background:#8c9fae;border-radius:3px 3px 0 0}.bar+i{background:#087d6a}
.bar b{position:absolute;top:-21px;left:50%;transform:translateX(-50%);font:12px system-ui;color:#233c43}
#axis{display:flex;gap:8px;margin-bottom:15px}#axis div{flex:1;text-align:center;font-size:12px}
#detail{padding:14px;background:#f1f7f4;border-radius:8px;margin:12px 0}#seeds{max-height:370px}#seeds th{position:sticky;top:0}#seeds tr:hover{background:#f2f8f6}
button{font:inherit;color:#006d60;font-weight:600;padding:0;border:0;background:none;cursor:pointer;text-decoration:underline}
@media(max-width:720px){main{padding:22px 12px}.grid{grid-template-columns:1fr;gap:0}.tile,section{padding:15px}.tile strong{font-size:26px}.plot{min-width:670px}h2{font-size:18px}}
</style><main><header><div class="label">NEURAL OSUSHI　/　ORACLE 実験</div>
<h1>未来の注文を知ると、何点伸びるか</h1>
<div id="cohort"></div></header><div class="grid" id="cards"></div>
<section><div class="tools"><h2>得点分布</h2><select id="arm" aria-label="比較する方策"></select></div>
<div id="legend"></div><div class="scroll"><div class="plot"><div class="chart" id="bars"></div><div id="axis"></div></div></div>
<div class="scroll" id="distribution"></div>
<p class="note">棒の上は試合数。横軸は100点幅の下端。下位5%は5パーセンタイル。区間は同じシードの差を試合単位で1万回再抽出した95%信頼区間。</p></section>
<section><h2>どこで点差がついたか</h2><p id="split"></p><div class="scroll" id="profile"></div>
<p class="note">提供は終了直前の未加点分も含みます。シャリ待ちには補充に合わせて選択を保留した時間を含みます。入力ロックは操作を待った分だけを集計。往復時間などと重なるため、各列は単純に合算できません。</p></section>
<section><h2>Oracleの手順から分かったこと</h2><div id="observations"></div></section>
<section><h2>未来の情報と探索量を分けて考える</h2><div id="learning"></div>
<p class="note">探索は24判断ごとに16候補。方策が出した合法手の順位を一部変え、終局得点で選択。仮の未来は各区間で共通の乱数を1通り使用。Oracleは実際の乱数状態から分岐し、従来の手順も保持します。予測の誤りによる損失があるため、両者の差がそのまま未来情報の価値とは限りません。</p>
<p class="note">終盤の追加実験は残り7秒以内の最初の判断から、幅48・最大9手で提供とまな板の操作を比較。表示済みの皿に限る条件では仮の乱数で計画し、新しい皿には計画中は触れません。計画実行後は通常AIに戻ります。最高到達例は有効な手順の最高値を試合ごとに保持したもので、理論上限や通常プレイの保証値ではありません。</p></section>
<section><h2>シード別に判断を確認</h2><div class="tools"><input id="filter" type="search" placeholder="シードで絞り込み" aria-label="シードで絞り込み"><select id="sort" aria-label="並び順"><option value="gain">改善幅が大きい順</option><option value="low">通常AIの低得点順</option><option value="high">最高到達点順</option></select></div>
<div id="detail"></div><div class="scroll" id="seeds"></div></section>
<footer>独立シミュレータ内の研究用評価。注文列の固定、実機起動、追加学習は行っていません。結果はシミュレータの抽選と時間処理に依存します。</footer></main>
<script>
const [d,rows]=__DATA__, names={base:'expanded-phase4',blind:'仮の未来・1周',oracle:'Oracle・1周',refined:'Oracle・2周',visible:'通常AI＋終盤の既知注文',future:'通常AI＋終盤の未来情報',best:'Oracle＋終盤探索の最高到達例'};
const $=id=>document.getElementById(id),fmt=(v,n=1)=>v.toLocaleString('ja-JP',{minimumFractionDigits:n,maximumFractionDigits:n}),sg=(v,n=1)=>(v>0?'+':'')+fmt(v,n),ci=p=>p.ci.map(x=>sg(x)).join(' ～ '),a=d.arms,b=a.base,N=b.n,D=d.pairs['refined-base'];
const tab=(head,body,focus=-1)=>'<table><thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+body.map((r,i)=>'<tr class="'+(i===focus?'focus':'')+'">'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
$('cohort').textContent='独立環境　／　共通の未使用シード '+rows[0].seed+' ～ '+rows[N-1].seed+'　／　各 '+N+' 試合';
$('cards').innerHTML=[['通常AIの平均',fmt(b.mean),'探索なし・重み固定'],['Oracle 2周の平均',fmt(a.refined.mean),D.wins+' 試合で改善、'+D.ties+' 試合で同点'],['対応のある平均差',sg(D.delta),'95%区間　'+ci(D)]].map(([key,v,s],i)=>'<div class="tile '+(i===2?'accent':'')+'">'+key+'<strong>'+v+' 点</strong><small>'+s+'</small></div>').join('');
const keys=Object.keys(names);
$('arm').innerHTML=keys.slice(1).map(k=>'<option value="'+k+'">'+names[k]+'</option>').join('');
$('arm').value='refined';
function draw(){
const k=$('arm').value, all=Object.values(a).flatMap(x=>x.quantiles),bins=[];
for(let m=Math.floor(Math.min(...all)/100)*100;m<=Math.max(...all);m+=100)bins.push(m);
const f=bins.map(m=>['base',k].map(i=>rows.filter(r=>r[i].score>=m&&r[i].score<m+100).length)),top=Math.max(...f.flat());
$('bars').innerHTML=f.map(v=>'<div class="pair">'+v.map(n=>'<i class="bar" style="height:'+(n*84/top)+'%"><b>'+(n||'')+'</b></i>').join('')+'</div>').join('');
$('axis').innerHTML=bins.map(m=>'<div>'+m+'</div>').join('');
$('legend').innerHTML='<span style="color:#647d90">■ 通常AI</span>　<span style="color:#087d6a">■ '+names[k]+'</span>';
$('distribution').innerHTML=tab(['方策','平均','平均差','最低','下位5%','中央値','最高','8,000以上'],keys.map(i=>{let v=a[i],q=v.quantiles;return [names[i],fmt(v.mean),i==='base'?'—':sg(v.mean-b.mean),q[0],fmt(q[2],0),q[4],q[8],v.over8000+' ('+fmt(v.over8000*100/N)+'%)']}),keys.indexOf(k));
const v=a[k].avg,w=b.avg;
$('split').textContent=names[k]+' の平均差 '+sg(v.score-w.score)+' 点の内訳は、加点済みの提供分が '+sg((v.paid-w.paid)*70)+' 点、完成ボーナスが '+sg(v.bonus_points-w.bonus_points)+' 点です。';
const metrics={deliveries:'提供数（貫）',paid:'加点済み（貫）',bonus:'加点済みの完成数',bonus_points:'完成ボーナス（点）',unpaid:'時間切れ未加点（貫）',late_bonus:'最後の10秒の完成加点回数',advance:'表示需要を超えた仕込み（枚）',dry_cuts:'シャリ切れ中の切り身（枚）',leftover:'終了時の切り身（枚）',same_fish:'同一ネタの連続提供（回）',waits:'明示的な待機（秒）',rice:'シャリ待ち（秒）',nori:'海苔待ち（秒）',lock:'補充による入力ロック待ち（秒）',empty_time:'切らずに往復・そぎ切りを除く（秒）',wrong:'誤配（貫）'};
$('profile').innerHTML=tab(['1試合あたり','通常AI',names[k],'差'],Object.keys(metrics).map(i=>[metrics[i],fmt(w[i],3),fmt(v[i],3),sg(v[i]-w[i],3)]));
}
$('arm').onchange=draw;draw();
const t=d.transfer.all,x=d.totals,p=d.pairs;
const old=b.avg,neo=a.refined.avg;
const expiry=70*(old.unpaid-neo.unpaid)+100*(old.pending_bonus-neo.pending_bonus);
$('observations').innerHTML='<p><b>時間切れによる取りこぼしが減りました。</b> 提供済みでも加点が間に合わなかった貫数と完成ボーナスを点数に換算すると、取りこぼしの減少分は平均 '+fmt(expiry)+' 点。最後の10秒に加算された完成ボーナスも '+fmt(old.late_bonus,2)+' 回から '+fmt(neo.late_bonus,2)+' 回に増えています。</p><p><b>仕込みの総量はほぼ同じでした。</b> 切った総数は '+fmt(old.cuts,2)+' → '+fmt(neo.cuts,2)+' 枚。シャリ切れ中に切った枚数が '+fmt(old.dry_cuts,2)+' → '+fmt(neo.dry_cuts,2)+' 枚に増え、終了時の残りは '+fmt(old.leftover,2)+' → '+fmt(neo.leftover,2)+' 枚に減りました。直近の注文に必要な数を超える仕込みも減っています。</p><p>最後のシャリで皿を完成させた割合は '+fmt(100*old.last_complete/old.last_rice)+'% → '+fmt(100*neo.last_complete/neo.last_rice)+'%。これらは選ばれた手順での傾向で、各行動の効果を単独で測った値ではありません。</p>';
$('learning').innerHTML='<p>2周目の追加効果は平均 <b>'+sg(p['refined-oracle'].delta)+' 点</b>。通常AIと比べて皿の完成順が変わったのは '+x.changed_order+' 試合、同じ抽選順でもネタの組み合わせが変わったのは '+x.changed_ticket+' 試合でした。</p><p>改善した '+t.n+' 局面で最初の判断差から未来を12通りずつ引き直すと、最初の一手だけ変更した平均差は <b>'+sg(t.first.delta)+' 点</b>（95%区間 '+ci(t.first)+'）。後続の順位変更も使うと '+sg(t.plan.delta)+' 点でした。</p><p>通常AIで終盤に表示済みの注文を探索した効果は <b>'+sg(p['visible-base'].delta)+' 点</b>（95%区間 '+ci(p['visible-base'])+'）。この探索で未来の注文も使う追加効果は '+sg(p['future-visible'].delta)+' 点でした。</p>';
const fish=['マグロ','サーモン','イカ','ウニ','イクラ','エビ','イワシ'],move=i=>i<28?fish[Math.floor(i/4)]+'を皿'+(i%4+1)+'へ':i<31?fish[i-28]+'を仕込む':['待機','まな板から戻る','切り身を切る'][i-31];
function detail(r){
let f=r.first,o=r.orders,s='<b>シード '+r.seed+'　通常AI → Oracle 2周　'+sg(r.gain,0)+' 点</b><br>';
if(f)s+='開始 '+fmt(f.seconds)+' 秒、シャリ '+f.rice+' 貫分。最初の判断差は「'+move(f.base)+'」→「'+move(f.refined)+'」です。'+(f.board>=0?'まな板は'+fish[f.board]+'。':'');
else s+='2周目まで通常AIと同じ手順です。';
if(o.example)s+='<br>更新 '+o.first_different+' 回目の注文　'+o.example.map(t=>'皿'+(t[1]+1)+'〔'+t[2].map(i=>fish[i]).join('・')+'〕').join(' → ');
$('detail').innerHTML=s;
}
function show(){
let v=$('filter').value.trim(),mode=$('sort').value,m=rows.filter(r=>String(r.seed).includes(v)).sort((r,q)=>mode==='gain'?q.gain-r.gain:mode==='low'?r.base.score-q.base.score:q.best.score-r.best.score);
$('seeds').innerHTML=tab(['シード','通常AI','仮の未来','Oracle 1周','Oracle 2周','2周の差','既知注文・終盤','最高到達'],m.map(r=>['<button data-seed="'+r.seed+'">'+r.seed+'</button>',r.base.score,r.blind.score,r.oracle.score,r.refined.score,sg(r.gain,0),r.visible.score,r.best.score]));
if(m.length)detail(m[0]);else $('detail').textContent='該当するシードがありません。';
}
$('seeds').onclick=e=>{if(e.target.dataset.seed)detail(rows.find(r=>r.seed===Number(e.target.dataset.seed)))};
$('filter').oninput=show;$('sort').onchange=show;show();
</script></html>"""


def render():
    rows = read(ROOT/'audit.json')
    data = json.dumps([read(ROOT/'summary.json'),rows],ensure_ascii=False,separators=(',',':'))
    (OUT/'report.html').write_text(PAGE.replace('__DATA__',data),encoding='utf-8')


if __name__=='__main__':
    render()
