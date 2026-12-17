# neural-osushi

「にぎって！お寿司」のスコアアタックを題材に、限られた時間で仕込みと提供の順番を学ぶ強化学習プロジェクトです。**シャリが尽きる前に何を出すか、補充中に何枚切るか、残り数秒でどの皿を完成させるか**を、注文・在庫・時間の関係から学習します。

学習済みモデルの評価と局面の再現は独立した数値環境で動き、Steam、Unity、GPU は不要です。購入済みのWindows版に接続して観戦・解析・録画するための自作ツールも収録しています。ゲーム本体や素材、録画は含みません。ゲームの開発元・販売元とは関係のない個人研究です。

## まず1試合を評価する

Linux または WSL 上の Python 3.10 で動作を確認しています。

```sh
git clone https://github.com/pizzmash/neural-osushi.git
cd neural-osushi
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python worker/evaluate.py --seed 317200344
```

既定のモデルは `expanded-phase4` です。上の例では **7,750点・75貫・誤配0** になりました。出力は JSON です。以前の実験と同じ抽選・入力時刻で評価するには `--mode legacy` を付けます。同じシードで以前の8,200点・80貫・誤配0を再現できます。

```sh
# 同じ32試合で新旧モデルを比較
python worker/evaluate.py --model expanded-phase4 --seed 317200000 --count 32
python worker/evaluate.py --model trajectory --seed 317200000 --count 32

# 重みのハッシュ、1試合の再現、保存済みの得点内訳を検証
python -m unittest discover -s tests -v
```

比較できるモデルは `trajectory`、`expanded-ppo`、`expanded-mc`、`expanded-paired`、`expanded-phase4`。CUDA を使う場合は `--device cuda` を追加します。

## 実機シードの局面を再現する

既定でSteam build 18604436の1人用スコアアタックと同じ乱数列を使います。シードだけで最初の4皿が決まります。その後は、皿の完成順やシャリを補充する時刻によって、次の抽選に使う乱数が変わります。

~~~sh
# シード9500の初期注文。NumPyだけで実行できます
python worker/planning_seed.py --seed 9500

# 実機の開始時計を指定し、学習済みモデルで50手進める
python worker/evaluate.py --seed 325358340 --scene-start-frame 5004 --steps 50

# シード9500で行動IDを5手指定する
python worker/planning_seed.py --seed 9500 --scene-start-frame 4824 --actions 20 0 32 4 32
~~~

2つ目の例では50手後が3,719フレームで2,860点です。`--steps 50` を省くと138手で8,440点になります。3つ目の例では538フレームで140点です。実機の初回入力時のシーン時計は読み込み時間などで変わります。省略時は過去の観測値から推定します。

初期4皿は1,514種のシードで一致しました。毎フレームの数値記録がある385試合では初期と後続を合わせて9,768皿、乱数を計測した20試合では566時点の内部状態4語が一致しました。開始時計がある53試合では、同じ方策を動かして6,483回の判断と最終得点を再現できました。

[行動列・実機ログ・Pythonからの再現](PLANNING-ENV.md) · [抽選表と重複制限](ORDER-PLANNING.md) · [実機との照合方法](PLANNING-ENV.md#実機記録で検査する)

## Windowsで観戦・録画する

観戦は既定で `expanded-phase4`、録画には `trajectory` を使います。購入済みのSteam版と別途ツールの準備が必要です。研究用コピーではランキング送信とゲームのセーブ書き込みを無効にしています。実機の記録は手元の `captures/` に保存します。

~~~powershell
.\watch.cmd --seed 9500
.\watch.cmd --architecture expanded-phase4 --seed 325358340 --mute
.\record.cmd --seed 9500
~~~

[セットアップ・解析・観戦](docs/native.md) · [録画と再編集](.agents/skills/sushi-seed-video/SKILL.md)

## 未来の注文が分かると、どこまで伸びるか

以下の学習・探索結果は旧方式（`legacy`）で測定した値です。同じ384シードを使い、通常の方策と、未来の乱数状態を利用できる研究用の探索器（Oracle）を比較しました。既存の注文列を固定せず、皿の完成順が変われば、その時点の注文に応じて次の抽選も変わります。

![384試合の得点分布。通常方策とOracleの比較](docs/scores.svg)

| 方策 | 平均得点 | 下位5% | 最高 | 8,000点以上 |
|---|---:|---:|---:|---:|
| expanded-phase4 | 7,720.4 | 7,510 | 8,200 | 7 / 384 |
| 表示中の注文だけで終盤を探索 | 7,728.7 | 7,510 | 8,200 | 8 / 384 |
| Oracle・1周 | 7,822.3 | 7,580 | 8,200 | 34 / 384 |
| Oracle・2周 | **7,833.2** | **7,580** | 8,200 | **39 / 384** |

2周目までの平均差は **+112.8点**（対応のある95%信頼区間 +103.8～+121.7点）。Oracle は改善前の手順も保持するため、基準を下回らない設計です。探索範囲は有限で、理論上限は分かりません。改善した手を別の未来で再評価すると、最初の一手だけの変更は平均 −7.0点でした。通常の方策に移すには複数の未来での検証が重要です。

[Oracleの集計](results/expanded-strategy/oracle/test/summary.json) · [試合別データ](results/expanded-strategy/oracle/test/audit.json) · [対話式レポート](results/expanded-strategy/oracle/report.html)

## 学習の流れ

1. **観測と方策**　注文皿、食材、共通資源、まな板などを14個のトークンで表現します。Transformer が各合法手の優先度と局面の価値を推定します。
2. **模倣学習とPPO**　教師の行動を学び、終局までの得点を使って全層を更新します。比較実験にはランダム初期化と重み平均も含めています。
3. **探索と蒸留**　異なる行動を共通の将来乱数で比較し、有望な判断を学習します。既に優れた判断を保つため、元の方策に近づける例も混ぜます。
4. **未使用シードで評価**　学習・選定・最終評価を分けます。最終モデルは98,146パラメータで、推論時の探索は不要です。

最終蒸留の独立評価9,216試合では、親モデルの平均7,714.8点から7,717.2点に改善しました。対応差は +2.45点（95%信頼区間 +1.00～+3.88点）。上の384試合とは評価シードが異なります。

[再現手順と公開範囲](docs/experiments.md) · [最終評価](results/expanded-strategy/phase4/result.json) · [学習曲線・比較表](results/expanded-strategy/phase4/report.html) · [モデルとデータのSHA-256](results/checksums.json)

HTML レポートはリポジトリを取得してからブラウザで直接開けます。外部サーバーは不要です。
