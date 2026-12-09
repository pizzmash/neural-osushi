# neural-osushi

「にぎって！お寿司」のスコアアタックを題材に、限られた時間で仕込みと提供の順番を学ぶ強化学習プロジェクトです。**シャリが尽きる前に何を出すか、補充中に何枚切るか、残り数秒でどの皿を完成させるか**を、注文・在庫・時間の関係から学習します。

この公開版は独立した数値環境で動きます。学習済みモデルの評価に Steam、Unity、GPU は不要です。ゲーム本体、素材、録画、実機の操作・解析ツールは含みません。ゲームの開発元・販売元とは関係のない個人研究です。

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

既定のモデルは `expanded-phase4` です。上の例では **8,200点・80貫・誤配0** になりました。出力は JSON です。実機で同じシードを使っても、注文列や得点が一致するとは限りません。

```sh
# 同じ32試合で新旧モデルを比較
python worker/evaluate.py --model expanded-phase4 --seed 317200000 --count 32
python worker/evaluate.py --model trajectory --seed 317200000 --count 32

# 重みのハッシュ、1試合の再現、保存済みの得点内訳を検証
python -m unittest discover -s tests -v
```

比較できるモデルは `trajectory`、`expanded-ppo`、`expanded-mc`、`expanded-paired`、`expanded-phase4`。CUDA を使う場合は `--device cuda` を追加します。

## 未来の注文が分かると、どこまで伸びるか

同じ384シードを使い、通常の方策と、未来の乱数状態を利用できる研究用の探索器（Oracle）を比較しました。既存の注文列を固定せず、皿の完成順が変われば、その時点の注文に応じて次の抽選も変わります。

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
