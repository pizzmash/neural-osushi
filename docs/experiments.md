# 学習と検証の再現手順

## 公開範囲

自作の数値計算・学習・評価コード、比較用の重み、最終蒸留の教師データ、結果の集計と、[実機連携・解析・録画ツール](native.md)を収録しています。[実機と局面を照合](../PLANNING-ENV.md#実機記録で検査する)するときは各自の環境で数値記録を作成します。ゲーム本体や素材、実行ファイル、録画、実機の生ログ、キャッシュ、大量の途中モデルは含みません。

検証環境は Linux / WSL、Python 3.10.11、NumPy 1.25.2、PyTorch 2.0.1 です。評価と短い学習はCPUで動作します。並列学習は Linux の fork を使用します。本格的な学習と Oracle の探索は CUDA を前提にしています。補助的な描画スクリプトを使う場合だけ Matplotlib が必要です。乱数シードを揃えても、浮動小数点演算や使用機器により僅差の行動順位は変わり得ます。

## 乱数方式と過去の実験

通常は[実機シードに対応した抽選](../PLANNING-ENV.md)が有効です。ここに掲載した既存のスコア、蒸留、Oracle の実験は旧方式で実施しました。過去の実験を再計算するときは、以下のコマンドを実行するシェルで `export SUSHI_SIMULATOR_MODE=legacy` を先に実行してください。実機方式へ戻すには `unset SUSHI_SIMULATOR_MODE` を実行します。`evaluate.py` では1回ごとに `--mode legacy` または `--mode unity` で指定することもできます。

## 小さな学習実験

リポジトリのルートで実行してください。既存の公開モデルを変更せず、別の小さな実験を開始します。

```sh
python worker/train_tokens.py --arch transformer --name demo --device cpu \
  --workers 1 --batch 8 --imitation-batches 1 --updates 1 --evaluate-every 1
```

出力先は `results/token-policy-v1/demo/`。再実行時は別の名前を指定します。これは初期の行動空間で模倣とPPOを一巡させる動作確認です。最終モデルはそぎ切り直後の判断も扱います。

## ソースを読む順番

| 内容 | 主なファイル |
|---|---|
| 数値環境と合法手 | [planning_env.py](../worker/planning_env.py) |
| 観測表現と方策 | [token_state.py](../worker/token_state.py) ・ [token_policy.py](../worker/token_policy.py) ・ [fresh_trim_policy.py](../worker/fresh_trim_policy.py) |
| 並列試行、模倣とPPO | [token_rollout.py](../worker/token_rollout.py) ・ [train_tokens.py](../worker/train_tokens.py) |
| 拡張環境での全層更新 | [expanded_strategy_study.py](../worker/expanded_strategy_study.py) |
| モンテカルロ探索とモデル間の判断差 | [expanded_mc_study.py](../worker/expanded_mc_study.py) ・ [paired_policy_search.py](../worker/paired_policy_search.py) |
| 待機と低得点の診断 | [phase1_replay.py](../worker/phase1_replay.py) ・ [phase2_search.py](../worker/phase2_search.py) |
| 複数手探索と最終蒸留 | [phase3_search.py](../worker/phase3_search.py) ・ [phase4_fit.py](../worker/phase4_fit.py) |
| 通常推論と完全情報探索 | [evaluate.py](../worker/evaluate.py) ・ [oracle_search.py](../worker/oracle_search.py) |

各段階の研究スクリプトは当時の実験条件を保持しています。過去の全試行を前提とする分析には非同梱の中間データが必要です。以下の手順は公開版のファイルを起点にしています。大規模な再計算は別のクローンで実施してください。

## 蒸留の評価と再学習

親モデルは expanded-paired です。最終評価には 211500000 から連続する9,216シードを使いました。[分割条件](../results/expanded-strategy/phase4/protocol.json) はモデル選定前に固定しました。既存の親子モデルを再評価するには次を実行します。

```sh
python worker/phase4_final.py
python worker/phase4_behavior.py
```

最終段階を再学習する場合は、作業用に新しく取得したリポジトリで、次のように結果ディレクトリを別名で保存し、入力だけを戻します。元の学習結果は `phase4-reference` に残ります。

```sh
set -eu
d=results/expanded-strategy/phase4
test ! -e "$d-reference"
mv "$d" "$d-reference"
mkdir "$d"
for f in data.json anchors.npz labels.npz protocol.json; do
  cp "$d-reference/$f" "$d/"
done
python worker/phase4_fit.py
python worker/phase4_final.py
```

`labels.npz` は探索で選んだ判断、`anchors.npz` は従来の良い振る舞いを保つための例です。モデル選定には開発用1,152試合と選定用3,840試合を使います。学習し直したモデルのハッシュは元の公開モデルと異なる場合があります。Oracle は下記の通り、公開時の重みに固定しています。

## Oracle の再現

集計済みデータから HTML を再生成するだけなら `python worker/oracle_report.py` で完了します。探索から再実行する場合は、公開時の重みを変更していないクローンで以下を実行してください。

```sh
python worker/oracle_search.py pilot
python worker/oracle_audit.py pilot
python worker/oracle_search.py test --workers 6
python worker/oracle_transfer.py
python worker/oracle_finish.py
python worker/oracle_audit.py test
python worker/oracle_report.py
```

- 予備24試合と本評価384試合を分離。通常の推論とOracleは同じ初期状態を使い、24判断ごとに16候補を終局まで評価します。2周目は1周目の手順を保持しながら再探索します。
- 各分岐が固有の抽選状態を持ちます。通常AIとの間で皿の完成順が変わったのは297試合、同じ抽選番号でもネタの組み合わせが変わったのは175試合でした。
- 仮の未来を使う対照は、各区間で候補間に共通の乱数を1通りだけ与えます。現実の観測に合わせて順位を再評価します。通常探索で可能な最良値を表すものではありません。
- 改善した306試合の最初の判断差から未来を12通りずつ引き直し、最初の一手と後続の順位変更を分けて検証しました。信頼区間は試合単位で対応差を1万回再抽出して計算します。
- 終盤の補足実験では残り7秒以内を幅48、深さ最大9で探索しました。表示中の注文だけで平均+8.33点。そこに未来情報を加えた追加効果は+0.73点でした。
