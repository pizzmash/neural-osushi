# Windowsでの実機連携、解析、録画

数値シミュレータだけを使うときは[最初の手順](../README.md#まず1試合を評価する)に進んでください。ここでは購入済みのWindows版をローカルで実行します。リポジトリからゲームを取得することはできません。

## 準備

- Windows x64、Steam版「にぎって！お寿司」build 18604436、.NET SDK 7.0.102、Python 3.10以降とNumPyを使用します。Steamの標準インストール先で動作確認しています。Steamにログインし、ゲームのウィンドウを閉じてから開始します。
- `watch.cmd` と `record.cmd` は Codex 同梱の Windows Python があればそれを使い、なければ `py -3` を使います。後者の場合は `py -3 -m pip install "numpy>=1.25"` でWindows側のNumPyを準備します。
- Transformerの推論と動画の合成にはWSLを使います。WSL側でリポジトリのルートに移動し、[README](../README.md)の手順で `.venv` を作成します。WSL内のチェックアウトをエクスプローラー経由で開いた場合はそのディストリビューションを使います。Windowsドライブ上の場合は既定のWSLを使います。別のPythonを使う場合は、Windows側の環境変数 `SUSHI_TORCH_PYTHON` にWSL内の実行ファイルの絶対パスを指定します。

## 観戦する

プロジェクト直下のWindows PowerShellで起動します。F8で早期終了できます。

~~~powershell
.\watch.cmd --seed 9500
.\watch.cmd --architecture expanded-phase4 --seed 325358340 --mute
.\watch.cmd --architecture distilled --seed 9500
.\watch.cmd --help
~~~

公開版で引数を省略すると `expanded-phase4` で1試合プレイします。`--architecture distilled` と録画は `trajectory` を使います。`--stage 4` ではWindows側だけで実行できるPPO方策を選べます。研究用のほかの選択肢には、別途学習した重みや選定記録が必要なものがあります。`--count` で指定した数だけ連続するシードを使います。初回はインストール済みのアセンブリのハッシュを確認し、[ResearchCopy](../tools/ResearchCopy/Program.cs) が一時フォルダーに専用のコピーを作ります。コピーではランキング送信とセーブ書き込みを無効にします。[EngineBuilder](../tools/EngineBuilder/Program.cs) はそのコピーのハッシュを検証して、観測と制御を担当する自作コードを組み込みます。元のインストール先には書き込みません。対応するビルドと異なる場合は処理が停止します。

## シード照合用の記録を採取する

[シミュレータのテスト](../PLANNING-ENV.md#実機記録で検査する)はゲームを起動せずに実行できます。自分の環境で実機と比較するには、Windows Pythonで次のコマンドを順に実行します。実機記録は公開版に含まれません。既存の検証データは更新されるので、以前の結果を残す場合は別のチェックアウトを使ってください。

~~~powershell
py -3 worker/planning_capture.py --seed-native
py -3 worker/planning_capture.py --seed-policies
py -3 worker/planning_capture.py --seed-trim
py -3 worker/planning_capture.py --seed-openings
py -3 worker/planning_seed_checks.py
py -3 worker/planning_seed.py --case planning-seed-trim 325358340 --steps 50
~~~

最初の2つのコマンドでは `stage-4` で8試合ずつ、`--seed-trim` では `expanded-phase4` で4試合を採取します。`--seed-trim` には上記のWSL推論環境が必要です。`--seed-openings` は手元のログから初期注文を集計します。最後のコマンドでは、採取した試合の開始時計と操作を使って50手後の局面を再現できます。新しい試合の生ログは `captures/cadence/` に保存されます。ログのフォルダー名を指定すれば、観測された注文や在庫をシミュレータに渡さずに再生できます。

~~~powershell
py -3 worker/planning_seed.py --log "captures/cadence/<試合ID>/player.log" --steps 50
~~~

実時間の観戦では描画や入力の遅れで結果が変わります。フレーム単位の比較には60Hz固定の収録を使います。学習用の中間チェックポイント、実機の生ログ、録画素材は個々の試行で生成されます。過去の生ログを集計する研究スクリプトには別途データが必要です。

## 実装を確認する

[Inspect](../tools/Inspect/Program.cs) はローカルのアセンブリを読み、メタデータや呼び出し関係を調べるツールです。たとえば注文管理に関係するメンバー名を確認できます。

~~~powershell
$game = Join-Path ${env:ProgramFiles(x86)} 'Steam\steamapps\common\Make it! Sushi'
$dll = Join-Path $game 'Make_it_Sushi_Data\Managed\Assembly-CSharp.dll'
dotnet run --project tools/Inspect -- $dll members 'Takoyaki_OrderManager'
~~~

[Live](../tools/Live/Program.cs) はローカルのゲームウィンドウを対象にした画面計測とキー入力の補助ツールです。通常の観戦やシード再現には不要です。

## 録画する

Windows側にOBS StudioとNode.js 22以降を用意します。WSL側にはOpenCV、Pillow、FFmpeg、ffprobe、H.264 NVENC対応の環境とWindowsフォントが必要です。録画では専用のOBSインスタンスを起動し、対象ウィンドウとゲーム音を収録します。

~~~powershell
.\record.cmd --seed 9500
~~~

ゲームのみの映像と判断の解説を付けた映像を `captures/seed-videos/` に出力します。[録画・再編集の詳細](../.agents/skills/sushi-seed-video/SKILL.md)に必要な設定と再生方法をまとめています。
