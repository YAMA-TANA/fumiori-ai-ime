# Fumiori AI IME v2.4.3-beta

Windows x64 向けの未署名プレリリースです。改善版 Multi-Slot v2（tuned_full）を MSI に同梱しています。

## 入力ストリップ

ライブ変換中に、キャレットの近くに入力ストリップを表示します。ひらがなの読み、未完成のローマ字、変換済み部分の境界、最後に入力した文字、直近4キー、次に Backspace で消える文字を入力に合わせて更新します。画面下端では上側に移動します。

## 日英混在入力

- 日本語の途中に「GitHub Actions」などの英語名を入力し、文全体を未確定のまま編集できます。
- `canyousendmethefile` などの空白なしの英文は、Tab で分割候補を表示します。
- `ai` のような入力では `AI` と日本語を候補に残し、入力箇所の前後に直接つながる語を順位付けに使います。

## インストール

新規インストールは Windows x64 用 MSI を実行します。既存の Fumiori AI IME を入れ替える場合は、MSI、`SHA256SUMS.txt`、`Install-Fumiori-MultiSlot.bat`、`install-multislot.ps1` を同じフォルダーに置き、`.bat` を実行して管理者権限を許可してください。`.bat` は MSI のハッシュを確認し、旧版をアンインストールしてから新版をインストールします。

インストール後は案内に沿ってサインインし直すか再起動し、`Win + Space` から Fumiori AI IME を選択します。
