# Fumiori AI IME

**文脈に合わせて、Mozcの変換候補を並べ替えるWindows向け日本語IME。** Fumiori AI IMEは、Mozcが作った候補をローカルAIで再順位付けします。文章を自由生成する仕組みではなく、入力内容・前後文脈・AI推論をPC内で処理します。

> **未署名ビルド** — 現在の配布物は未署名ビルドです。Windowsの発行元・SmartScreen警告が出る場合があります。署名済みであるとは表示しません。コード署名については[方針](CODE_SIGNING_POLICY.md)をご確認ください。

> **最新リリース: [v2.8.0](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/tag/v2.8.0)** — CPU ONNX ModernBERT 130M＋CUDA FP16 GPT-2 並列再スコアリングと、起動約 3 倍高速化・p99 レイテンシ 46% 削減を実現した**ローカル実行版パッケージ（ZIP）**を公開しました。新規導入用フル MSI は [v2.6.0](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/tag/v2.6.0) も引き続き利用できます。

[**公式サイト・変換デモ**](https://yama-tana.github.io/fumiori-ai-ime/) · [**v2.8.0 ローカル版ZIP**](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.8.0/Fumiori-2.8.0-local.zip) · [**リリースノート (v2.8.0)**](RELEASE_NOTES_v2.8.0.md) · [**ベンチマーク (v2.8.0)**](BENCHMARK_280.md) · [**不具合報告**](https://github.com/YAMA-TANA/fumiori-ai-ime/issues)

## どんなIME？

```text
彼の顔のはな             → 鼻
庭には美しいはな         → 花
役員が稟議書をけっさい   → 決裁
オンラインで代金をけっさい → 決済
明日の天気予報はあめだ   → 雨
弟にお土産としてあめを買う → 飴
```

同じ読みでも、文脈に適した候補を先頭へ持ってくることを目指しています。候補自体はMozcが生成し、AIが失敗・停止した場合はMozcの候補順に戻ります。変換結果は文脈や候補の有無によって異なります。

![Fumiori AI IMEの変換デモ](pr-video/ai-ime-demo.gif)

## v2.8.0の主な特徴

- **ModernBERT 130M（CPU ONNX INT8）＋ GPT-2（CUDA FP16）並列再スコアリング**：CPU の Multi-Slot Dual-Encoder と GPU の軽量 `_FastGPT2`（共有プレフィックス KV キャッシュ CUDA Graph）を並列稼働させ、ネイティブ Mozc 1,028 問で **789 / 1,028**、常駐 VRAM **231 MiB** を達成しています。
- **起動約 3 倍高速化・大幅な低遅延化**：同梱 GPT-2 を `safetensors` + `sentencepiece` から直接ロードして `transformers` 起動オーバーヘッドを撤廃（GPU 準備 `15.25s → 4.2s`）。さらに `Selector.prepare()/select()` 先行並列化、長文 2 パス制御、非同期 SQLite 書き込み、キャッシュ軽量化により、p95 `42.1 → 26.6 ms`、p99 `63.6 → 34.2 ms`（タイムアウト 0 件）へ短縮しました。
- **情報理論ベース `<unk>` OOV 補正と格フレーム／表現修復**：SentencePiece 語彙外文字（異体字・記号・絵文字など）の過小 NLL を一般則で補正し、計算済み候補ベクトル（`candidate_vectors.sqlite3`）や格フレーム・数値単位・カタカナ保護と組み合わせて安定した変換を行います。
- **ライブ変換・予測入力と読み表示ストリップ**：最新リビジョン優先の非同期ライブ推論と、スペース変換・ライブ変換の統一ランキング、見やすい読み表示ストリップを備えています。
- **ローカル処理**：入力、前後文脈、カスタム指示、辞書、AI推論をPC内で処理。外部AI APIへの送信やテレメトリは実装していません。
- **普段の入力を維持**：トレイからAI ON/OFF、文脈保持、文書分野、カスタム指示、CPU/GPU設定を変更できます。AI処理に失敗した際はMozcへフォールバックします。

Dual-Encoderは候補ごとに文脈を含めてモデルを再実行するCross-Encoderと異なり、文脈ベクトルを共有し、候補側の計算結果も再利用できます。実際の速度・精度はPC環境や変換内容に依存します。詳細は [BENCHMARK_280.md](BENCHMARK_280.md) と [RELEASE_NOTES_v2.8.0.md](RELEASE_NOTES_v2.8.0.md) を参照してください。

## 動作環境

- Windows 10 22H2（build 19045）またはWindows 11、x64
- RAM 8GB以上（16GB推奨）、空き容量約3GB
- CPU推論に対応。CUDA 対応 NVIDIA GPU がある環境では GPT-2 並列再スコアリングが自動有効化されます（VRAM 約 230–300 MiB）。
- インストールには管理者権限が必要です。

[システム要件](docs/SYSTEM_REQUIREMENTS_JA.md) · [モデル・GPU技術解説](docs/DISTILLATION_QUANTIZATION_AND_GPU_INFERENCE_JA.md)

## インストール

### v2.8.0 ローカル実行版（推奨・最新）

1. [GitHub Release (v2.8.0)](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/tag/v2.8.0) から [`Fumiori-2.8.0-local.zip`](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.8.0/Fumiori-2.8.0-local.zip) と [`SHA256SUMS.txt`](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.8.0/SHA256SUMS.txt) をダウンロードし、ハッシュを照合して展開します。
2. 既存トレイを終了し、展開した `Fumiori-2.8.0` フォルダーで `.\Start-Fumiori-2.8.0.cmd` を実行します（疎通・CUDA Graph 確認は `.\Start-Fumiori-2.8.0.cmd --check-native`）。
3. まだ 2.7.5 以降の `mozc_server.exe` を導入していない環境では、必要に応じて `Switch-Mozc.ps1` または v2.6.0 フル MSI でベース IME を導入してください。

ZIP の公開 SHA-256：`5E30D456B658DC8737CFDB95533B1BB96881CF7219323DFC1AF56BF80E218598`

### 新しいPCに MSI で一括インストールする場合（v2.6.0 ベース）

1. [**v2.6.0 フルMSI（Windows x64）**](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.6.0/Yamatana-AI-IME-MOZC-Ver-2.6.0-x64.msi)をGitHub Releaseからダウンロードします。**モデルと計算済み候補ベクトルを同梱した完全版**で、別ファイルの追加ダウンロードは不要です。
2. [リリースの `SHA256SUMS.txt`](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.6.0/SHA256SUMS.txt)とファイルのハッシュを照合し、信頼できる場合にMSIを実行して管理者権限を許可します。PowerShellでは `Get-FileHash .\Yamatana-AI-IME-MOZC-Ver-2.6.0-x64.msi -Algorithm SHA256` で確認できます。
3. インストール完了後、サインアウトまたは再起動します。サインイン後に `Win + Space` で **Fumiori AI IME** を選択してください。AIは初期ONで、通知領域からOFFにできます。

未署名ビルドです。Windowsの警告を無条件に回避せず、配布元・ハッシュを確認して判断してください。

### アンインストール

Windowsの **設定 → アプリ → インストールされているアプリ → Fumiori AI IME → アンインストール** を選び、必要に応じてサインアウトまたは再起動してください。

## 評価結果について

v2.8.0 の 1,028 問ベンチマーク（保存フレームおよびネイティブ Mozc 実機）の詳細は [BENCHMARK_280.md](BENCHMARK_280.md) と [RELEASE_NOTES_v2.8.0.md](RELEASE_NOTES_v2.8.0.md) および [モデルカード](MODEL_CARD.md) を参照してください。過去バージョンの検証値と現行構成はモデル・条件が異なるため直接比較しないでください。

## プライバシー・開発・ライセンス

入力内容、文脈、辞書、推論結果を外部へ送信せず、テレメトリも実装していません。**GitHubからインストーラー・モデルをダウンロードする際の通信**はGitHub側の通常のアクセスログ・プライバシーポリシーの対象です。詳しくは[PRIVACY.md](PRIVACY.md)をご覧ください。

大容量ONNXモデルはGit履歴に含めず、[model-manifest.json](model-manifest.json)と[scripts/fetch-model.ps1](scripts/fetch-model.ps1)で取得・ハッシュ検証します。Mozcの固定fork/commitは[build-config.json](build-config.json)を参照してください。

開発参加：[CONTRIBUTING.md](CONTRIBUTING.md) · セキュリティ報告：[SECURITY.md](SECURITY.md) · 独自部分のライセンス：[Apache-2.0](LICENSE) · 上流ライセンス：[NOTICE](NOTICE) / [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) · コード署名：[CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md)
