# Fumiori AI IME

**文脈に合わせて、Mozcの変換候補を並べ替えるWindows向け日本語IME。** Fumiori AI IMEは、Mozcが作った候補をローカルAIで再順位付けします。文章を自由生成する仕組みではなく、入力内容・前後文脈・AI推論をPC内で処理します。

> **未署名ビルド** — 現在の配布物は未署名ビルドです。Windowsの発行元・SmartScreen警告が出る場合があります。署名済みであるとは表示しません。コード署名については[方針](CODE_SIGNING_POLICY.md)をご確認ください。

> **最新リリース: [v2.6.0](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/tag/v2.6.0)** — ModernBERT 130M Multi-Slot Dual-Encoder と計算済み候補ベクトルを同梱した**Windows x64 フル MSI**を公開しました。旧名称を含む配布ファイル名は互換性のため維持しています。

[**公式サイト・変換デモ**](https://yama-tana.github.io/fumiori-ai-ime/) · [**フルMSIをダウンロード**](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.6.0/Yamatana-AI-IME-MOZC-Ver-2.6.0-x64.msi) · [**リリースノート**](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/tag/v2.6.0) · [**不具合報告**](https://github.com/YAMA-TANA/fumiori-ai-ime/issues)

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

## v2.6.0の主な特徴

- **ModernBERT 130M Multi-Slot Dual-Encoder を標準搭載**：文脈と候補を分離してベクトル化し、1文節あたり最大20候補と N-best 文節分割パスを統合的に再順位付けします。
- **計算済み候補ベクトルを同梱**：事前計算済みの SQLite 候補ベクトルデータベースを MSI に同梱し、ユーザー環境での初回一括ウォームアップを不要にしました。
- **ライブ変換・予測入力と読み表示ストリップ**：最新リビジョン優先の非同期ライブ推論と、スペース変換・ライブ変換の統一ランキング、見やすい読み表示ストリップを備えています。
- **数値・単位表現と専門語の補完・保護**：話し言葉の時刻・金額・小数・パーセント等の数値単位パーサーと、数値候補が非数値の同音語へ誤変換されるのを防ぐ保護ロジックを搭載しています。
- **ローカル処理**：入力、前後文脈、カスタム指示、辞書、AI推論をPC内で処理。外部AI APIへの送信やテレメトリは実装していません。
- **普段の入力を維持**：トレイからAI ON/OFF、文脈保持、文書分野、カスタム指示、CPU/GPU設定を変更できます。AI処理に失敗した際はMozcへフォールバックします。

Dual-Encoderは候補ごとに文脈を含めてモデルを再実行するCross-Encoderと異なり、文脈ベクトルを共有し、候補側の計算結果も再利用できます。実際の速度・精度はPC環境や変換内容に依存します。

## 動作環境

- Windows 10 22H2（build 19045）またはWindows 11、x64
- RAM 8GB以上（16GB推奨）、空き容量約3GB
- CPU推論に対応。対応GPUではCUDA、次にDirectMLを優先する構成です。
- インストールには管理者権限が必要です。

[システム要件](docs/SYSTEM_REQUIREMENTS_JA.md) · [モデル・GPU技術解説](docs/DISTILLATION_QUANTIZATION_AND_GPU_INFERENCE_JA.md)

## インストール

### 新しいPCにインストールする場合（推奨）

1. [**v2.6.0 フルMSI（Windows x64）**](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.6.0/Yamatana-AI-IME-MOZC-Ver-2.6.0-x64.msi)をGitHub Releaseからダウンロードします。**モデルと計算済み候補ベクトルを同梱した完全版**で、別ファイルの追加ダウンロードは不要です。
2. [リリースの `SHA256SUMS.txt`](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.6.0/SHA256SUMS.txt)とファイルのハッシュを照合し、信頼できる場合にMSIを実行して管理者権限を許可します。PowerShellでは `Get-FileHash .\Yamatana-AI-IME-MOZC-Ver-2.6.0-x64.msi -Algorithm SHA256` で確認できます。
3. インストール完了後、サインアウトまたは再起動します。サインイン後に `Win + Space` で **Fumiori AI IME** を選択してください。AIは初期ONで、通知領域からOFFにできます。

MSIの公開SHA-256：`486034E9B79837D0D55F636D1A85C783875D656C62F5D44A224FB2BCEC3363B1`

未署名ビルドです。Windowsの警告を無条件に回避せず、配布元・ハッシュを確認して判断してください。GitHub Releaseから自動ダウンロードとハッシュ検証を行う補助スクリプト [`Install-Fumiori-2.6.0.bat`](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.6.0/Install-Fumiori-2.6.0.bat) も用意しています。

### 以前のバージョンからアップグレードする場合

[同じリリース](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/tag/v2.6.0)の `Yamatana-AI-IME-MOZC-Ver-2.6.0-x64.msi` と `Upgrade-Fumiori-IME-2.6.0.bat` を同じフォルダに置いて `Upgrade-Fumiori-IME-2.6.0.bat` を実行すると、既存プロセスの停止、旧バージョンのアンインストール、v2.6.0 のインストール、ランタイム自己診断まで一括で行えます。

### アンインストール

Windowsの **設定 → アプリ → インストールされているアプリ → Fumiori AI IME → アンインストール** を選び、必要に応じてサインアウトまたは再起動してください。

## 評価結果について

過去バージョンの実際のMozc候補を用いた210例の検証では、実用正解率がMozc単体72.4%、当時のAI併用99.1%でした。**これは過去の特定データ・モデル構成での検証値であり、現行Dual-Encoderの一般的な変換精度や保証値ではありません。** モデルと検証条件が異なる数字を直接比較しないでください。現行方式の詳細は[リリースノート](RELEASE_NOTES_v2.6.0.md)と[モデルカード](MODEL_CARD.md)を参照してください。

## プライバシー・開発・ライセンス

入力内容、文脈、辞書、推論結果を外部へ送信せず、テレメトリも実装していません。**GitHubからインストーラー・モデルをダウンロードする際の通信**はGitHub側の通常のアクセスログ・プライバシーポリシーの対象です。詳しくは[PRIVACY.md](PRIVACY.md)をご覧ください。

大容量ONNXモデルはGit履歴に含めず、[model-manifest.json](model-manifest.json)と[scripts/fetch-model.ps1](scripts/fetch-model.ps1)で取得・ハッシュ検証します。Mozcの固定fork/commitは[build-config.json](build-config.json)を参照してください。

開発参加：[CONTRIBUTING.md](CONTRIBUTING.md) · セキュリティ報告：[SECURITY.md](SECURITY.md) · 独自部分のライセンス：[Apache-2.0](LICENSE) · 上流ライセンス：[NOTICE](NOTICE) / [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) · コード署名：[CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md)
