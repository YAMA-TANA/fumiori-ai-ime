# Fumiori AI IME v2.6.0

## 主な変更点

### 130M Multi-Slot Dual-Encoder と統合ランキング
- 標準モデルを **ModernBERT 130M Multi-Slot Dual-Encoder（INT8量子化）** に更新しました。
- 計算済みの候補ベクトルデータベース（`candidate_vectors.sqlite3`）、射影ヘッド（`proj_heads.npz`）、ランキングキャリブレーション設定（`ranking_calibration.json`）を MSI に同梱し、ユーザー環境での初回一括ウォームアップを不要にしました。
- 1文節あたりの AI 評価候補数を最大 20 件へ拡張し、Mozc の `cost` / `wcost` および文節分割 N-best パス評価（`rank_paths`）を組み合わせた統合ランキングに対応しました。
- スペース変換とライブ変換の候補順位付け方針を統一しました。

### ライブ変換・予測入力・読み表示の改善
- ライブ推論ワーカーが最新の未期限リビジョンを優先処理するように改善し、高速打鍵時に古いリクエストで処理が詰まらないようにしました。
- ライブ変換時の読み表示ストリップ（`input_strip_window`）のレイアウトを改修し、文節間隔・文字間隔の調整と長い読みの左端省略表示に対応しました。
- 予測入力・ライブ変換のフォーカス挙動および Mozc パッチ（N-best 文節分割・ライブフォーカス・入力ストリップ）を更新しました。

### 補完候補と安全性ガードの強化
- 現代的な IT・ビジネス用語や複合語に加え、日本語の話し言葉による数値・単位表現（時刻・金額・小数・パーセント・日付など）を組み立てる汎用パーサーを追加しました。
- Mozc 第1候補が数値・単位表現である場合に、非数値の同音異義語へ誤変換されるのを防ぐ保護ロジック（`should_protect_numeric_mozc_top`）を追加しました。

## 配布ファイル（Windows x64）

[GitHub Release (v2.6.0)](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/tag/v2.6.0) にて、モデル同梱のオールインワン MSI を公開しています。

- [Yamatana-AI-IME-MOZC-Ver-2.6.0-x64.msi](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.6.0/Yamatana-AI-IME-MOZC-Ver-2.6.0-x64.msi) — モデル同梱フル MSI（ファイル名の Yamatana は互換性のための旧内部名です）。
- [SHA256SUMS.txt](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.6.0/SHA256SUMS.txt) — MSI の整合性検証用 SHA-256 チェックサム。
- [Upgrade-Fumiori-IME-2.6.0.bat](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.6.0/Upgrade-Fumiori-IME-2.6.0.bat) — 同じフォルダに MSI を置いて実行すると、旧バージョンのプロセス停止・アンインストール・v2.6.0 インストール・ランタイム自己診断まで一括で行います。
- [Install-Fumiori-2.6.0.bat](https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.6.0/Install-Fumiori-2.6.0.bat) — GitHub Release から MSI と `SHA256SUMS.txt` を自動取得し、ハッシュ検証のうえインストールを開始する補助スクリプトです。

MSI SHA-256: `486034E9B79837D0D55F636D1A85C783875D656C62F5D44A224FB2BCEC3363B1`

**本ビルドは未署名です。** Windows の SmartScreen 警告が表示される場合があります。配布元と SHA-256 ハッシュを確認のうえインストールしてください。インストール完了後はサインアウトまたは再起動し、`Win + Space` で **Fumiori AI IME** を選択してください。
