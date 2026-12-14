# Fumiori AI IME 2.8.0 ローカル版

2.7.6 とは別フォルダー（`Fumiori-2.8.0`）で動作する高速化リリース。ONNX 130M・GPU GPT-2（`rinna/japanese-gpt2-small`）・Mozc サーバーバイナリ・設定・ユーザー辞書は 2.7.5 / 2.7.6 と共通。2.7.5 以降の `mozc_server.exe` を既に適用済みの環境では、Mozc の再切り替えなしでそのままトレイだけ 2.8.0 に切り替えられる。

## 変更点（2.7.6 → 2.8.0）

1. **`transformers` 非依存の高速ダイレクト起動（[cuda_selector.py](ranker/cuda_selector.py)）**
   - 同梱 GPT-2（`model.safetensors` + `spiece.model`）起動時に HuggingFace `transformers` のインポートを完全にスキップし、`safetensors` + `sentencepiece`（`_SentencePieceAdapter`）から直接 `_FastGPT2` を構築する。
   - GPU 初期化＋CUDA Graph ウォームアップ時間を **約 13.4–15.2 秒 → 3.6–5.0 秒（約 3 倍高速）** へ短縮した。
   - 外部 `FUMIORI_GPT_DIR` で GPT-2 以外の `model_type` を指定した場合は従来どおり `transformers` を遅延インポートして自動対応する。
2. **軽量 FP16 GPT-2 実装と統合共有プレフィックス KV キャッシュ CUDA Graph（[cuda_selector.py](ranker/cuda_selector.py)）**
   - `_FastGPT2` により事前転置済み連続重み、`F.gelu(..., approximate="tanh")`、`F.cross_entropy` を直接実行。
   - 共有プレフィックス（最大 `MAX_KV=48`）の KV キャッシュと行ごとのプレフィックス長に対応する統合 CUDA Graph（`prefill_graphs` + `suffix_graphs`）を導入し、同一文脈候補群の冗長な再計算を削減。
   - グラフ形状ごとのピン留め H2D バッファ、トークン化・短文プロンプトの LRU キャッシュ、および操作系統ごとの初回のみウォームアップ（`warmup_runs=2`）を実装。
3. **CPU/GPU 並列実行のオーバーラップ改善（[parallel.py](ranker/parallel.py), [cuda_selector.py](ranker/cuda_selector.py)）**
   - `Selector.prepare()` / `select()` 分離により、CPU 側の ModernBERT 候補判定を待たずに GPU 側のビーム探索・主要候補スコアリングを先行完了させ、最終合流時の待機時間を最小化。
4. **GPU 並列稼働時の長文 2 パス制御（[onnx_dual_encoder_ranker.py](ranker/onnx_dual_encoder_ranker.py)）**
   - GPU 並列ジョブが有効な 9 文節以上の長文では、CPU 側 ModernBERT の条件付き 2 パス再推論をスキップ（`twopass_gpu_max_segments = 8`）し、GPU の全文脈ジョイント選択に委ねることでテールレイテンシ（p95 / p99）を大幅短縮。
   - CPU 単体モード（GPU 無効時）では従来どおり全文節長で 2 パス再推論を維持する。
5. **SQLite 非同期書き込み・キャッシュ高速化・CPU 側マイクロ最適化**
   - [persistent_embedding_store.py](ranker/persistent_embedding_store.py)：ユーザー埋め込みストアの非同期バッチ書き込み（read-your-own-writes 保証＋終了時フラッシュ）、インメモリ既知語インデックス、読み取り専用バンドル DB の `cache_size=-65536` / `temp_store=MEMORY` を導入。
   - [onnx_dual_encoder_base.py](ranker/onnx_dual_encoder_base.py)：バンドル DB ミスキャッシュ（`_bundled_misses`）、`fugashi` 形態素分割キャッシュ、RAM 候補キャッシュ上限拡大（65,536 件）、決定論的ランクの高速早期判定。
   - [ranker.py](ranker/ranker.py)：`ResponseCache` のキー生成を `json.dumps` からタプルキーへ置換し、`copy.deepcopy` を軽量構造クローン（`_clone_response`）へ置換。
   - [scoring.py](ranker/scoring.py), [multislot.py](ranker/multislot.py), [protocol.py](ranker/protocol.py)：定数ホイスティング・トリガー文字事前判定・トークナイザ LRU キャッシュ・UTF-8 長さ事前ガードを追加。
6. **単体テスト追加（[test_v280_speed.py](tests/test_v280_speed.py)）**
   - 非同期 SQLite ストアの整合性、`ResponseCache` の独立クローン、高速化スコアラーの等価性、`_SentencePieceAdapter` の特殊トークン処理、長文 2 パスゲートの 5 テストを追加（全 41 件合格）。

## 起動と確認

既存のトレイを終了し、このフォルダーで次を実行する：

~~~powershell
.\Start-Fumiori-2.8.0.cmd
~~~

接続・CUDA Graph・C++ クライアント疎通確認（一時プロファイル・専用パイプ使用）：

~~~powershell
.\Start-Fumiori-2.8.0.cmd --check-native
~~~

2.7.6 に戻す場合はトレイを終了し、隣の `Fumiori-2.7.6\Start-Fumiori-2.7.6.cmd` を起動する。`Fumiori-2.7.5` および `Fumiori-2.7.6` はそのまま保持されている。

## 検証結果

詳細は [BENCHMARK_280.md](BENCHMARK_280.md) を参照。

- **GPU 起動・ウォームアップ**：`15.25 s`（2.7.5） / `~13.4 s`（2.7.6 初期）→ **`4.2–6.3 s`**（単体 `3.57 s`、約 **3 倍高速**）
- **保存フレーム（1,028 問 / 1,044 リクエスト）**：
  - 精度：`770`（2.7.5）→ `780`（2.7.6 初期）→ **`781 / 1028`**（`space: 157, hard: 345, fresh: 279`、GPU タイムアウト **0 件**）
  - 処理時間（mean / p50 / p95 / p99）：`18.70 / 15.20 / 42.10 / 63.64 ms`（2.7.5）→ **`13.38 / 11.58 / 26.57 / 34.21 ms`**（p95 **-36.9%**、p99 **-46.2%**）
- **ネイティブ Mozc 実機（`build/session275.exe`, 1,028 問）**：`780`（2.7.5）→ `787`（2.7.6）→ **`789 / 1028`**（**+2 純増**：AJIMEE `144→145`, HardBench `370→370`, fresh `273→274`）
- **GPU 常駐 VRAM（`memory_allocated`）**：**`231.4 MiB`**（低 VRAM を維持）
