# Fumiori 2.5 Multi-Slot training plan

Keep the deployed 70M architecture and token layout unchanged. Improve the
ranking objective and training distribution, not inference model size.

## Data
- Use natural Japanese, verified same-reading contrasts, and **real Mozc
  candidates** (including independently labeled prefixes). Capture data
  must be public/consented, offline, and source-grouped. Do not log user
  keystrokes automatically. Do not train on KanaKanji HardBench or its
  variants; reserve a separate development set for selection.
- The capture input is JSONL with `source_id`, `mode` (`space` or
  `prefix`), `request` (the strict batch schema, with complete composition
  and all segments, including single-candidate slots), and `expected` (one
  gold surface per segment). This is a data contract, not an automatic
  Mozc capture utility. Sparse ranking IPC alone is insufficient.
- If gold is absent from the candidate set, retain the example for oracle
  and end-to-end evaluation, but never add it to real-candidate training.
  Missing gold is a candidate-generation failure, not a neural ranking error.
- Split by source document, reject cross-split gold/reading duplicates,
  and enforce training/development disjointness. Keep related prefix
  and full-sentence snapshots together.

## Training
Recommended first experiment: continue from the existing Multi-Slot
checkpoint, compare against the current weights using the same held-out
data. Use BF16 if available, cosine schedule, conservative LR (e.g.
2e-5 for backbone, 1e-4 heads), effective batch size 32, 2 epochs.
The revised defaults are sentence-balanced listwise loss, 0.35 hardest
slot weighting, 0.04 cosine score margin, 0.15 distillation weight.
Teacher targets that disagree with gold are excluded by default.
Prefix rows should be human-verified; do not manufacture labels using
unseen future context. Existing corpus training files remain supported.

```bash
python scripts/multislot_training_data.py --capture captures.jsonl --output capture_split
python scripts/train_70m_multislot_encoder.py --resume checkpoint --dataset natural_train.jsonl --extra-dataset capture_split/train.samples.jsonl --validation capture_split/development.samples.jsonl --output multislot25 --epochs 2 --batch-size 8 --grad-accum 4 --learning-rate 2e-5 --head-lr 1e-4 --lr-schedule cosine --validation-limit 1000 --validation-interval 200 --patience 5
```

Train two ablations: old objective (slot selection, zero margin,
zero hardest-slot weight, teacher weight 0.3, allowing teacher disagreement)
and revised objective; then compare adding real candidate captures.
The revised loss additionally balances each sentence, so the old flags are
not an exact reproduction of the old trainer. Use the original revision
for a strict baseline. Tune the ranking thresholds on real **development**
captures via `calibrate_multislot.py --runtime-capture`, never the test split.
Export ONNX and rebuild candidate embeddings for the new model identity;
never reuse 2.4.9 vectors or calibration without validation.

## Release gates
Compare old/new checkpoint with the same candidates using
`evaluate_multislot_retraining.py --runtime-capture capture_split/test.captures.jsonl`
(in addition to its required corpus holdout and model arguments). Report
candidate oracle, unchanged Mozc baseline, exact match, ambiguous-slot
accuracy, fixes and regressions. Separately compare the actual Windows
Space/live engine on frozen HardBench, normal text, verified prefixes,
typos, and warm/cold latency. No new trained model or improvement is
claimed until the data, GPU run and Windows benchmarks exist.
