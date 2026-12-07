"""Precompute the read-only candidate vector dictionary for a Multi-Slot release."""

from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ranker.onnx_dual_encoder_base import OnnxDualEncoderIMEReranker, _model_fingerprint
from ranker.persistent_embedding_store import PersistentEmbeddingStore


def packaged_vector_count(model: Path, dictionary: Path) -> int:
    if not dictionary.is_file():
        return 0
    key = ":".join(_model_fingerprint(path) for path in (
        model, model.with_name("proj_heads.npz"), model.with_name("tokenizer.json"),
    ))
    store = PersistentEmbeddingStore(dictionary, key, read_only=True)
    try:
        if not store.enabled:
            return 0
        with sqlite3.connect(dictionary.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
            complete = db.execute("PRAGMA user_version").fetchone()[0] == 1
        db.close()
        return store.count() if complete else 0
    finally:
        store.close()


_PARTICLE_SUFFIXES = ("を", "が", "は", "に", "で", "の", "と", "も", "へ")
_SURU_SUFFIXES = ("する", "した", "して", "し", "される", "された")


def _extract_from_path(path: Path):
    suffix = path.suffix.lower()
    with path.open(encoding="utf-8") as source:
        if suffix == ".json":
            data = json.load(source)
            if isinstance(data, dict):
                for row in data.values():
                    if isinstance(row, dict) and "candidates" in row:
                        yield from row["candidates"]
                    elif isinstance(row, list):
                        for item in row:
                            if isinstance(item, str):
                                yield item
                            elif isinstance(item, dict) and "word" in item:
                                yield item["word"]
            elif isinstance(data, list):
                for item in data:
                    if isinstance(item, str):
                        yield item
                    elif isinstance(item, dict) and "candidates" in item:
                        yield from item["candidates"]
        elif suffix == ".jsonl":
            for line in source:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                for slot in row.get("slots", ()):
                    for cand in slot.get("candidates", ()):
                        if isinstance(cand, str) and cand:
                            yield cand
                        elif isinstance(cand, dict):
                            word = cand.get("surface") or cand.get("text")
                            if word:
                                yield word
        else:
            for line in source:
                word = line.strip()
                if word and not word.startswith("#"):
                    yield word


def vocabulary(
    path: Path,
    mozc_directory: Path | None,
    limit: int,
    *,
    expand_particles: bool = False,
    expand_limit: int = 15_000,
    extra_vocab: list[Path] | None = None,
):
    top_mozc: list[str] = []
    if mozc_directory is not None:
        cost_by_surface = {}
        for source in sorted(mozc_directory.glob("dictionary[0-9][0-9].txt")):
            with source.open(encoding="utf-8") as entries:
                for entry in entries:
                    parts = entry.rstrip("\n").split("\t", 4)
                    if len(parts) < 5:
                        continue
                    reading, left, right, cost, surface = parts
                    if surface:
                        cost_val = int(cost)
                        cost_by_surface[surface] = min(cost_val, cost_by_surface.get(surface, cost_val))
        if not cost_by_surface:
            raise ValueError(f"No Mozc dictionary entries in {mozc_directory}")
        top_mozc = heapq.nsmallest(limit, cost_by_surface, key=lambda word: (cost_by_surface[word], word))
        yield from top_mozc
        if expand_particles and expand_limit > 0:
            expanded_count = 0
            for surface in top_mozc:
                if expanded_count >= expand_limit:
                    break
                if len(surface) < 1 or len(surface) > 8 or surface.isascii():
                    continue
                expanded_count += 1
                for p in _PARTICLE_SUFFIXES:
                    yield surface + p
                if len(surface) >= 2 and all("\u4e00" <= ch <= "\u9fff" for ch in surface):
                    for s in _SURU_SUFFIXES:
                        yield surface + s
    if path is not None and path.is_file():
        yield from _extract_from_path(path)
    for extra in extra_vocab or ():
        if extra.is_file():
            yield from _extract_from_path(extra)


def _encode_with_torch_cuda(
    checkpoint: Path,
    onnx_model: Path,
    words: list[str],
    batch_size: int,
    store: PersistentEmbeddingStore,
    verify_ranker: OnnxDualEncoderIMEReranker,
) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    backbone = AutoModel.from_pretrained(checkpoint, dtype=dtype, local_files_only=True).to(device).eval()
    rt_tok = verify_ranker.tokenizer
    rt_tok.enable_truncation(max_length=24)
    with np.load(onnx_model.with_name("proj_heads.npz"), allow_pickle=False) as heads:
        w = torch.from_numpy(heads["candidate_head_weight"].astype(np.float32)).to(device)
        b = torch.from_numpy(heads["candidate_head_bias"].astype(np.float32)).to(device)

    def encode_batch(batch: list[str]) -> np.ndarray:
        encodings = rt_tok.encode_batch(batch)
        input_ids = torch.tensor([e.ids for e in encodings], dtype=torch.long, device=device)
        attention_mask = torch.tensor([e.attention_mask for e in encodings], dtype=torch.long, device=device)
        with torch.inference_mode():
            hidden = backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            normed = F.layer_norm(pooled, (pooled.shape[-1],))
            proj = F.linear(normed, w, b)
            proj = F.normalize(proj, dim=-1)
        return proj.cpu().numpy().astype(np.float32)

    # Verify numerical alignment against the ONNX artifact on representative Japanese surfaces.
    sample = ["消化", "消火", "原稿を", "校正した", "距離を", "測る", "決裁", "決済"]
    pt_vecs = encode_batch(sample)
    ort_vecs = verify_ranker.encode_texts(sample, max_length=24)
    min_cos = float((pt_vecs * ort_vecs).sum(axis=1).min())
    threshold = 0.96 if "int8" in onnx_model.name.lower() else 0.995
    if min_cos < threshold:
        raise ValueError(f"PyTorch/ONNX candidate embedding mismatch: min cosine={min_cos:.4f} < {threshold}")
    print(f"Verified PyTorch CUDA vs ONNX candidate alignment: min cosine={min_cos:.5f}", flush=True)

    for start in range(0, len(words), batch_size):
        batch = words[start:start + batch_size]
        vectors = encode_batch(batch)
        if not np.isfinite(vectors).all():
            raise ValueError("Candidate encoder returned non-finite vectors")
        store.put_many(batch, vectors)
        done = min(start + batch_size, len(words))
        if done % (batch_size * 32) == 0 or done == len(words):
            print(f"Encoded {done:,}/{len(words):,} candidate vectors (PyTorch {device})", flush=True)


def build(
    model: Path,
    source: Path,
    output: Path,
    mozc: Path | None,
    limit: int,
    batch_size: int,
    threads: int,
    compute_mode: str,
    *,
    expand_particles: bool = False,
    expand_limit: int = 15_000,
    extra_vocab: list[Path] | None = None,
    torch_checkpoint: Path | None = None,
):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".building.sqlite3")
    ranker = OnnxDualEncoderIMEReranker(
        model_path=model, settings={"compute_mode": compute_mode},
        candidate_store_path=temporary, bundled_dictionary=False, cpu_threads=threads,
    )
    store = ranker.candidate_store
    try:
        if ranker.model_architecture != "v2-multislot" or not store.enabled:
            raise ValueError("A supported Multi-Slot artifact is required")
        words = sorted(
            set(
                vocabulary(
                    source,
                    mozc,
                    limit,
                    expand_particles=expand_particles,
                    expand_limit=expand_limit,
                    extra_vocab=extra_vocab,
                )
            ),
            key=lambda word: (len(word), word),
        )
        remaining = store.missing_words(words)
        print(f"Encoding {len(remaining):,} of {len(words):,} candidate vectors "
              f"on {'PyTorch CUDA' if torch_checkpoint else ranker.session.get_providers()[0]}", flush=True)
        if torch_checkpoint is not None and remaining:
            _encode_with_torch_cuda(torch_checkpoint, model, remaining, batch_size, store, ranker)
        else:
            for start in range(0, len(remaining), batch_size):
                batch = remaining[start:start + batch_size]
                vectors = ranker.encode_texts(batch, max_length=24)
                if not np.isfinite(vectors).all():
                    raise ValueError("Candidate encoder returned non-finite vectors")
                store.put_many(batch, vectors)
                if (start + batch_size) % (batch_size * 32) == 0:
                    print(f"Encoded {start + batch_size:,} candidate vectors", flush=True)
        if not words or store.missing_words(words):
            raise RuntimeError("Candidate dictionary is incomplete")
        count = store.count()
    finally:
        store.close()
    with sqlite3.connect(temporary) as db:
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA user_version=1")
    db.close()
    temporary.replace(output)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--extra-vocab", type=Path, action="append", default=[])
    parser.add_argument("--mozc-dictionary", type=Path)
    parser.add_argument("--mozc-limit", type=int, default=25_000)
    parser.add_argument("--expand-particles", action="store_true")
    parser.add_argument("--expand-limit", type=int, default=15_000)
    parser.add_argument("--torch-checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--compute-mode", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.mozc_limit, args.threads) < 1:
        parser.error("batch size, Mozc limit and threads must be positive")
    if args.reuse and (count := packaged_vector_count(args.model, args.output)):
        print(f"Reusing {args.output} with {count} matching vectors")
        return
    count = build(
        args.model,
        args.vocabulary,
        args.output,
        args.mozc_dictionary,
        args.mozc_limit,
        args.batch_size,
        args.threads,
        args.compute_mode,
        expand_particles=args.expand_particles,
        expand_limit=args.expand_limit,
        extra_vocab=args.extra_vocab,
        torch_checkpoint=args.torch_checkpoint,
    )
    print(f"Created {args.output} with {count:,} vectors")


if __name__ == "__main__":
    main()
