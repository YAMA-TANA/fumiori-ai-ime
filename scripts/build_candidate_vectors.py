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


def vocabulary(path: Path, mozc_directory: Path | None, limit: int):
    if mozc_directory is not None:
        cost_by_surface = {}
        for source in sorted(mozc_directory.glob("dictionary[0-9][0-9].txt")):
            with source.open(encoding="utf-8") as entries:
                for entry in entries:
                    reading, left, right, cost, surface = entry.rstrip("\n").split("\t", 4)
                    if surface:
                        cost = int(cost)
                        cost_by_surface[surface] = min(cost, cost_by_surface.get(surface, cost))
        if not cost_by_surface:
            raise ValueError(f"No Mozc dictionary entries in {mozc_directory}")
        yield from heapq.nsmallest(limit, cost_by_surface, key=lambda word: (cost_by_surface[word], word))
    with path.open(encoding="utf-8") as source:
        if path.suffix.lower() == ".json":
            for row in json.load(source).values():
                yield from row["candidates"]
        else:
            for line in source:
                word = line.strip()
                if word and not word.startswith("#"):
                    yield word


def build(model: Path, source: Path, output: Path, mozc: Path | None, limit: int,
          batch_size: int, threads: int, compute_mode: str):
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
        words = sorted(set(vocabulary(source, mozc, limit)), key=lambda word: (len(word), word))
        remaining = store.missing_words(words)
        print(f"Encoding {len(remaining)} of {len(words)} candidate vectors "
              f"on {ranker.session.get_providers()[0]}", flush=True)
        for start in range(0, len(remaining), batch_size):
            batch = remaining[start:start + batch_size]
            vectors = ranker.encode_texts(batch, max_length=24)
            if not np.isfinite(vectors).all():
                raise ValueError("Candidate encoder returned non-finite vectors")
            store.put_many(batch, vectors)
            if (start + batch_size) % (batch_size * 32) == 0:
                print(f"Encoded {start + batch_size} candidate vectors", flush=True)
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
    parser.add_argument("--mozc-dictionary", type=Path)
    parser.add_argument("--mozc-limit", type=int, default=25_000)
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
    count = build(args.model, args.vocabulary, args.output, args.mozc_dictionary,
                  args.mozc_limit, args.batch_size, args.threads, args.compute_mode)
    print(f"Created {args.output} with {count} vectors")


if __name__ == "__main__":
    main()
