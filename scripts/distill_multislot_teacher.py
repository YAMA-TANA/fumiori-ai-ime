"""Add soft labels from a local Japanese cross-encoder to Multi-Slot JSONL."""

from __future__ import annotations

import argparse
from itertools import islice
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_70m_dual_encoder import AutoTokenizer
import torch
from transformers import ModernBertForSequenceClassification


def distill(model, tokenizer, samples, device, batch_size, temperature):
    queries, documents, targets = [], [], []
    for sample in samples:
        slots = sample["slots"]
        surfaces = [slot["candidates"][0] for slot in slots]
        for i, slot in enumerate(slots):
            candidates = slot["candidates"]
            if len(candidates) < 2:
                continue
            left = (sample.get("preceding_text", "") + "".join(surfaces[:i]))[-64:]
            right = ("".join(surfaces[i + 1:]) + sample.get("following_text", ""))[:64]
            query = (
                "文書方針: 自然で一般的な日本語として、文脈に合う表記を優先する。\n"
                f"文脈「{left}____{right}」に最も適切な表記を選びなさい。"
            )
            targets.append((slot, len(queries), len(candidates)))
            queries.extend([query] * len(candidates))
            documents.extend(left + word + right for word in candidates)

    scores = []
    for offset in range(0, len(queries), batch_size):
        end = offset + batch_size
        tokens = tokenizer(queries[offset:end], documents[offset:end], padding=True,
                           truncation=True, max_length=144, return_tensors="pt").to(device)
        with torch.inference_mode():
            logits = model(**tokens).logits.float()
        if logits.shape[-1] != 1 or not torch.isfinite(logits).all():
            raise ValueError("Teacher must return one finite relevance score per candidate")
        scores.append(logits.cpu().squeeze(-1))
    if scores:
        all_scores = torch.cat(scores)
        for slot, start, count in targets:
            slot["teacher_probs"] = (all_scores[start:start + count] / temperature).softmax(0).tolist()
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.dataset.resolve() == args.output.resolve():
        parser.error("output must be separate from the dataset")
    if args.temperature <= 0 or args.batch_size <= 0:
        parser.error("temperature and batch size must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, local_files_only=True)
    model = ModernBertForSequenceClassification.from_pretrained(
        args.teacher, local_files_only=True,
        torch_dtype=dtype,
    ).to(device).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.dataset.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as output:
        rows = (json.loads(line) for line in source if line.strip())
        if args.limit is not None:
            rows = islice(rows, args.limit)
        count = 0
        while samples := list(islice(rows, 32)):
            for sample in distill(model, tokenizer, samples, device, args.batch_size, args.temperature):
                output.write(json.dumps(sample, ensure_ascii=False) + "\n")
                count += 1
            if count % 320 == 0:
                print(f"distilled {count} sentences...", flush=True)
    print(f"{count} teacher-annotated sentences")


if __name__ == "__main__":
    main()

