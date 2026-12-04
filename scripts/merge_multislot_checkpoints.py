"""Blend two aligned Multi-Slot checkpoints into one single-pass model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from safetensors.torch import load_file, save_file
import torch


def blend(first, second, weight):
    if first.keys() != second.keys():
        raise ValueError("Checkpoint parameter names do not match")
    merged = {}
    for key, tensor in first.items():
        other = second[key]
        if tensor.shape != other.shape or tensor.dtype != other.dtype:
            raise ValueError(f"Checkpoint parameter does not match: {key}")
        if not tensor.is_floating_point() or torch.equal(tensor, other):
            if not tensor.is_floating_point() and not torch.equal(tensor, other):
                raise ValueError(f"Checkpoint buffers differ: {key}")
            merged[key] = tensor
        else:
            merged[key] = torch.lerp(tensor.float(), other.float(), weight).to(tensor.dtype)
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--second-weight", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 < args.second_weight < 1.0:
        parser.error("second-weight must be between zero and one")
    if args.output.resolve() in {args.first.resolve(), args.second.resolve()}:
        parser.error("output must keep both input checkpoints available")
    for file in ("config.json", "tokenizer.json"):
        if (args.first / file).read_bytes() != (args.second / file).read_bytes():
            parser.error(f"checkpoints have different {file}")

    args.output.mkdir(parents=True, exist_ok=True)
    first = load_file(str(args.first / "model.safetensors"))
    second = load_file(str(args.second / "model.safetensors"))
    save_file(blend(first, second, args.second_weight), str(args.output / "model.safetensors"),
              metadata={"format": "pt"})
    first_heads = torch.load(args.first / "heads.pt", weights_only=True, map_location="cpu")
    second_heads = torch.load(args.second / "heads.pt", weights_only=True, map_location="cpu")
    if first_heads.keys() != second_heads.keys():
        raise ValueError("Checkpoints have different projection heads")
    heads = {name: blend(values, second_heads[name], args.second_weight)
             for name, values in first_heads.items()}
    torch.save(heads, args.output / "heads.pt")
    for file in ("config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "tokenizer.model"):
        if (args.first / file).is_file():
            shutil.copy2(args.first / file, args.output / file)
    (args.output / "merge_config.json").write_text(json.dumps({
        "first": str(args.first), "second": str(args.second), "second_weight": args.second_weight,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Combined weights written to {args.output}")


if __name__ == "__main__":
    main()

