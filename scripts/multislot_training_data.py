"""Prepare independently labeled Mozc capture data for 2.5 Multi-Slot training.

Input JSONL is deliberately offline and opt-in: each row is a complete
candidate snapshot (all composition slots, in order), independently labeled
with expected surfaces, a stable source_id (document/conversation group),
and mode (space or prefix). Never collect private typing automatically.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ranker.protocol import validate_batch_request


def normalized(text):
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if ch.isalnum())


def sample_keys(row):
    slots = row["slots"]
    before, after = row.get("preceding_text", ""), row.get("following_text", "")
    keys = {("gold", normalized(before + "".join(s["candidates"][0] for s in slots) + after)),
            ("reading", normalized(before + "".join(s["read"] for s in slots) + after))}
    if row.get("source_id"):
        keys.add(("source", str(row["source_id"])))
    return {key for key in keys if key[1]}


def assert_disjoint(training, validation):
    seen = set()
    for row in training:
        seen.update(sample_keys(row))
    for row in validation:
        if seen.intersection(sample_keys(row)):
            raise ValueError("training/validation overlap by source, gold text or reading")


def parse_capture(row):
    source = row.get("source_id")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("capture needs a stable source_id")
    if row.get("mode") not in {"space", "prefix"}:
        raise ValueError("capture mode must be space or prefix")
    request = validate_batch_request(row["request"])
    expected = row["expected"]
    segments = request["segments"]
    composition = request.get("composition")
    if (not isinstance(expected, list) or len(expected) != len(segments)
            or not all(isinstance(s, str) and s for s in expected)):
        raise ValueError("expected must contain one independently labeled surface per slot")
    if (composition is None or composition["readings"] != [s["read"] for s in segments]
            or [s["id"] for s in segments] != [f"s{i}" for i in range(len(segments))]):
        raise ValueError("capture must include every composition slot, not sparse rerank IPC")
    return request, expected


def iter_runtime_cases(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield parse_capture(json.loads(line))


def training_sample(row):
    request, expected = parse_capture(row)
    slots = []
    for segment, gold in zip(request["segments"], expected):
        words = list(dict.fromkeys(c.get("surface") or c["text"] for c in segment["candidates"]))
        if gold not in words:
            return None  # Oracle miss: do not inject the answer into real candidates.
        slots.append({"read": segment["read"], "candidates": [gold, *[w for w in words if w != gold]],
                      "mozc_rank": words.index(gold) + 1})
    if not any(len(slot["candidates"]) > 1 for slot in slots):
        return None
    composition = request["composition"]
    return {"source_id": row["source_id"], "mode": row["mode"],
            "preceding_text": composition["preceding_text"],
            "following_text": composition["following_text"], "slots": slots}


def split_name(source):
    bucket = int.from_bytes(sha256(source.encode("utf-8")).digest()[:4], "big") % 100
    return "test" if bucket < 10 else "development" if bucket < 20 else "train"


def capture_keys(row):
    request, expected = parse_capture(row)
    c = request["composition"]
    return {("gold", normalized(c["preceding_text"] + "".join(expected) + c["following_text"])),
            ("reading", normalized(c["preceding_text"] + "".join(c["readings"]) + c["following_text"]))} - {("gold", ""), ("reading", "")}


def prepare(rows):
    grouped = {name: [] for name in ("train", "development", "test")}
    for row in rows:
        parse_capture(row)
        grouped[split_name(row["source_id"])].append(row)
    seen = set()
    output = {}
    for name in ("test", "development", "train"):
        captures, samples, counts, local = [], [], Counter(), set()
        for row in grouped[name]:
            counts["input"] += 1
            keys = capture_keys(row)
            if keys & seen:
                counts["cross_split_excluded"] += 1
                continue
            local.update(keys)
            captures.append(row)
            request, expected = parse_capture(row)
            present = [gold in {c.get("surface") or c["text"] for c in segment["candidates"]}
                       for segment, gold in zip(request["segments"], expected)]
            counts["oracle_covered"] += int(all(present))
            counts["oracle_missing_slots"] += sum(not x for x in present)
            counts["prefix" if row["mode"] == "prefix" else "space"] += 1
            sample = training_sample(row)
            if sample is not None:
                samples.append(sample)
        seen.update(local)
        counts["retained"] = len(captures)
        counts["training_eligible"] = len(samples)
        output[name] = (captures, samples, dict(counts))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in args.capture:
        with path.open(encoding="utf-8") as source:
            rows.extend(json.loads(line) for line in source if line.strip())
    result = prepare(rows)
    if any(not result[name][0] for name in result):
        parser.error("empty split: supply more independent source groups")
    if any(not result[name][1] for name in ("train", "development")):
        parser.error("train/development lacks candidate-covered ambiguous examples")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, (captures, samples, counts) in result.items():
        for filename, items in [(f"{name}.captures.jsonl", captures),
                                (f"{name}.samples.jsonl", samples)]:
            with (args.output / filename).open("w", encoding="utf-8") as target:
                for item in items:
                    target.write(json.dumps(item, ensure_ascii=False) + "\n")
    report = {name: value[2] for name, value in result.items()}
    (args.output / "capture_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
