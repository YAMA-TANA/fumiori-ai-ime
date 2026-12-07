"""Evaluate Multi-Slot checkpoints on fixed syntax and unseen corpus sentences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker
from scripts.benchmark_multislot import CASES, conversion
from scripts.build_multislot_curriculum import sentence_key
from ranker.protocol import validate_batch_request
from scripts.multislot_training_data import iter_runtime_cases


def row_key(row):
    return sentence_key(row.get("preceding_text", "") +
                        "".join(slot["candidates"][0] for slot in row["slots"]) +
                        row.get("following_text", ""))


def corpus_requests(path, skip, limit, exclusions):
    rng = random.Random(2413)
    n = 0
    with path.open(encoding="utf-8") as handle:
        for i, line in enumerate(filter(str.strip, handle)):
            row = json.loads(line)
            if i < skip or row_key(row) in exclusions:
                continue
            slots = row["slots"]
            answer = [slot["candidates"][0] for slot in slots]
            baseline = []
            for slot in slots:
                options = list(slot["candidates"])
                rng.shuffle(options)
                baseline.append(options)
            readings = [slot["read"] for slot in slots]
            segments = [{
                "id": f"s{j}",
                "preceding_text": row.get("preceding_text", "") + "".join(p[0] for p in baseline[:j]),
                "following_text": "".join(p[0] for p in baseline[j + 1:]) + row.get("following_text", ""),
                "read": readings[j],
                "candidates": [{"id": f"c{k}", "text": word, "rank": k + 1}
                               for k, word in enumerate(options)],
            } for j, options in enumerate(baseline)]
            request = {
                "request_id": f"heldout-{i}",
                "inference_trigger": "explicit",
                "composition": {
                    "preceding_text": row.get("preceding_text", ""),
                    "following_text": row.get("following_text", ""),
                    "readings": readings,
                },
                "segments": segments,
            }
            yield validate_batch_request(request), answer
            n += 1
            if n >= limit:
                break


class Totals:
    def __init__(self):
        self.sentences = self.exact = self.ambiguous = self.correct = 0

    def record(self, actual, expected, segments):
        self.sentences += 1
        self.exact += actual == expected
        for guess, word, segment in zip(actual, expected, segments):
            if len(segment["candidates"]) > 1:
                self.ambiguous += 1
                self.correct += guess == word

    def output(self):
        return {"exact": self.exact, "sentences": self.sentences,
                "ambiguous_correct": self.correct, "ambiguous_slots": self.ambiguous}


def assess(ranker, cases):
    raw_totals, ranked_totals, realtime_totals = Totals(), Totals(), Totals()
    failures = []
    baseline_totals = Totals()
    covered = covered_slots = total_slots = fixed = harmed = 0
    multislot = ranker.model_architecture == "v2-multislot"
    if multislot:
        words = list(dict.fromkeys(c["text"] for req, _ in cases for seg in req["segments"]
                                   for c in seg["candidates"]))
        for i in range(0, len(words), 96):
            ranker.preload_candidates(words[i:i + 96], persist=False)
    for request, expected in cases:
        answer = ranker.rank_batch(request)
        segments = request["segments"]
        baseline = [seg["candidates"][0].get("surface") or seg["candidates"][0]["text"] for seg in segments]
        baseline_totals.record(baseline, expected, segments)
        present = [gold in {c.get("surface") or c["text"] for c in seg["candidates"]}
                   for gold, seg in zip(expected, segments)]
        covered += int(all(present))
        covered_slots += sum(present)
        total_slots += len(present)
        ranked = [
            next(c.get("surface") or c["text"] for c in seg["candidates"] if c["id"] == result["winner_id"])
            for seg, result in zip(segments, answer["segments"])
        ]
        ranked_totals.record(ranked, expected, segments)
        fixed += int(baseline != expected and ranked == expected)
        harmed += int(baseline == expected and ranked != expected)
        if ranked != expected:
            failures.append({"expected": "".join(expected), "actual": "".join(ranked)})
        if multislot:
            live = ranker.rank_realtime_batch({**request, "inference_trigger": "realtime"})
            shown = [
                next(c.get("surface") or c["text"] for c in seg["candidates"] if c["id"] == result["winner_id"])
                for seg, result in zip(segments, live["segments"])
            ]
            realtime_totals.record(shown, expected, segments)
            queries, _ = ranker._multislot_vectors(request)
            raw = []
            for seg, query in zip(segments, queries):
                words = [c.get("surface") or c["text"] for c in seg["candidates"]]
                scores = np.stack([ranker.get_candidate_embedding(word) for word in words]) @ query
                raw.append(words[int(scores.argmax())])
            raw_totals.record(raw, expected, segments)
    result = {"runtime": ranked_totals.output(), "baseline": baseline_totals.output(),
              "candidate_oracle": {"exact": covered, "sentences": len(cases),
                                   "covered_slots": covered_slots, "slots": total_slots},
              "sentence_fixes": fixed, "sentence_regressions": harmed, "failures": failures}
    if multislot:
        result["raw_model"] = raw_totals.output()
        result["realtime_cached"] = realtime_totals.output()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", metavar="LABEL=ONNX", required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--skip", type=int, default=192)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--exclude-training", type=Path, action="append", default=[])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--runtime-capture", type=Path, action="append", default=[],
                        help="Independent labeled full Mozc requests, retaining candidate rank")
    args = parser.parse_args()
    syntax = [conversion(case, i) for i, case in enumerate(CASES)]
    exclusions = set()
    for path in args.exclude_training:
        with path.open(encoding="utf-8") as source:
            exclusions.update(row_key(json.loads(line)) for line in source if line.strip())
    natural = list(corpus_requests(args.holdout, args.skip, args.limit, exclusions))
    if not natural:
        parser.error("holdout selection is empty")

    reports = {}
    with TemporaryDirectory() as directory:
        for n, item in enumerate(args.model):
            label, separator, model = item.partition("=")
            if not separator or label in reports:
                parser.error("provide distinct LABEL=ONNX arguments")
            ranker = OnnxDualEncoderIMEReranker(
                settings={"compute_mode": "cpu"}, model_path=model,
                candidate_warmup_limit=0, candidate_store_path=Path(directory) / f"{n}.sqlite3",
            )
            try:
                fixed = assess(ranker, syntax)
                independent = assess(ranker, natural)
                reports[label] = {"fixed_syntax": fixed, "independent_corpus": independent}
                for i, path in enumerate(args.runtime_capture):
                    captured = list(iter_runtime_cases(path))
                    if not captured:
                        parser.error(f"empty runtime capture: {path}")
                    reports[label][f"runtime_capture_{i}"] = assess(ranker, captured)
                for name, result in reports[label].items():
                    print(label, name, {key: value for key, value in result.items() if key != "failures"},
                          flush=True)
            finally:
                ranker.candidate_store.close()
            del ranker
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

