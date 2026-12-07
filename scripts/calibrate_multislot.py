"""Select conversion margins using development examples only."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker
from scripts.evaluate_multislot_retraining import Totals, corpus_requests


def tune(ranker, cases):
    priors = (0.0, 0.002, 0.004, 0.006, 0.008, 0.012)
    explicit_margins = (0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04)
    presets = list(product(priors, explicit_margins))
    totals = {item: Totals() for item in presets}
    live_margins = (0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.055)
    rt_totals = {item: Totals() for item in product(priors, live_margins)}
    words = list(dict.fromkeys(c["text"] for request, _ in cases for segment in request["segments"]
                               for c in segment["candidates"]))
    for i in range(0, len(words), 96):
        ranker.preload_candidates(words[i:i + 96], persist=False)

    def score(request, expected, metrics, realtime):
        if realtime:
            answer = ranker.rank_realtime_batch({**request, "inference_trigger": "realtime"})
        else:
            answer = ranker.rank_batch(request)
        segments = request["segments"]
        chosen = [
            next(c.get("surface") or c["text"] for c in segment["candidates"] if c["id"] == result["winner_id"])
            for segment, result in zip(segments, answer["segments"])
        ]
        metrics.record(chosen, expected, segments)

    for request, expected in cases:
        ranker._multislot_vectors(request)
        for (prior, margin), target in totals.items():
            ranker.multislot_rank_prior = prior
            ranker.multislot_explicit_margin = margin
            score(request, expected, target, realtime=False)
        for (prior, margin), target in rt_totals.items():
            ranker.multislot_rank_prior = prior
            ranker.multislot_realtime_margin = margin
            score(request, expected, target, realtime=True)

    prior, explicit = max(
        presets,
        key=lambda item: (totals[item].exact, totals[item].correct, item[1], -item[0]),
    )
    live = max(
        (m for m in live_margins if m >= explicit),
        key=lambda m: (rt_totals[prior, m].exact, rt_totals[prior, m].correct, m),
    )
    return {
        "rank_prior": prior, "explicit_margin": explicit, "realtime_margin": live,
        "development": {
            "previous_defaults": totals[0.008, 0.025].output(),
            "explicit": totals[prior, explicit].output(),
            "realtime": rt_totals[prior, live].output(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--development-limit", type=int, default=192)
    parser.add_argument("--runtime-capture", action="store_true",
                        help="Development file contains labeled real Mozc candidate requests")
    args = parser.parse_args()
    if args.runtime_capture:
        from scripts.multislot_training_data import iter_runtime_cases
        from itertools import islice
        cases = list(islice(iter_runtime_cases(args.development), args.development_limit))
    else:
        cases = list(corpus_requests(args.development, 0, args.development_limit, set()))
    if not cases:
        parser.error("development selection is empty")
    with TemporaryDirectory() as directory:
        ranker = OnnxDualEncoderIMEReranker(
            settings={"compute_mode": "cpu"}, model_path=args.model,
            candidate_warmup_limit=0, candidate_store_path=Path(directory) / "calibration.sqlite3",
        )
        try:
            if ranker.model_architecture != "v2-multislot":
                parser.error("calibration requires a Multi-Slot model")
            result = tune(ranker, cases)
        finally:
            ranker.candidate_store.close()
    output = args.model.with_name("ranking_calibration.json")
    text = json.dumps(result, indent=2) + "\n"
    output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()

