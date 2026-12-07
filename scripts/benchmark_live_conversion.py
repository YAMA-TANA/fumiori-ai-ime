"""Measure first-use and repeated Multi-Slot accuracy on fixed candidate lists."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker


# The first entry is the baseline candidate, and the second entry is the gold
# surface. Unambiguous segments are still present in the model's slot sequence.
CASES = (
    ("きょうじゅの:教授の", "こうぎに:抗議に/講義に", "こうぎする:講義する/抗議する"),
    ("あめを:雨を/飴を", "なめながら:なめながら", "あめを:飴を/雨を", "ながめた:眺めた"),
    ("はなを:花を/鼻を", "かんでから:かんでから", "はなを:鼻を/花を", "つんだ:摘んだ/摘んだ/積んだ"),
    ("はしを:箸を/橋を", "わたってから:渡ってから", "はしで:橋で/箸で", "たべた:食べた"),
    ("きのう、:昨日、", "あたらしい:新しい", "きのうを:昨日を/機能を", "ついかした:追加した"),
    ("たいじゅうを:体重を", "はかり、:測り、/量り、/計り、", "きょりを:距離を",
     "はかり、:量り、/測り、/計り、", "じかんを:時間を", "はかる:測る/計る/量る"),
    ("つきと:月と", "ちきゅうの:地球の", "きょりを:距離を", "はかる:量る/測る/計る"),
    ("いんぼうを:陰謀を", "はかる:計る/謀る/測る/量る"),
)


def fixtures():
    for index, case in enumerate(CASES):
        readings, surfaces = zip(*(slot.split(":", 1) for slot in case))
        alternatives = [surface.split("/") for surface in surfaces]
        baseline = [row[0] for row in alternatives]
        expected = [row[min(1, len(row) - 1)] for row in alternatives]
        words = [list(dict.fromkeys(row)) for row in alternatives]
        yield {
            "request_id": f"live-regression-{index}",
            "inference_trigger": "realtime",
            "composition": {
                "preceding_text": "", "following_text": "", "readings": list(readings),
            },
            "segments": [
                {
                    "id": f"s{slot}", "read": reading,
                    "preceding_text": "".join(baseline[:slot]),
                    "following_text": "".join(baseline[slot + 1:]),
                    "candidates": [
                        {"id": f"c{rank}", "text": text, "rank": rank + 1}
                        for rank, text in enumerate(row)
                    ],
                }
                for slot, (reading, row) in enumerate(zip(readings, words))
            ],
        }, expected


def model_result(ranker, request, expected):
    composition = request["composition"]
    segments = request["segments"]
    vectors = ranker.encode_slots("", composition["readings"], "")
    actual = [
        segment["candidates"][int(np.argmax(ranker.encode_texts(
            [candidate["text"] for candidate in segment["candidates"]], max_length=24,
        ) @ vector))]["text"]
        for segment, vector in zip(segments, vectors)
    ]
    return {"model": "".join(actual), "model_exact": actual == expected}


def rank_case(ranker, request, expected):
    started = perf_counter()
    response = ranker.rank_realtime_batch(request)
    elapsed = (perf_counter() - started) * 1000
    winners = {item["id"]: item["winner_id"] for item in response["segments"]}
    actual = [
        next(item["text"] for item in segment["candidates"] if item["id"] == winners[segment["id"]])
        for segment in request["segments"]
    ]
    return {"text": "".join(actual), "exact": actual == expected,
            "response_ms": round(elapsed, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--compute-mode", choices=("auto", "cpu", "gpu"), default="cpu")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--no-bundle", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        ranker = OnnxDualEncoderIMEReranker(
            settings={"compute_mode": args.compute_mode, "user_correction_priority": False},
            model_path=args.model, candidate_store_path=Path(directory) / "vectors.sqlite3",
            candidate_warmup_limit=0, bundled_dictionary=not args.no_bundle,
        )
        try:
            cases = [{"expected": "".join(expected)} for _, expected in fixtures()]
            measured = {}
            for phase in ("cold", "warm"):
                for case, (request, expected) in zip(cases, fixtures()):
                    case[phase] = rank_case(ranker, request, expected)
                measured[phase] = ranker.cache_stats()
            for case, (request, expected) in zip(cases, fixtures()):
                case.update(model_result(ranker, request, expected))
        finally:
            ranker.candidate_store.close()
            if ranker.bundled_candidate_store:
                ranker.bundled_candidate_store.close()
    report = json.dumps({"device": ranker.session.get_providers(), "cases": cases, "metrics": measured},
                        ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
