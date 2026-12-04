"""Compare v1 and v2 sentence exact match, slot accuracy and warm CPU latency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker


# Correct readings include particles exactly as a Mozc conversion segment
# can include them. The first candidate deliberately represents a plausible
# same-reading Mozc top or, where unambiguous, the sole candidate.
CASES = [
    ("きしゃの:記者の/貴社の/汽車の", "きしゃが:汽車が/記者が", "きしゃで:記者で/汽車で", "きしゃした:記者した/帰社した"),
    ("はしの:箸の/橋の", "はしで:橋で/端で", "はしを:橋を/箸を", "もつ:持つ"),
    ("あめの:飴の/雨の", "ひは:日は", "あめを:雨を/飴を", "なめる:なめる"),
    ("かみの:神の/紙の", "うえに:上に", "かみを:紙を/髪を", "おく:置く"),
    ("はなを:鼻を/花を", "みながら:見ながら", "はなを:花を/鼻を", "かむ:かむ"),
    ("くもを:蜘蛛を/雲を", "みていたら:見ていたら", "くもが:雲が/蜘蛛が", "おちてきた:落ちてきた"),
    ("てんきを:転機を/天気を", "しらべる:調べる", "ことが:ことが", "てんきになった:天気になった/転機になった"),
    ("つきと:月と", "ちきゅうの:地球の", "きょりを:距離を", "はかる:量る/測る/計る"),
    ("はかりで:秤で", "たいじゅうを:体重を", "はかって:測って/量って/計って", "から:から", "にっきを:日記を", "つけた:つけた"),
    ("ねつが:熱が", "ありそうなので:ありそうなので", "たいおんを:体温を", "はかった:計った/測った/量った"),
    ("じかんを:時間を", "はかり:測り/計り/量り", "ながら:ながら", "はしった:走った"),
    ("おもさを:重さを", "はかり:測り/量り/計り", "ふくろに:袋に", "つめた:詰めた"),
    ("おんどを:温度を", "はかる:量る/測る/計る", "そくていきを:測定器を", "かう:買う"),
    ("いしの:石の/医師の/意思の", "いしを:医師を/意思を/石を", "かくにんした:確認した"),
    ("いしで:医師で/石で/意思で", "できた:できた", "かべを:壁を", "なおした:治した/直した"),
    ("かぜを:風邪を", "なおして:直して/治して", "から:から", "こわれた:壊れた", "とけいを:時計を", "なおした:治した/直した"),
    ("ふくの:福の/服の", "しみを:染みを", "おとした:落とした"),
    ("あおい:青い", "うみを:海を", "はいけいに:背景に", "しゃしんを:写真を", "とる:取る/撮る/採る"),
    ("がっこうの:学校の", "しけんを:試験を", "うけて:受けて", "しかくを:四角を/資格を/視覚を", "とる:撮る/取る"),
    ("みんなの:皆の", "まえで:前で", "かしを:菓子を/歌詞を", "よみあげた:読み上げた"),
    ("かしを:歌詞を/菓子を", "たべながら:食べながら", "うたを:歌を", "きいた:聞いた"),
    ("りんぎしょの:稟議書の", "けっさいを:決済を/決裁を", "ぶちょうに:部長に", "たのんだ:頼んだ"),
    ("ねっとで:ネットで", "ちゅうもんし:注文し", "かーどで:カードで", "けっさいした:決裁した/決済した"),
    ("こうしょうして:校章して/交渉して/考証して", "けいやくを:契約を", "かわした:交わした"),
    ("しりょうの:飼料の/史料の/資料の", "ねんだいを:年代を", "こうしょうした:交渉した/考証した"),
    ("こくかいで:国会で", "ほうりつを:法律を", "せいていした:制定した/制定した"),
    ("ちょうさの:調査の", "いとを:糸を/意図を", "めいかくにした:明確にした"),
    ("いとで:意図で/糸で", "ぼたんを:ボタンを", "ぬいつけた:縫い付けた"),
    ("うまが:馬が", "そうげんを:草原を", "かける:掛ける/駆ける/欠ける"),
    ("でんわを:電話を", "かけて:駆けて/掛けて/欠けて", "れんらくした:連絡した"),
]

EXPECTED_INDEX = [
    (1, 1, 1, 1), (1, 1, 1, 0), (1, 0, 1, 0), (1, 0, 1, 0),
    (1, 0, 1, 0), (1, 0, 1, 0), (1, 0, 0, 1), (0, 0, 0, 1),
    (0, 0, 1, 0, 0, 0), (0, 0, 0, 1), (0, 1, 0, 0), (0, 1, 0, 0),
    (0, 1, 0, 0), (1, 1, 0), (1, 0, 0, 1), (0, 1, 0, 0, 0, 1),
    (1, 0, 0), (0, 0, 0, 0, 1), (0, 0, 0, 1, 1), (0, 0, 1, 0),
    (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1), (1, 0, 0),
    (1, 0, 1), (0, 0, 0), (0, 1, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0),
]


def conversion(case, n):
    readings, candidates = zip(*(slot.split(":", 1) for slot in case))
    options = [entry.split("/") for entry in candidates]
    chosen = [options[i][expected] for i, expected in enumerate(EXPECTED_INDEX[n])]
    segments = []
    for i, read in enumerate(readings):
        surfaces = list(dict.fromkeys(options[i]))
        segments.append({
            "id": f"s{i}",
            "preceding_text": "".join(row[0] for row in options[:i]),
            "following_text": "".join(row[0] for row in options[i + 1:]),
            "read": read,
            "candidates": [{"id": f"c{j}", "text": value, "rank": j + 1}
                           for j, value in enumerate(surfaces)],
        })
    request = {"request_id": f"syntax-{n}", "inference_trigger": "explicit",
               "composition": {"preceding_text": "", "following_text": "", "readings": list(readings)},
               "segments": segments}
    return request, chosen


def benchmark(ranker):
    requests = [conversion(case, n) for n, case in enumerate(CASES)]
    exact, right, slots, failures = 0, 0, 0, []
    for request, expected in requests:
        response = ranker.rank_batch(request)
        actual = [
            next(candidate["text"] for candidate in segment["candidates"]
                 if candidate["id"] == result["winner_id"])
            for segment, result in zip(request["segments"], response["segments"])
        ]
        right += sum(a == b for a, b in zip(actual, expected))
        slots += len(expected)
        exact += actual == expected
        if actual != expected:
            failures.append({"actual": "".join(actual), "expected": "".join(expected)})
    stats = {"exact_match": exact, "sentences": len(requests), "correct_slots": right,
             "slots": slots, "failures": failures}
    if ranker.model_architecture == "v2-multislot":
        latency = {}
        readings = ["つきと", "ちきゅうの", "きょりを", "はかる", "はしの",
                    "はしで", "はしを", "もつ", "いしの", "いしを", "かくにん", "した"]
        for count in (4, 12, 20):
            full = (readings * 2)[:count]
            ranker.encode_slots("", full, "")
            samples = []
            for _ in range(25):
                start = perf_counter()
                ranker.encode_slots("", full, "")
                samples.append((perf_counter() - start) * 1000)
            latency[count] = {"p50_ms": round(statistics.median(samples), 2),
                              "p95_ms": round(statistics.quantiles(samples, n=20)[-1], 2)}
        stats["warm_context_cpu_latency"] = latency
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    results = {}
    with TemporaryDirectory() as directory:
        for version, path in (("v1", args.v1), ("v2", args.v2)):
            ranker = OnnxDualEncoderIMEReranker(
                settings={"compute_mode": "cpu"}, model_path=path, candidate_warmup_limit=0,
                candidate_store_path=Path(directory) / f"{version}.sqlite3",
            )
            try:
                results[version] = benchmark(ranker)
            finally:
                ranker.candidate_store.close()
    report = json.dumps(results, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

