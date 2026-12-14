"""Run from repository root with the selection_lab directory as argument."""

import numpy as np
import json, sys, os, logging, time, unicodedata
from pathlib import Path

# An optional second argument points to the pristine ranker source tree.
sys.stdout.reconfigure(encoding="utf8")
sys.path.insert(0, str(Path(sys.argv[2] if len(sys.argv) > 2 else ".").resolve()))
from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker
from ranker.parallel import ParallelScorer
from ranker.ranker import process_line

logging.basicConfig(level=logging.INFO)
model = Path("models/onnx/dual-encoder-v2-130m-int8.onnx")
os.environ.update(
    FUMIORI_CPU130_TRIAL="1", FUMIORI_CPU130_OVERLAP="shared", FUMIORI_MORPH_SUFFIX="1"
)
from tempfile import TemporaryDirectory

cache = TemporaryDirectory()
lab = Path(sys.argv[1])
items = json.loads((lab / "requests.json").read_text(encoding="utf8"))
gold = {
    x["id"]: x["gold"]
    for x in json.loads((lab / "speed-input.json").read_text(encoding="utf8"))
}
norm = lambda s: unicodedata.normalize("NFC", s)
for mode in (os.getenv("BENCH_MODE", "parallel"),):
    m = OnnxDualEncoderIMEReranker(
        settings=dict(
            compute_mode="cpu", user_correction_priority=False, context_chars=128
        ),
        model_path=model,
        candidate_store_path=Path(cache.name) / (mode + "bench.sqlite3"),
    )
    if mode == "parallel":
        p = ParallelScorer(Path("models/gpt").resolve())
        init = time.perf_counter()
        assert p.loaded.result(90)
        print('GPU ready (s)', round(time.perf_counter() - init, 2), flush=True)
        m.parallel = p
    latency = []
    n = 0
    correct = {}
    for item in items:
        text = []
        for surfaces, req in item["chunks"]:
            out = surfaces.copy()
            if req:
                started = time.perf_counter()
                response = json.loads(process_line(json.dumps(req).encode(), m))
                latency.append((time.perf_counter() - started) * 1000)
                wins = {s["id"]: s["winner_id"] for s in response["segments"]}
                for s in req["segments"]:
                    c = next(c for c in s["candidates"] if c["id"] == wins[s["id"]])
                    out[int(s["id"][1:])] = c.get("surface") or c["text"]
                n += 1
            text.extend(out)
        group = item["mode"]
        if norm("".join(text)) not in set(map(norm, gold[item["id"]])):
            print("miss", item["id"])
        correct[group] = correct.get(group, 0) + int(
            norm("".join(text)) in set(map(norm, gold[item["id"]]))
        )
    print(
        mode,
        n,
        correct,
        sum(correct.values()),
        {
            k: v
            for k, v in m.cache_stats().items()
            if "case_frame" in k or "parallel" in k or "evaluated" in k
        },
        flush=True,
    )
    if mode == "parallel":
        p.pool.shutdown()
    print("request ms mean/p50/p95/p99", np.round([np.mean(latency), *np.percentile(latency, [50, 95, 99])], 2), flush=True)
    m.candidate_store.close()

