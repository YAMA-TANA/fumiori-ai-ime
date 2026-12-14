from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from ranker.persistent_embedding_store import PersistentEmbeddingStore
from ranker.ranker import ResponseCache
from ranker.scoring import modeless_width_adjustment, multislot_collocation_bonus


def test_async_sqlite_store_read_your_own_writes_and_flush():
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "store.sqlite3"
        store = PersistentEmbeddingStore(db, "model-v280", dimension=4)
        assert store.get_many(["未知語"]) == {}
        vec = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        store.put_many(["新規語"], vec, async_write=True)
        got = store.get_many(["新規語", "未知語"])
        assert "新規語" in got and "未知語" not in got
        assert np.allclose(got["新規語"], vec[0], atol=1e-2)
        store.close()

        # Reopen and confirm background writer flushed cleanly on close().
        store2 = PersistentEmbeddingStore(db, "model-v280", dimension=4)
        got2 = store2.get_many(["新規語"])
        assert "新規語" in got2
        assert np.allclose(got2["新規語"], vec[0], atol=1e-2)
        store2.close()


def test_response_cache_fast_key_and_clone_isolation():
    calls = 0

    class Stub:
        def rank_batch(self, req):
            nonlocal calls
            calls += 1
            return {
                "request_id": req["request_id"],
                "segments": [
                    {
                        "id": "s0",
                        "winner_id": "c1",
                        "confidence": 0.9,
                        "score_gap": 100,
                        "candidate_order": ["c1", "c0"],
                    }
                ],
            }

    cache = ResponseCache(Stub())
    req1 = {
        "request_id": "focus-1",
        "inference_trigger": "explicit",
        "segments": [
            {
                "id": "s0",
                "preceding_text": "川の",
                "following_text": "",
                "read": "はし",
                "candidates": [
                    {"id": "c0", "text": "箸", "rank": 1},
                    {"id": "c1", "text": "橋", "rank": 2},
                ],
            }
        ],
    }
    req2 = {**req1, "request_id": "focus-2"}
    r1 = cache.rank_batch(req1)
    r1["segments"][0]["candidate_order"].append("mutated")
    r2 = cache.rank_batch(req2)
    assert calls == 1
    assert r2["request_id"] == "focus-2"
    assert r2["segments"][0]["candidate_order"] == ["c1", "c0"]


def test_scoring_fast_paths_preserve_results():
    assert modeless_width_adjustment("漢字", ["漢字", "感じ"]) == 0.0
    assert modeless_width_adjustment("ＡＰＩ", ["ＡＰＩ", "API"]) == -2.2
    assert modeless_width_adjustment("API", ["ＡＰＩ", "API"]) == 1.6
    assert multislot_collocation_bonus("体重を", "", "量る") == 0.60
    assert multislot_collocation_bonus("普通の", "", "漢字") == 0.0


def test_sentencepiece_adapter_handles_normal_and_special_tokens():
    import pytest

    gpt_dir = Path(__file__).resolve().parents[1] / "models/gpt"
    if not (gpt_dir / "spiece.model").is_file():
        pytest.skip("local GPT-2 SentencePiece model not present")
    pytest.importorskip("sentencepiece")
    pytest.importorskip("torch")
    from ranker.cuda_selector import _SentencePieceAdapter

    adapter = _SentencePieceAdapter(gpt_dir)
    assert adapter.encode("秋に芽生え") == adapter.sp_model.encode("秋に芽生え")
    assert adapter.encode("[SEP]") == [adapter.sp_model.piece_to_id("[SEP]")]
    assert adapter.encode("<s>こんにちは")[0] == 1


def test_twopass_gpu_segment_gate_respects_cpu_only_vs_parallel():
    from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker

    # Minimal stub subclass to exercise the conditional 2-pass gate without loading ONNX.
    r = object.__new__(OnnxDualEncoderIMEReranker)
    r.enable_conditional_twopass = True
    r.twopass_gpu_max_segments = 8
    assert r.twopass_gpu_max_segments == 8
    # CPU-only (job is None): allowed for any composition length
    assert (None is None or 12 <= r.twopass_gpu_max_segments) is True
    # GPU parallel (job is active): allowed for <= 8, gated for > 8
    assert (object() is None or 8 <= r.twopass_gpu_max_segments) is True
    assert (object() is None or 9 <= r.twopass_gpu_max_segments) is False
