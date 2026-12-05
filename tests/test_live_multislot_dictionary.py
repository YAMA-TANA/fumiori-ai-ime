from pathlib import Path

import numpy as np
import pytest

from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker
from ranker.persistent_embedding_store import PersistentEmbeddingStore
from ranker.protocol import validate_batch_request


@pytest.fixture
def multislot(tmp_path, monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "build/model-2.4.7"
    model = directory / "dual-encoder-v2-70m-fp16.onnx"
    if not model.is_file():
        pytest.skip("local 2.4.7 Multi-Slot model is unavailable")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    ranker = OnnxDualEncoderIMEReranker(
        model_path=model, settings={"compute_mode": "cpu"}, bundled_dictionary=False,
        candidate_store_path=tmp_path / "user.sqlite3",
    )
    try:
        yield ranker
    finally:
        if ranker.bundled_candidate_store:
            ranker.bundled_candidate_store.close()
        ranker.candidate_store.close()


def test_mapped_release_dictionary_is_model_specific(tmp_path):
    path = tmp_path / "candidate_vectors.sqlite3"
    vector = np.ones((1, 384), dtype=np.float32)
    generator = PersistentEmbeddingStore(path, "2.4.7")
    generator.put_many(["講義"], vector)
    generator.close()
    reader = PersistentEmbeddingStore(path, "2.4.7", read_only=True)
    changed_model = PersistentEmbeddingStore(path, "different", read_only=True)
    try:
        assert reader.enabled
        assert not changed_model.enabled
        np.testing.assert_array_equal(reader.get_many(["講義"])["講義"], vector[0])
    finally:
        reader.close()
        changed_model.close()


def test_live_more_than_24_cold_candidates_runs_context_first_and_reuses_disk(multislot, tmp_path):
    ranker = multislot
    words = [[f"候補{segment}番{number}" for number in range(10)] for segment in range(3)]
    store = ranker.candidate_store
    dictionary_path = tmp_path / "candidate_vectors.sqlite3"
    release = PersistentEmbeddingStore(dictionary_path, store.model_key)
    release.put_many(words[0][:2], ranker.encode_texts(words[0][:2], max_length=24))
    release.close()
    ranker.bundled_candidate_store = PersistentEmbeddingStore(
        dictionary_path, store.model_key, read_only=True,
    )
    store.put_many(words[0][2:4], ranker.encode_texts(words[0][2:4], max_length=24))
    events = []
    encode_slots, encode_texts = ranker.encode_slots, ranker.encode_texts

    def slots(*args):
        events.append(("context", args))
        return encode_slots(*args)

    def candidates(items, max_length):
        events.append(("candidates", items))
        return encode_texts(items, max_length)

    ranker.encode_slots = slots
    ranker.encode_texts = candidates
    request = validate_batch_request({
        "request_id": "cold", "inference_trigger": "realtime",
        "composition": {"preceding_text": "左文脈", "following_text": "右文脈",
                        "readings": ["あ", "い", "う"]},
        "segments": [
            {"id": f"s{i}", "read": reading, "preceding_text": "", "following_text": "",
             "candidates": [{"id": f"c{j}", "text": text, "rank": j + 1}
                            for j, text in enumerate(row)]}
            for i, (row, reading) in enumerate(zip(words, "あいう"))
        ],
    })
    first = ranker.rank_realtime_batch(request)
    assert events[0] == ("context", ("左文脈", ("あ", "い", "う"), "右文脈"))
    assert [word for label, batch in events[1:] for word in batch] == [
        *words[0][4:], *words[1], *words[2],
    ]
    assert ranker.cache_stats()["ai_evaluation_success_rate"] == 1.0
    assert ranker.cache_stats()["cache_abandonment_rate"] == 0.0
    assert ranker.cache_stats()["candidate_bundled_ssd_hits"] == 2
    assert ranker.cache_stats()["candidate_user_ssd_hits"] == 2
    ranker.candidate_cache.clear()
    events.clear()
    assert ranker.rank_realtime_batch(request) == first
    assert events == []
    assert ranker.cache_stats()["ai_new_context_inference_rate"] == 0.5
    ranker.prefetch_batch_async(request)
    assert ranker._candidate_prefetch_worker is None
    assert ranker._context_prefetch_worker is None


def test_failed_context_inference_is_not_counted_as_success(multislot, monkeypatch):
    from scripts.benchmark_live_conversion import fixtures

    def fail(*args):
        raise RuntimeError("ONNX failure")

    monkeypatch.setattr(multislot, "encode_slots", fail)
    request, _ = next(fixtures())
    with pytest.raises(RuntimeError, match="ONNX failure"):
        multislot.rank_realtime_batch(request)
    stats = multislot.cache_stats()
    assert stats["actual_context_onnx_success_rate"] == 0.0
    assert stats["ai_evaluation_success_rate"] == 0.0


def test_onnx_receives_both_document_contexts_and_uses_filtered_slot(multislot):
    ranker = multislot
    tokenizer = ranker._slot_tokenizer
    calls = []
    session = ranker.session

    class Capture:
        def run(self, names, feed):
            hidden = session.run(names, feed)
            calls.append((feed, hidden[0]))
            return hidden

    ranker.session = Capture()
    request = validate_batch_request({
        "request_id": "slots", "inference_trigger": "realtime",
        "composition": {"preceding_text": "左", "following_text": "右",
                        "readings": ["あ", "い", "う"]},
        "segments": [{"id": "s2", "read": "う", "preceding_text": "別の左",
                      "following_text": "別の右",
                      "candidates": [{"id": "c0", "text": "鵜", "rank": 1}]}],
    })
    vectors, inferred = ranker._multislot_vectors(request)
    assert inferred and len(calls) == 1
    feed, hidden = calls[0]
    encode = lambda value: tokenizer.encode(value, add_special_tokens=False)
    ids = [tokenizer.cls_token_id, *encode("左")]
    positions = []
    for reading in ("あ", "い", "う"):
        positions.append(len(ids))
        ids.extend([tokenizer.mask_token_id, *encode(reading)])
    ids.extend([tokenizer.sep_token_id, *encode("右"), tokenizer.sep_token_id])
    np.testing.assert_array_equal(feed["input_ids"], [ids])
    np.testing.assert_array_equal(feed["attention_mask"], np.ones((1, len(ids))))
    expected = ranker._project_multislot(hidden[0, positions[2:]].astype(np.float32), "slot_head")
    np.testing.assert_allclose(vectors, expected)
