from pathlib import Path
import json

import pytest

from ranker.multislot import MAX_CONTEXT_TOKENS, pack_slots
from ranker.protocol import ProtocolError, validate_batch_request
from ranker.typo_corrector import permits_typo_promotion


class TestTokenizer:
    cls_token_id = 1
    mask_token_id = 2
    sep_token_id = 3

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(char) for char in text]


def test_slot_positions_survive_context_truncation():
    readings = ["ひらがな" * 30] * 24
    ids, positions = pack_slots(TestTokenizer(), "前" * 100, readings, "後" * 100)
    assert len(ids) <= MAX_CONTEXT_TOKENS
    assert len(positions) == 24
    assert all(ids[index] == TestTokenizer.mask_token_id for index in positions)
    assert all(right > left + 1 for left, right in zip(positions, positions[1:]))


def test_optional_wire_fields_preserve_filtered_slot_index():
    segment = {
        "id": "s1", "read": "きしゃで", "raw_ascii": "kishade",
        "preceding_text": "", "following_text": "",
        "candidates": [{"id": "c0", "text": "汽車", "surface": "汽車で", "rank": 1}],
    }
    request = {
        "request_id": "test", "inference_trigger": "realtime",
        "composition": {"preceding_text": "", "following_text": "", "readings": ["きしゃが", "きしゃで"]},
        "segments": [segment],
    }
    assert validate_batch_request(request) == request
    with pytest.raises(ProtocolError):
        validate_batch_request({**request, "segments": [{**segment, "raw_ascii": "ｋ"}]})
    with pytest.raises(ProtocolError):
        validate_batch_request({**request, "segments": [{**segment, "id": "s0"}]})
    legacy_segment = {key: value for key, value in segment.items() if key != "raw_ascii"}
    legacy_segment["candidates"] = [{"id": "c0", "text": "汽車", "rank": 1}]
    legacy_request = {key: value for key, value in request.items() if key != "composition"}
    legacy_request["segments"] = [legacy_segment]
    assert validate_batch_request(legacy_request) == legacy_request


def test_typo_margin_preserves_plausible_or_protected_input():
    assert permits_typo_promotion("bakaru", "ばかる", gain=0.39, margin=0.24, enabled=True)
    assert not permits_typo_promotion("bakaru", "ばかる", gain=0.39, margin=0.09, enabled=True)
    assert not permits_typo_promotion("hasi", "はし", gain=0.9, margin=0.5, enabled=True)


def test_calibration_keeps_realtime_margin_at_least_explicit(tmp_path):
    from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker

    ranker = OnnxDualEncoderIMEReranker.__new__(OnnxDualEncoderIMEReranker)
    ranker.model_path = str(tmp_path / "dual-encoder-v2-70m-fp16.onnx")
    profile = tmp_path / "ranking_calibration.json"
    profile.write_text(json.dumps({"rank_prior": 0.004, "explicit_margin": 0.0,
                                   "realtime_margin": 0.02}), encoding="utf-8")
    ranker._load_multislot_calibration()
    assert ranker.multislot_rank_prior == 0.004
    assert ranker.multislot_realtime_margin == 0.02
    profile.write_text(json.dumps({"rank_prior": 0.01, "explicit_margin": 0.1,
                                   "realtime_margin": 0.0}), encoding="utf-8")
    ranker._load_multislot_calibration()
    assert ranker.multislot_rank_prior == 0.004


def test_multislot_export_runs_one_context_pass_with_cached_candidates(tmp_path):
    root = Path(__file__).resolve().parents[1]
    artifact = root / "build/onnx-model-70m-multislot/dual-encoder-v2-70m-fp16.onnx"
    if not artifact.is_file():
        pytest.skip("optional Multi-Slot ONNX artifact is unavailable")
    from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker
    from scripts.benchmark_multislot import CASES, conversion

    ranker = OnnxDualEncoderIMEReranker(
        settings={"compute_mode": "cpu"}, model_path=artifact,
        candidate_store_path=tmp_path / "embeddings.sqlite", candidate_warmup_limit=0,
    )
    request, _ = conversion(CASES[0], 0)
    ranker.prefetch_candidate_batch(request)
    counts = []
    encode_slots = ranker.encode_slots

    def count(before, readings, after):
        counts.append(readings)
        return encode_slots(before, readings, after)

    ranker.encode_slots = count
    try:
        response = ranker.rank_batch(request)
        assert ranker.model_architecture == "v2-multislot"
        assert len(response["segments"]) == 4
        assert len(counts) == 1 and len(counts[0]) == 4
        assert ranker.rank_batch(request) == response
        assert len(counts) == 1
    finally:
        ranker.candidate_store.close()

