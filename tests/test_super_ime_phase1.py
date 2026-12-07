"""Unit tests for Phase 1 Super Hyper IME runtime upgrades."""

from __future__ import annotations

import math
from collections import OrderedDict
import threading
import numpy as np
import pytest

from ranker.protocol import validate_batch_request, ProtocolError
from ranker.scoring import should_protect_numeric_mozc_top
from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker


class _StubMultislotRanker(OnnxDualEncoderIMEReranker):
    """Lightweight deterministic stub for testing Multi-Slot decoding logic without ONNX."""

    def __init__(self, score_map: dict[tuple[tuple[str, ...], int, str], float]):
        self.model_architecture = "v2-multislot"
        self.context_enabled = True
        self.context_chars = 64
        self.katakana_guard = True
        self.seamless_english = False
        self.auto_english_phrase = False
        self.typo_auto_commit_live = False
        self.enable_collocation_bonus = False
        self.multislot_rank_prior = 0.008
        self.multislot_log_rank_prior = 0.008
        self.multislot_cost_weight = 0.006
        self.multislot_cost_clip = 8.0
        self.multislot_history_bonus = 0.015
        self.multislot_explicit_margin = 0.005
        self.multislot_realtime_margin = 0.025
        self.multislot_realtime_context_margin = 0.008
        self.multislot_realtime_max_inline_encode = 6
        self.multislot_hysteresis_min_margin = 0.06
        self.multislot_hysteresis_delta = 0.03
        self._multislot_cache = OrderedDict()
        self._live_hysteresis = OrderedDict()
        self._cache_lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._cache_stats = {}
        self._score_map = score_map
        self.last_max_inline = None

    def _mark_live_activity(self) -> None:
        pass

    def _deterministic_rank_without_context(self, *args, **kwargs):
        return None

    def _lookup_user_correction(self, *args, **kwargs):
        return None

    def _multislot_vectors(self, request):
        comp = request["composition"]
        readings = tuple(comp["readings"])
        # Return one-hot slot identifiers encoded in a fake vector space.
        self._active_readings = readings
        n = len(request["segments"])
        return [idx for idx in range(n)], False

    def _multislot_candidate_embeddings(self, words, *, persist=True, max_inline_encode=None):
        self.last_max_inline = max_inline_encode
        readings = self._active_readings

        class _FakeVec:
            def __init__(self, word, owner):
                self.word = word
                self.owner = owner

            def __rmatmul__(self, slot_idx):
                return self.owner._score_map.get((self.owner._active_readings, slot_idx, self.word), 0.0)

        return {w: _FakeVec(w, self) for w in words}


def test_protocol_accepts_optional_cost_and_wcost():
    req = {
        "request_id": "focus-1",
        "inference_trigger": "realtime",
        "segments": [
            {
                "id": "s0",
                "preceding_text": "火災",
                "following_text": "",
                "read": "しょうか",
                "candidates": [
                    {"id": "c0", "text": "消化", "rank": 1, "cost": 4500, "wcost": 3200},
                    {"id": "c1", "text": "消火", "rank": 2, "cost": 5200, "wcost": 4100},
                ],
            }
        ],
    }
    validated = validate_batch_request(req)
    assert validated["segments"][0]["candidates"][0]["cost"] == 4500
    assert validated["segments"][0]["candidates"][1]["wcost"] == 4100

    # Reject non-integer cost
    req["segments"][0]["candidates"][0]["cost"] = True
    with pytest.raises(ProtocolError):
        validate_batch_request(req)


def test_numeric_mozc_top_protection():
    assert should_protect_numeric_mozc_top("後パーセント", "5パーセント", "ごぱーせんと")
    assert should_protect_numeric_mozc_top("後%", "5%", "ごぱーせんと")
    assert should_protect_numeric_mozc_top("銃五日", "15日", "じゅうごにち")
    # Valid Arabic <-> Kanji numeral switch is allowed
    assert not should_protect_numeric_mozc_top("十五日", "15日", "じゅうごにち")
    # Distinct homophone without shared unit suffix is allowed
    assert not should_protect_numeric_mozc_top("惨事", "3時", "さんじ")


def test_mozc_cost_fusion_prevents_unlikely_override():
    readings = ("ごぱーせんと",)
    # Raw dot gives small edge (+0.025) to rank-2 high-cost candidate, but Mozc cost gap is huge (6000).
    ranker = _StubMultislotRanker({
        (readings, 0, "5パーセント"): 0.70,
        (readings, 0, "５パーセント"): 0.725,
    })
    req = {
        "request_id": "r1",
        "inference_trigger": "realtime",
        "composition": {"preceding_text": "前年比", "following_text": "", "readings": list(readings)},
        "segments": [{
            "id": "s0",
            "preceding_text": "前年比",
            "following_text": "",
            "read": "ごぱーせんと",
            "candidates": [
                {"id": "c0", "text": "5パーセント", "rank": 1, "cost": 3000, "wcost": 2500},
                {"id": "c1", "text": "５パーセント", "rank": 2, "cost": 9000, "wcost": 8500},
            ],
        }],
    }
    res = ranker._decode_multislot(req, realtime=True)
    # Cost penalty: 0.006 * 6.0 + 0.008 * log(2) ~= 0.0415 > 0.025, so rank-1 stays winner.
    assert res["segments"][0]["winner_id"] == "c0"
    assert ranker.last_max_inline == 6


def test_live_hysteresis_suppresses_flicker_but_allows_strong_flip():
    r1 = ("へんしゅうしゃが", "げんこうを")
    r2 = ("へんしゅうしゃが", "げんこうを", "こうせいした")
    r3 = ("へんしゅうしゃが", "げんこうを", "みなおした")
    score_map = {
        # Step 1: 原稿を wins cleanly by +0.10 margin (>= 0.06)
        (r1, 0, "編集者が"): 0.90,
        (r1, 1, "現行を"): 0.75,
        (r1, 1, "原稿を"): 0.86,
        # Step 2: minor noise gives 現行を a tiny +0.015 edge (< 0.03 hysteresis delta) -> should HOLD 原稿を!
        (r2, 0, "編集者が"): 0.90,
        (r2, 1, "現行を"): 0.815,
        (r2, 1, "原稿を"): 0.805,
        (r2, 2, "構成した"): 0.70,
        (r2, 2, "校正した"): 0.85,
        # Step 3: strong right-context flip (+0.12 edge >= 0.03) -> MUST flip to 現行を!
        (r3, 0, "編集者が"): 0.90,
        (r3, 1, "現行を"): 0.92,
        (r3, 1, "原稿を"): 0.75,
        (r3, 2, "見直した"): 0.90,
    }
    ranker = _StubMultislotRanker(score_map)

    def make_req(readings, segs):
        return {
            "request_id": "hyst",
            "inference_trigger": "realtime",
            "composition": {"preceding_text": "", "following_text": "", "readings": list(readings)},
            "segments": segs,
        }

    req1 = make_req(r1, [
        {"id": "s0", "preceding_text": "", "following_text": "現行を", "read": "へんしゅうしゃが",
         "candidates": [{"id": "c0", "text": "編集者が", "rank": 1}]},
        {"id": "s1", "preceding_text": "編集者が", "following_text": "", "read": "げんこうを",
         "candidates": [{"id": "c0", "text": "現行を", "rank": 1}, {"id": "c1", "text": "原稿を", "rank": 2}]},
    ])
    res1 = ranker._decode_multislot(req1, realtime=True)
    assert res1["segments"][1]["winner_id"] == "c1"  # 原稿を

    req2 = make_req(r2, [
        {"id": "s0", "preceding_text": "", "following_text": "現行を構成した", "read": "へんしゅうしゃが",
         "candidates": [{"id": "c0", "text": "編集者が", "rank": 1}]},
        {"id": "s1", "preceding_text": "編集者が", "following_text": "構成した", "read": "げんこうを",
         "candidates": [{"id": "c0", "text": "現行を", "rank": 1}, {"id": "c1", "text": "原稿を", "rank": 2}]},
        {"id": "s2", "preceding_text": "編集者が現行を", "following_text": "", "read": "こうせいした",
         "candidates": [{"id": "c0", "text": "構成した", "rank": 1}, {"id": "c1", "text": "校正した", "rank": 2}]},
    ])
    res2 = ranker._decode_multislot(req2, realtime=True)
    assert res2["segments"][1]["winner_id"] == "c1"  # Held 原稿を!
    assert res2["segments"][2]["winner_id"] == "c1"  # 校正した

    req3 = make_req(r3, [
        {"id": "s0", "preceding_text": "", "following_text": "現行を見直した", "read": "へんしゅうしゃが",
         "candidates": [{"id": "c0", "text": "編集者が", "rank": 1}]},
        {"id": "s1", "preceding_text": "編集者が", "following_text": "見直した", "read": "げんこうを",
         "candidates": [{"id": "c0", "text": "現行を", "rank": 1}, {"id": "c1", "text": "原稿を", "rank": 2}]},
        {"id": "s2", "preceding_text": "編集者が現行を", "following_text": "", "read": "みなおした",
         "candidates": [{"id": "c0", "text": "見直した", "rank": 1}]},
    ])
    res3 = ranker._decode_multislot(req3, realtime=True)
    assert res3["segments"][1]["winner_id"] == "c0"  # Strong flip allowed!


def test_collocation_bonus_decoupled_when_disabled():
    readings = ("あめを", "なめながら")
    ranker = _StubMultislotRanker({
        (readings, 0, "雨を"): 0.80,
        (readings, 0, "飴を"): 0.78,
        (readings, 1, "なめながら"): 0.90,
    })
    req = {
        "request_id": "colloc",
        "inference_trigger": "realtime",
        "composition": {"preceding_text": "", "following_text": "", "readings": list(readings)},
        "segments": [
            {"id": "s0", "preceding_text": "", "following_text": "なめながら", "read": "あめを",
             "candidates": [{"id": "c0", "text": "雨を", "rank": 1}, {"id": "c1", "text": "飴を", "rank": 2}]},
            {"id": "s1", "preceding_text": "雨を", "following_text": "", "read": "なめながら",
             "candidates": [{"id": "c0", "text": "なめながら", "rank": 1}]},
        ],
    }
    ranker.enable_collocation_bonus = False
    res_off = ranker._decode_multislot(req, realtime=True)
    assert res_off["segments"][0]["winner_id"] == "c0"  # Pure model keeps 雨を

    ranker.enable_collocation_bonus = True
    res_on = ranker._decode_multislot(req, realtime=True)
    assert res_on["segments"][0]["winner_id"] == "c1"  # Collocation bonus flips to 飴を


def test_conditional_twopass_refines_low_confidence_slot():
    r1 = ("あめを", "なめながら", "あめを", "ながめた")
    r2 = ("あめを", "なめながら", "雨を", "ながめた")
    score_map = {
        # Pass 1: slot 2 ("雨を") is high-confidence (+0.12), slot 0 is close tie (+0.005)
        (r1, 0, "雨を"): 0.78,
        (r1, 0, "飴を"): 0.775,
        (r1, 2, "雨を"): 0.90,
        (r1, 2, "飴を"): 0.76,
        # Pass 2 (with slot 2 resolved to kanji "雨を"): slot 0 flips cleanly to "飴を"!
        (r2, 0, "雨を"): 0.72,
        (r2, 0, "飴を"): 0.88,
    }
    ranker = _StubMultislotRanker(score_map)
    ranker._slot_tokenizer = object()  # Enable conditional 2-pass gate
    ranker.enable_conditional_twopass = True
    ranker.twopass_high_margin = 0.06
    ranker.twopass_low_margin = 0.035

    def fake_encode_slots(before, readings, after):
        ranker._active_readings = tuple(readings)
        return list(range(len(readings)))

    ranker.encode_slots = fake_encode_slots
    req = {
        "request_id": "twopass",
        "inference_trigger": "realtime",
        "composition": {"preceding_text": "", "following_text": "", "readings": list(r1)},
        "segments": [
            {"id": "s0", "preceding_text": "", "following_text": "なめながら雨を眺めた", "read": "あめを",
             "candidates": [{"id": "c0", "text": "雨を", "rank": 1}, {"id": "c1", "text": "飴を", "rank": 2}]},
            {"id": "s1", "preceding_text": "雨を", "following_text": "雨を眺めた", "read": "なめながら",
             "candidates": [{"id": "c0", "text": "なめながら", "rank": 1}]},
            {"id": "s2", "preceding_text": "雨をなめながら", "following_text": "眺めた", "read": "あめを",
             "candidates": [{"id": "c0", "text": "雨を", "rank": 1}, {"id": "c1", "text": "飴を", "rank": 2}]},
            {"id": "s3", "preceding_text": "雨をなめながら雨を", "following_text": "", "read": "ながめた",
             "candidates": [{"id": "c0", "text": "眺めた", "rank": 1}]},
        ],
    }
    res = ranker._decode_multislot(req, realtime=True)
    assert res["segments"][0]["winner_id"] == "c1"  # Refined to 飴を via 2-pass!
    assert res["segments"][2]["winner_id"] == "c0"  # Kept 雨を!
    assert ranker._cache_stats.get("twopass_triggered") == 1
    assert ranker._cache_stats.get("twopass_changed") == 1


def test_live_hysteresis_prevents_margin_boundary_reversion():
    r1 = ("へんしゅうしゃが", "げんこうを")
    r2 = ("へんしゅうしゃが", "げんこうを", "かくにんした")
    score_map = {
        # Step 1: 原稿を promoted cleanly (+0.09 margin >= 0.06)
        (r1, 0, "編集者が"): 0.90,
        (r1, 1, "現行を"): 0.75,
        (r1, 1, "原稿を"): 0.85,
        # Step 2: 原稿を STILL leads 現行を, but margin dips to ~0.006 (< 0.008 context margin)
        # Boundary hysteresis must hold 原稿を instead of flickering back to 現行を!
        (r2, 0, "編集者が"): 0.90,
        (r2, 1, "現行を"): 0.800,
        (r2, 1, "原稿を"): 0.812,  # after log1p(1)*0.008 ~= 0.0055 -> margin ~= 0.0065
        (r2, 2, "確認した"): 0.90,
    }
    ranker = _StubMultislotRanker(score_map)
    req1 = {
        "request_id": "hb1",
        "inference_trigger": "realtime",
        "composition": {"preceding_text": "", "following_text": "", "readings": list(r1)},
        "segments": [
            {"id": "s0", "preceding_text": "", "following_text": "現行を", "read": "へんしゅうしゃが",
             "candidates": [{"id": "c0", "text": "編集者が", "rank": 1}]},
            {"id": "s1", "preceding_text": "編集者が", "following_text": "", "read": "げんこうを",
             "candidates": [{"id": "c0", "text": "現行を", "rank": 1}, {"id": "c1", "text": "原稿を", "rank": 2}]},
        ],
    }
    res1 = ranker._decode_multislot(req1, realtime=True)
    assert res1["segments"][1]["winner_id"] == "c1"

    req2 = {
        "request_id": "hb2",
        "inference_trigger": "realtime",
        "composition": {"preceding_text": "", "following_text": "", "readings": list(r2)},
        "segments": [
            {"id": "s0", "preceding_text": "", "following_text": "現行を確認した", "read": "へんしゅうしゃが",
             "candidates": [{"id": "c0", "text": "編集者が", "rank": 1}]},
            {"id": "s1", "preceding_text": "編集者が", "following_text": "確認した", "read": "げんこうを",
             "candidates": [{"id": "c0", "text": "現行を", "rank": 1}, {"id": "c1", "text": "原稿を", "rank": 2}]},
            {"id": "s2", "preceding_text": "編集者が現行を", "following_text": "", "read": "かくにんした",
             "candidates": [{"id": "c0", "text": "確認した", "rank": 1}]},
        ],
    }
    res2 = ranker._decode_multislot(req2, realtime=True)
    assert res2["segments"][1]["winner_id"] == "c1"
    assert ranker._cache_stats.get("hysteresis_holds", 0) >= 1


def test_width_pair_does_not_shortcircuit_distinct_homophones():
    from ranker.custom_rules import CustomInstructionProfile

    base = object.__new__(OnnxDualEncoderIMEReranker)
    base.modeless_halfwidth = True
    base.seamless_english = False
    base.custom_profile = CustomInstructionProfile()
    base._lookup_user_correction = lambda *a, **kw: None
    base._lookup_user_dictionary = lambda *a, **kw: None
    base._bump_stat = lambda *a, **kw: None

    # 中5日 + 中５日 (width pair) alongside distinct homophone 15日 -> MUST NOT short-circuit!
    cands = [
        {"id": "c0", "text": "中5日", "rank": 1},
        {"id": "c1", "text": "中５日", "rank": 2},
        {"id": "c2", "text": "15日", "rank": 3},
    ]
    assert base._deterministic_rank_without_context("期限は", "", "じゅうごにち", cands) is None

    # Pure width pair only (API vs ＡＰＩ) -> SHOULD short-circuit deterministically!
    width_only = [
        {"id": "c0", "text": "ＡＰＩ", "rank": 1},
        {"id": "c1", "text": "API", "rank": 2},
    ]
    det = base._deterministic_rank_without_context("外部の", "", "えーぴーあい", width_only)
    assert det is not None and det[0]["text"] == "API"


def test_int8_multislot_bypasses_directml_even_in_gpu_mode(monkeypatch, tmp_path):
    from unittest.mock import MagicMock
    import numpy as np
    import ranker.onnx_dual_encoder_base as base_mod

    model_path = tmp_path / "dual-encoder-v2-130m-int8.onnx"
    model_path.write_bytes(b"fake-onnx")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    np.savez(
        tmp_path / "proj_heads.npz",
        slot_head_weight=np.eye(4, dtype=np.float32),
        slot_head_bias=np.zeros(4, dtype=np.float32),
        candidate_head_weight=np.eye(4, dtype=np.float32),
        candidate_head_bias=np.zeros(4, dtype=np.float32),
    )

    seen_providers = []

    class _FakeOutput:
        def __init__(self, name, shape):
            self.name = name
            self.shape = shape

    class _FakeSession:
        def __init__(self, path, options, providers):
            seen_providers.append(list(providers))
            self._providers = list(providers)

        def get_providers(self):
            return self._providers

        def get_outputs(self):
            return [_FakeOutput("last_hidden_state", [1, 8, 4])]

    monkeypatch.setattr(base_mod.ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(base_mod.ort, "InferenceSession", _FakeSession)
    monkeypatch.setattr(base_mod.Tokenizer, "from_file", lambda _p: MagicMock())
    monkeypatch.setattr(base_mod, "PersistentEmbeddingStore", lambda *a, **kw: MagicMock(enabled=False, load_user_corrections=lambda: {}))

    r = OnnxDualEncoderIMEReranker(
        settings={"compute_mode": "gpu"},
        model_path=model_path,
        bundled_dictionary=False,
        candidate_warmup_limit=0,
    )
    assert seen_providers == [["CPUExecutionProvider"]]
    assert r.device == "cpu"
    r._multislot_cache[("b", ("r",), "a")] = np.zeros((1, 4), dtype=np.float32)
    assert r.cache_stats()["context_cache_size"] == 1




