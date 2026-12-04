"""Regression tests for katakana guard, zero-miss realtime ranking,
user correction memory, and space-free live conversion UX."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pytest

from product_settings import DEFAULT_SETTINGS, normalize_settings
from ranker.live_conversion import LiveConversionSession, LocalCandidateDictionary
from ranker.persistent_embedding_store import PersistentEmbeddingStore
from ranker.protocol import validate_batch_request
from ranker.ranker import ResponseCache, process_line
from ranker.scoring import (
    hiragana_to_katakana,
    idiom_numeral_corruption_penalty,
    katakana_passthrough_penalty,
    loanword_context_adjustment,
    orthographic_style_bonus,
    reading_identity_penalty,
    should_block_katakana_demotion,
    should_protect_hiragana_mozc_top,
)


def test_idiom_numerals_colloquial_and_sov_context():
    # Fixed idioms must NEVER get Arabic numeral bonus and must penalize digit corruption.
    assert orthographic_style_bonus("1般", ["一般", "1般"]) == 0.0
    assert orthographic_style_bonus("1生懸命", ["一生懸命", "1生懸命"]) == 0.0
    assert orthographic_style_bonus("4面楚歌", ["四面楚歌", "4面楚歌"]) == 0.0
    assert idiom_numeral_corruption_penalty("1般", ["一般", "1般"]) > 1.0
    assert idiom_numeral_corruption_penalty("4面楚歌", ["四面楚歌", "4面楚歌"]) > 1.0
    # Real counter expressions still receive the Arabic numeral style bonus.
    assert orthographic_style_bonus("15日", ["十五日", "15日"]) > 0.0
    assert orthographic_style_bonus("第5位", ["第五位", "第5位"]) > 0.0

    # Natural colloquial words must stay protected.
    assert should_protect_hiragana_mozc_top("南かね", "なんかね", "なんかね", "")
    assert should_protect_hiragana_mozc_top("取り敢えず", "とりあえず", "とりあえず", "")

    # Broken mixed-script pseudo-kanji for loanwords gets penalized while clean katakana gets boosted.
    assert loanword_context_adjustment("触れーむ", "ふれーむ", "画面描画の", "レートを上げる", ["触れーむ", "フレーム"]) < 0.0
    assert loanword_context_adjustment("フレーム", "ふれーむ", "画面描画の", "レートを上げる", ["触れーむ", "フレーム"]) > 0.0

    # Sentence-start SOV bidirectional context composition.
    from ranker.onnx_dual_encoder_base import compose_context_query
    assert compose_context_query("", "が綺麗に咲いた") == "が綺麗に咲いた"
    assert compose_context_query("役員が", "稟議を通す") == "役員が 稟議を通す"
    assert compose_context_query("役員が稟議書を", "") == "役員が稟議書を"
    assert compose_context_query("役員が稟議書を", "", domain_hint="IT・開発") == "IT・開発 役員が稟議書を"

    # Custom instruction deterministic notation rules (e.g. user's actual setting!).
    from ranker.custom_rules import match_custom_rule, parse_custom_instruction_rules
    rules = parse_custom_instruction_rules("コト　ことは全て事表記です。よろしく→宜しく")
    assert rules["こと"] == "事"
    assert rules["コト"] == "事"
    assert rules["よろしく"] == "宜しく"
    assert match_custom_rule(rules, "こと", ["こと", "事", "コト"]) == "事"
    assert match_custom_rule(rules, "ことを", ["ことを", "事を", "コトを"]) == "事を"
    assert match_custom_rule(rules, "よろしく", ["よろしく", "宜しく"]) == "宜しく"


def test_hiragana_functional_words_and_compound_katakana_and_loanwords():
    # User-reported bug 1: なにしているの -> 何知ているの / し -> 知 / ので -> 野出
    assert should_protect_hiragana_mozc_top("知", "し", "し", "ているの")
    assert should_protect_hiragana_mozc_top("何知", "何し", "なにし", "ているの")
    assert should_protect_hiragana_mozc_top("野出", "ので", "ので", "帰ろう")
    assert should_protect_hiragana_mozc_top("事", "こと", "こと", "を共有する")
    assert reading_identity_penalty("し", "し", ["し", "知", "市"]) == 0.0
    assert reading_identity_penalty("ので", "ので", ["ので", "野出"]) == 0.0

    # User-reported bug 2: 精度改善 -> 精度カイゼン / 精度かいぜん
    assert should_block_katakana_demotion(
        "精度カイゼン", "精度改善", "せいどかいぜん", ["精度改善", "精度カイゼン"]
    )
    assert should_protect_hiragana_mozc_top(
        "精度かいぜん", "精度改善", "せいどかいぜん", ""
    )

    # User-reported bug 3: Real loanwords must NOT be blocked when Mozc rank 1 is bad kanji
    assert katakana_passthrough_penalty("ベース", "べーす", ["米酢", "ベース"]) == 0.0
    assert katakana_passthrough_penalty("ライブ", "らいぶ", ["雷部", "ライブ"]) == 0.0
    assert katakana_passthrough_penalty("バグ", "ばぐ", ["馬具", "バグ"]) == 0.0
    assert not should_block_katakana_demotion("ベース", "米酢", "べーす", ["米酢", "ベース"])
    assert not should_block_katakana_demotion("ライブ", "雷部", "らいぶ", ["雷部", "ライブ"])
    assert not should_block_katakana_demotion("バグ", "馬具", "ばぐ", ["馬具", "バグ"])


def test_katakana_guard_blocks_raw_transliteration_but_preserves_loanwords():
    assert hiragana_to_katakana("あめだ") == "アメダ"
    # Ordinary kanji word at Mozc rank 1 must block full-katakana promotion.
    assert katakana_passthrough_penalty("アメダ", "あめだ", ["雨だ", "アメダ", "飴だ"]) > 1.0
    assert should_block_katakana_demotion("アメダ", "雨だ", "あめだ", ["雨だ", "アメダ", "飴だ"])
    assert should_block_katakana_demotion(
        "カクニンシタ", "確認した", "かくにんした", ["確認した", "カクニンシタ"]
    )
    # Loanwords already at Mozc rank 1 must incur zero penalty.
    assert katakana_passthrough_penalty("クラウドへ", "くらうどへ", ["クラウドへ", "暗雲へ"]) == 0.0
    assert katakana_passthrough_penalty("システムを", "しすてむを", ["システムを", "しすてむを"]) == 0.0
    assert not should_block_katakana_demotion(
        "クラウドへ", "クラウドへ", "くらうどへ", ["クラウドへ", "暗雲へ"]
    )
    # Hiragana echo vs katakana loanword should penalize the hiragana echo.
    assert reading_identity_penalty("ぱそこん", "ぱそこん", ["ぱそこん", "パソコン"]) > 0.0


def test_persistent_store_loads_recent_vectors_and_user_corrections():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "store.sqlite3"
        store = PersistentEmbeddingStore(db, "model-v1", dimension=4)
        vecs = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        store.put_many(["決裁", "決済"], vecs)
        store.record_user_correction("あたたかい", "冬のスープが", "温かい", "暖かい")
        store.close()

        reloaded = PersistentEmbeddingStore(db, "model-v1", dimension=4)
        recent = reloaded.load_recent(limit=10)
        assert set(recent) == {"決裁", "決済"}
        corrections = reloaded.load_user_corrections()
        assert corrections[("あたたかい", "冬のスープが")] == "温かい"
        reloaded.close()


def test_protocol_and_process_line_handle_realtime_and_feedback():
    class StubRanker:
        def __init__(self) -> None:
            self.realtime_calls = 0
            self.feedback_calls = 0
            self.corrected: dict[str, str] = {}

        def rank_batch(self, req):
            seg = req["segments"][0]
            chosen = self.corrected.get(seg["read"], "c1")
            return {
                "request_id": req["request_id"],
                "segments": [{"id": seg["id"], "winner_id": chosen, "confidence": 0.9}],
            }

        def rank_realtime_batch(self, req):
            self.realtime_calls += 1
            seg = req["segments"][0]
            return {
                "request_id": req["request_id"],
                "segments": [{"id": seg["id"], "winner_id": "c1", "confidence": 0.88}],
            }

        def record_feedback_batch(self, req):
            self.feedback_calls += 1
            seg = req["segments"][0]
            self.corrected[seg["read"]] = "c0"
            return {
                "request_id": req["request_id"],
                "segments": [{"id": seg["id"], "winner_id": "c0", "confidence": 0.0}],
            }

    stub = StubRanker()
    cached = ResponseCache(stub)

    base_seg = [{
        "id": "s0",
        "preceding_text": "役員が稟議書を",
        "following_text": "",
        "read": "けっさい",
        "candidates": [
            {"id": "c0", "text": "決済", "rank": 1},
            {"id": "c1", "text": "決裁", "rank": 2},
        ],
    }]

    # Realtime trigger works through process_line.
    rt_req = {"request_id": "rt-1", "inference_trigger": "realtime", "segments": base_seg}
    assert validate_batch_request(rt_req)["inference_trigger"] == "realtime"
    rt_out = json.loads(process_line((json.dumps(rt_req) + "\n").encode("utf-8"), cached).decode("utf-8"))
    assert rt_out["segments"][0]["winner_id"] == "c1"
    assert stub.realtime_calls == 1

    # Explicit request gets cached as c1, then feedback invalidates ResponseCache.
    exp_req = {"request_id": "ex-1", "inference_trigger": "explicit", "segments": base_seg}
    out1 = json.loads(process_line((json.dumps(exp_req) + "\n").encode("utf-8"), cached).decode("utf-8"))
    assert out1["segments"][0]["winner_id"] == "c1"

    fb_req = {"request_id": "fb-1", "inference_trigger": "feedback", "segments": base_seg}
    fb_out = json.loads(process_line((json.dumps(fb_req) + "\n").encode("utf-8"), cached).decode("utf-8"))
    assert fb_out["segments"][0]["confidence"] == 0.0
    assert stub.feedback_calls == 1

    exp_req2 = {"request_id": "ex-2", "inference_trigger": "explicit", "segments": base_seg}
    out2 = json.loads(process_line((json.dumps(exp_req2) + "\n").encode("utf-8"), cached).decode("utf-8"))
    assert out2["segments"][0]["winner_id"] == "c0"


def test_live_conversion_session_space_free_resize_and_learning():
    class FakeLiveRanker:
        def __init__(self) -> None:
            self.corrections: dict[str, str] = {}

        def prefetch_context_batch_async(self, _req):
            return None

        def prefetch_batch(self, _req):
            return None

        def rank_realtime_batch(self, req):
            out = []
            for seg in req["segments"]:
                cands = seg["candidates"]
                pref = self.corrections.get(seg["read"])
                if pref:
                    match = next((c["id"] for c in cands if c["text"] == pref), "c0")
                    out.append({"id": seg["id"], "winner_id": match, "confidence": 0.99})
                elif seg["read"] == "けっさい" and "稟議" in seg["preceding_text"]:
                    out.append({"id": seg["id"], "winner_id": "c1", "confidence": 0.92})
                else:
                    out.append({"id": seg["id"], "winner_id": "c0", "confidence": 0.5})
            return {"request_id": req["request_id"], "segments": out}

        def record_feedback_batch(self, req):
            for seg in req["segments"]:
                self.corrections[seg["read"]] = seg["candidates"][0]["text"]
            return {"request_id": req["request_id"], "segments": []}

    lexicon = LocalCandidateDictionary({
        "けっさい": ["決済", "決裁"],
        "しりょう": ["資料", "史料"],
        "けっ": ["結"],
        "さいしりょう": ["再資料"],
    })
    ranker = FakeLiveRanker()
    session = LiveConversionSession(ranker, lexicon, committed_text="役員が稟議書を")

    # 1. Space-free live conversion picks 決裁 automatically.
    preview = session.update_reading("けっさいしりょう")
    assert preview == "決裁資料"
    assert session.last_metrics.ai_promoted_segments == 1

    # 2. User resizes segment 0 boundary (-2 chars: けっ | さいしりょう) -> AI must NOT overwrite it.
    assert session.resize_segment(0, -2) is True
    assert session.segments[0].reading == "けっ"
    assert session.segments[0].boundary_resized is True
    assert session.segments[0].user_locked is True

    # 3. User resets, overrides 決裁 -> 決済, commits -> ranker learns immediately.
    session.update_reading("けっさい")
    assert session.preview_text == "決裁"
    assert session.select_candidate(0, 0) is True
    committed = session.commit()
    assert committed == "決済"
    assert ranker.corrections["けっさい"] == "決済"

    # Next typing respects the human correction.
    session.set_committed_text("役員が稟議書を")
    assert session.update_reading("けっさい") == "決済"


def test_new_ux_settings_defaults_and_normalization():
    assert DEFAULT_SETTINGS["live_conversion"] is True
    assert DEFAULT_SETTINGS["katakana_guard"] is True
    assert DEFAULT_SETTINGS["user_correction_priority"] is True
    normalized = normalize_settings({"live_conversion": False, "katakana_guard": "bad"})
    assert normalized["live_conversion"] is False
    assert normalized["katakana_guard"] is True


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "models" / "onnx" / "dual-encoder-70m-fp16.onnx").exists(),
    reason="Dual-Encoder ONNX model not present",
)
def test_real_dual_encoder_katakana_guard_and_zero_miss_space_path():
    from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "real_de.sqlite3"
        ranker = OnnxDualEncoderIMEReranker(
            settings={"compute_mode": "auto", "context_enabled": True, "context_chars": 36},
            candidate_store_path=db,
            candidate_warmup_limit=0,
        )
        try:
            # Katakana trap: must pick 雨だ, never アメダ.
            res = ranker.rank({
                "request_id": "kata-1",
                "preceding_text": "明日の天気予報は",
                "following_text": "",
                "read": "あめだ",
                "candidates": [
                    {"id": "c0", "text": "雨だ", "rank": 1},
                    {"id": "c1", "text": "アメダ", "rank": 2},
                    {"id": "c2", "text": "飴だ", "rank": 3},
                ],
            })
            assert res["candidates"][0]["id"] == "c0"

            # Realtime prefetch -> zero sync encode calls on both live hit and Space!
            batch = {
                "request_id": "rt-live",
                "inference_trigger": "realtime",
                "segments": [
                    {
                        "id": "s0",
                        "preceding_text": "先週の経営会議において、",
                        "following_text": "",
                        "read": "けっさいされた",
                        "candidates": [
                            {"id": "c0", "text": "決済された", "rank": 1},
                            {"id": "c1", "text": "決裁された", "rank": 2},
                            {"id": "c2", "text": "ケッサイサレタ", "rank": 3},
                        ],
                    },
                    {
                        "id": "s1",
                        "preceding_text": "先週の経営会議において、決済された",
                        "following_text": "",
                        "read": "しりょうを",
                        "candidates": [
                            {"id": "c0", "text": "資料を", "rank": 1},
                            {"id": "c1", "text": "史料を", "rank": 2},
                            {"id": "c2", "text": "シリョウヲ", "rank": 3},
                        ],
                    },
                ],
            }
            # First realtime call queues async prefetch and returns without blocking.
            ranker.rank_realtime_batch(batch)
            for _ in range(100):
                if not ranker._prefetch_active():
                    break
                time.sleep(0.005)

            orig_encode = ranker.encode_texts
            sync_calls = []
            ranker.encode_texts = lambda texts, max_length=48: (
                sync_calls.append(list(texts)) or orig_encode(texts, max_length=max_length)
            )
            try:
                rt2 = ranker.rank_realtime_batch(dict(batch, request_id="rt-hit"))
                sp = ranker.rank_batch(dict(batch, request_id="sp-hit", inference_trigger="explicit"))
            finally:
                ranker.encode_texts = orig_encode

            assert len(sync_calls) == 0, f"Unexpected sync encode calls: {sync_calls}"
            assert [s["winner_id"] for s in rt2["segments"]] == ["c1", "c0"]
            assert [s["winner_id"] for s in sp["segments"]] == ["c1", "c0"]
        finally:
            ranker.candidate_store.close()


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "models" / "onnx" / "dual-encoder-70m-fp16.onnx").exists(),
    reason="Dual-Encoder ONNX model not present",
)
def test_real_dual_encoder_live_multi_segment_context_cold():
    """Uncommitted 4-segment live conversion must score context on the first call."""
    from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "live_cold.sqlite3"
        ranker = OnnxDualEncoderIMEReranker(
            settings={"compute_mode": "auto", "context_enabled": True, "context_chars": 128},
            candidate_store_path=db,
            candidate_warmup_limit=0,
        )
        try:
            tsuki = {
                "request_id": "live-tsuki-cold",
                "inference_trigger": "realtime",
                "segments": [
                    {
                        "id": "s0",
                        "read": "つきと",
                        "preceding_text": "",
                        "following_text": "地球の距離を図る",
                        "candidates": [{"id": "c0", "text": "月と"}, {"id": "c1", "text": "付きと"}],
                    },
                    {
                        "id": "s1",
                        "read": "ちきゅうの",
                        "preceding_text": "月と",
                        "following_text": "距離を図る",
                        "candidates": [{"id": "c0", "text": "地球の"}, {"id": "c1", "text": "地級の"}],
                    },
                    {
                        "id": "s2",
                        "read": "きょりを",
                        "preceding_text": "月と地球の",
                        "following_text": "図る",
                        "candidates": [{"id": "c0", "text": "距離を"}, {"id": "c1", "text": "巨利を"}],
                    },
                    {
                        "id": "s3",
                        "read": "はかる",
                        "preceding_text": "月と地球の距離を",
                        "following_text": "",
                        "candidates": [
                            {"id": "c0", "text": "図る"},
                            {"id": "c1", "text": "測る"},
                            {"id": "c2", "text": "量る"},
                            {"id": "c3", "text": "計る"},
                        ],
                    },
                ],
            }
            resp = ranker.rank_realtime_batch(tsuki)
            assert resp["segments"][-1]["winner_id"] == "c1"
            assert resp["segments"][-1]["confidence"] >= 0.65

            taiju = {
                "request_id": "live-taiju-cold",
                "inference_trigger": "realtime",
                "segments": [
                    {
                        "id": "s0",
                        "read": "たいじゅうを",
                        "preceding_text": "",
                        "following_text": "図る",
                        "candidates": [{"id": "c0", "text": "体重を"}, {"id": "c1", "text": "滞留を"}],
                    },
                    {
                        "id": "s1",
                        "read": "はかる",
                        "preceding_text": "体重を",
                        "following_text": "",
                        "candidates": [
                            {"id": "c0", "text": "図る"},
                            {"id": "c1", "text": "測る"},
                            {"id": "c2", "text": "量る"},
                            {"id": "c3", "text": "計る"},
                        ],
                    },
                ],
            }
            resp2 = ranker.rank_realtime_batch(taiju)
            assert resp2["segments"][-1]["winner_id"] == "c2"
            assert resp2["segments"][-1]["confidence"] >= 0.65
        finally:
            ranker.candidate_store.close()
