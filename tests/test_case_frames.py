import pytest
from ranker.case_frames import resolve


@pytest.mark.parametrize("prefix,bad,good", [
    ("毎朝体重を", "計った", "量った"),
    ("経過時間を", "図って", "計って"),
    ("距離を", "量ります", "測ります"),
    ("委員会に", "図る", "諮る"),
    ("コストの改善を", "計る", "図る"),
    ("窓を", "締める", "閉める"),
    ("帯を", "閉めている", "締めている"),
    ("ピアノを", "引いた", "弾いた"),
    ("勇気を", "振るう", "奮う"),
    ("声援に", "答える", "応える"),
])
def test_case(prefix, bad, good):
    assert resolve(prefix, [bad, good], [{}, {}], 0) == 1
    assert resolve(prefix, [bad, good], [{}, {}], 1) is None


def test_no_guess():
    pair = ["書く", "描く"]
    for context in ("絵に", "絵を、", "絵を見て", ""):
        assert resolve(context, pair, [{}, {}], 0) is None
    assert resolve("絵を", pair + ["描く"], [{}, {}, {}], 0) is None
    assert resolve("絵を", ["書く", "描いた"], [{}, {}], 0) is None
    for i in range(2):
        candidates = [{}, {}]
        candidates[i]["typing_correction"] = True
        assert resolve("絵を", pair, candidates, 0) is None


@pytest.mark.parametrize("protection,expected", [
    ("none", "c1"), ("dictionary", "c0"), ("history", "c0"),
    ("disabled", "c0"), ("context_off", "c0"), ("uncached", "c0"),
])
def test_cpu_final_selection(protection, expected):
    import numpy as np
    from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker as Ranker

    # Pin the semantic winner to the rival without loading either model.
    m = Ranker.__new__(Ranker)
    m.context_enabled = protection != "context_off"
    m.context_chars = 64
    m.enable_collocation_bonus = protection != "disabled"
    m.seamless_english = False
    m._mark_live_activity = lambda: None
    m._bump_stat = lambda *args: None
    m._multislot_vectors = lambda req: ([np.ones(1)], True)
    m._multislot_candidate_embeddings = lambda *a, **kw: {
        "振るう": np.ones(1), "奮う": np.zeros(1)}
    if protection == "uncached":
        m._multislot_candidate_embeddings = lambda *a, **kw: {}
    m._multislot_candidate_prior = lambda *a: 0
    m._lookup_user_correction = lambda *a: "振るう" if protection == "history" else None
    candidates = [dict(id="c0", text="振るう"), dict(id="c1", text="奮う")]
    m._deterministic_rank_without_context = lambda *a, **kw: (
        candidates if protection == "dictionary" else None)
    seg = dict(id="s0", read="ふるう", preceding_text="勇気を", candidates=candidates)
    result = m._decode_multislot(dict(segments=[seg]), realtime=False)
    assert result["segments"][0]["winner_id"] == expected
