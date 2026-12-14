from collections import OrderedDict
from threading import RLock
from unittest.mock import Mock

import numpy as np

from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker


def test_refinement_cache_preserves_context_and_slot_order():
    m = object.__new__(OnnxDualEncoderIMEReranker)
    m._cache_lock = RLock()
    m._multislot_cache = OrderedDict()
    m._bump_stat = Mock()
    m.context_enabled = True
    m.context_chars = 128
    m.encode_slots = Mock(return_value=np.array([[1], [2]]))
    vectors, fresh = m._cached_slots("前", ["学校", "いく"], "後")
    assert fresh
    request = dict(segments=[dict(id="s1")], composition=dict(
        preceding_text="前", following_text="後", readings=["学校", "いく"]))
    subset, fresh = m._multislot_vectors(request)
    assert not fresh and subset.tolist() == [[2]]
    subset[0, 0] = 0
    assert vectors.tolist() == [[1], [2]]
    m.encode_slots.assert_called_once()
    for args in [("前", ["学校", "いく"], ""), ("", ["学校", "いく"], "後"),
                 ("前", ["がっこう", "いく"], "後")]:
        assert m._cached_slots(*args)[1]
    for i in range(128):
        m._cached_slots(str(i), ["いく"], "")
    assert len(m._multislot_cache) == 128
    assert m._cached_slots("前", ["学校", "いく"], "後")[1]
