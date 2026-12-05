import pytest

from scripts.multislot_training_data import (
    assert_disjoint, parse_capture, prepare, split_name, training_sample,
)


def capture(source="doc-a", expected="花", mode="prefix", before="庭の"):
    return {"source_id": source, "mode": mode, "expected": [expected],
            "request": {"request_id": "focus-mozc-1", "inference_trigger": "realtime",
                        "composition": {"preceding_text": before, "following_text": "", "readings": ["はな"]},
                        "segments": [{"id": "s0", "read": "はな",
                                      "preceding_text": before, "following_text": "",
                                      "candidates": [{"id": "c0", "text": "鼻", "rank": 1},
                                                     {"id": "c1", "text": "花", "rank": 2}]}]}}


def test_real_candidates_preserve_gold_and_original_rank():
    row = capture()
    sample = training_sample(row)
    assert sample["mode"] == "prefix"
    assert sample["slots"][0]["candidates"] == ["花", "鼻"]
    assert sample["slots"][0]["mozc_rank"] == 2
    assert row["request"]["segments"][0]["candidates"][0]["text"] == "鼻"


def test_oracle_miss_not_manufactured_into_training_candidate():
    row = capture(expected="華")
    assert training_sample(row) is None
    assert parse_capture(row)[1] == ["華"]


def test_sparse_request_rejected():
    row = capture()
    row["request"]["composition"]["readings"].append("です")
    with pytest.raises(ValueError, match="every composition slot"):
        parse_capture(row)


def test_source_and_reading_leakage_rejected():
    row = training_sample(capture())
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint([row], [training_sample(capture(source="doc-b", expected="鼻"))])
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint([row], [training_sample(capture(before="彼の"))])


def test_splits_keep_source_group_and_exclude_cross_split_duplicates():
    ids = {}
    for i in range(1000):
        source = f"doc-{i}"
        ids.setdefault(split_name(source), source)
    rows = [capture(ids[name]) for name in ("train", "development", "test")]
    rows.append(capture(ids["train"], before="彼の", mode="space"))
    result = prepare(rows)
    assert len(result["test"][0]) == 1
    assert result["development"][2]["cross_split_excluded"] == 1
    assert result["train"][2]["cross_split_excluded"] == 1
    assert result["train"][0][0]["source_id"] == ids["train"]
