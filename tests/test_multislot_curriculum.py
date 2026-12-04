import json

import pytest

fugashi = pytest.importorskip("fugashi")

from scripts.build_multislot_curriculum import SlotBuilder
from scripts.evaluate_multislot_retraining import corpus_requests, row_key


def test_inflected_verb_keeps_same_reading_hard_negatives():
    builder = SlotBuilder(
        fugashi.Tagger(), {"はかる": ("測る", "量る", "計る")}, {},
    )
    slots = builder.slots("袋の重さを量って")
    assert slots[-1]["read"] == "はかって"
    assert slots[-1]["candidates"][0] == "量って"
    assert {"計って", "測って"} <= set(slots[-1]["candidates"])


def test_holdout_excludes_any_training_sentence_without_changing_labels(tmp_path):
    first = {"slots": [
        {"read": "はしを", "candidates": ["橋を", "箸を"]},
        {"read": "わたった", "candidates": ["渡った"]},
    ]}
    second = {"slots": [
        {"read": "はしで", "candidates": ["箸で", "橋で"]},
        {"read": "たべた", "candidates": ["食べた"]},
    ]}
    source = tmp_path / "holdout.jsonl"
    source.write_text("\n".join(map(json.dumps, [first, second])), encoding="utf-8")
    [(request, expected)] = corpus_requests(source, 0, 10, {row_key(first)})
    assert expected == ["箸で", "食べた"]
    assert request["composition"]["readings"] == ["はしで", "たべた"]
    assert {candidate["text"] for candidate in request["segments"][0]["candidates"]} == {"箸で", "橋で"}

