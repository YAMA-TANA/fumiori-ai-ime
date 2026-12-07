import json

import pytest

fugashi = pytest.importorskip("fugashi")

from scripts.build_multislot_curriculum import SlotBuilder
from scripts.build_multislot_focus import frame_examples
from scripts.evaluate_multislot_retraining import corpus_requests, row_key
from scripts.train_70m_multislot_encoder import lr_factor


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


def test_frame_examples_generates_contrasts_and_respects_exclusions(tmp_path):
    import random

    frames = tmp_path / "frames.tsv"
    frames.write_text(
        "# family\treading\tcandidates\tlefts\trights\n"
        "はし\tはしを\t橋を/箸を/端を\t川にかかる|大きな\t渡った|眺めた\n"
        "はし\tはしを\t箸を/橋を/端を\t食事に使う|竹の\t手に取った|洗った\n",
        encoding="utf-8",
    )
    builder = SlotBuilder(fugashi.Tagger(), {}, {})
    excluded = {"大きな橋を渡った"}
    rows = frame_examples(frames, builder, excluded, random.Random(7), pairs=6, triples=0)
    assert rows
    surfaces = [
        row["preceding_text"] + "".join(slot["candidates"][0] for slot in row["slots"]) + row["following_text"]
        for row in rows
    ]
    assert all("大きな橋を渡った" not in text for text in surfaces)
    multi_target = [
        row for row in rows
        if sum(1 for slot in row["slots"] if len(slot["candidates"]) > 1) >= 2
    ]
    assert multi_target


def test_cosine_lr_schedule_warms_up_and_decays():
    assert lr_factor(0, 100, 10, "cosine") < lr_factor(9, 100, 10, "cosine")
    assert lr_factor(10, 100, 10, "cosine") == pytest.approx(1.0)
    assert lr_factor(55, 100, 10, "cosine") < lr_factor(20, 100, 10, "cosine")
    assert lr_factor(100, 100, 10, "cosine") == pytest.approx(0.05)
    assert lr_factor(50, 100, 10, "constant") == 1.0

