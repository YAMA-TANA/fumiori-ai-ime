"""Blend annotated context contrasts with broad Multi-Slot examples."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import sys

import fugashi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_multislot import CASES, conversion
from scripts.build_multislot_curriculum import MAX_SLOTS, SlotBuilder, example, sentence_key, write_jsonl

ANNOTATION = re.compile(r"\{([^{}]+)\}")


def unambiguous(slots):
    return [{"read": slot["read"], "candidates": slot["candidates"][:1]} for slot in slots]


def annotation_rows(path, builder, excluded):
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        reading, correct, alternatives, template = line.split("\t")
        left, right = template.split("{}", 1)
        if sentence_key(left + correct + right) in excluded:
            continue
        candidates = list(dict.fromkeys([correct, *alternatives.split("/")]))
        if len(candidates) < 2:
            continue
        a, b = unambiguous(builder.slots(left)), unambiguous(builder.slots(right))
        focus = {"read": reading, "candidates": candidates}
        yield reading, correct, a, focus, b
        first = next(iter(builder.tagger(right)), None)
        if first is not None and b and (
            first.feature.pos1 in {"助詞", "助動詞"} or first.feature.orthBase == "する"
        ):
            attached = b[0]
            suffix = attached["candidates"][0]
            folded = {"read": reading + attached["read"],
                      "candidates": [word + suffix for word in candidates]}
            yield reading, correct, a, folded, b[1:]


def focus_examples(rows, rng, pairs):
    by_read = defaultdict(list)
    focus = []
    for reading, correct, left, focal, right in rows:
        by_read[reading].append((correct, left, focal, right))
        slots = [*left, focal, *right]
        if 2 <= len(slots) <= MAX_SLOTS:
            focus.append(example(slots))
        left_text = "".join(slot["candidates"][0] for slot in left)
        right_text = "".join(slot["candidates"][0] for slot in right)
        focus.append(example([focal], left_text, right_text))
        if len(left) > 1:
            focus.append(example([*left[-2:], focal, *right],
                                 "".join(slot["candidates"][0] for slot in left[:-2])))
        if len(right) > 1:
            focus.append(example([*left, focal, *right[:2]], "",
                                 "".join(slot["candidates"][0] for slot in right[2:])))
    contrast = [
        (first, second) for variants in by_read.values()
        for first in variants for second in variants
        if first[0] != second[0] and
        2 + sum(len(value[1]) + len(value[3]) for value in (first, second)) <= MAX_SLOTS
    ]
    rng.shuffle(contrast)
    for (_, left1, a, right1), (_, left2, b, right2) in contrast[:pairs]:
        slots = [*left1, a, *right1, *left2, b, *right2]
        if right1 and not right1[-1]["candidates"][0].endswith(("。", "！", "？")) and len(slots) < MAX_SLOTS:
            point = len(left1) + 1 + len(right1)
            slots.insert(point, {"read": "。", "candidates": ["。"]})
        focus.append(example(slots))
    return focus


def combination_examples(path, builder, excluded):
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        full, anchors = [], []
        left = 0
        for label in ANNOTATION.finditer(line):
            full.extend(unambiguous(builder.slots(line[left:label.start()])))
            reading, values = label[1].split(":", 1)
            words = list(dict.fromkeys(values.split("/")))
            if len(words) < 2:
                raise ValueError(f"Missing contrast candidates for {label[0]}")
            anchors.append(len(full))
            full.append({"read": reading, "candidates": words})
            left = label.end()
        full.extend(unambiguous(builder.slots(line[left:])))
        text = "".join(slot["candidates"][0] for slot in full)
        if len(anchors) < 2 or sentence_key(text) in excluded:
            continue
        if len(full) <= MAX_SLOTS:
            result.append(example(full))
        # Produce overlapping ranges ending just after a difficult region,
        # so the same words are trained at different composition positions.
        for first, last in zip(anchors, anchors[1:]):
            start = max(0, first - 2)
            stop = min(len(full), last + 4)
            if stop - start > MAX_SLOTS or (start == 0 and stop == len(full)):
                continue
            before = "".join(slot["candidates"][0] for slot in full[:start])
            after = "".join(slot["candidates"][0] for slot in full[stop:])
            result.append(example(full[start:stop], before, after))
    return result


def frame_examples(path, builder, excluded, rng, pairs, triples):
    by_family = defaultdict(list)
    examples = []
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        family, reading, options, lefts_raw, rights_raw = line.split("\t")
        candidates = list(dict.fromkeys(options.split("/")))
        if len(candidates) < 2:
            continue
        gold = candidates[0]
        lefts = [text.strip() for text in lefts_raw.split("|") if text.strip()]
        rights = [text.strip() for text in rights_raw.split("|") if text.strip()]
        focal = {"read": reading, "candidates": candidates}
        left_parsed = [(text, unambiguous(builder.slots(text))) for text in lefts]
        right_parsed = [(text, unambiguous(builder.slots(text))) for text in rights]
        for left_text, left_slots in left_parsed:
            for right_text, right_slots in right_parsed:
                key = sentence_key(left_text + gold + right_text)
                if key in excluded or key in seen:
                    continue
                seen.add(key)
                slots = [*left_slots, focal, *right_slots]
                if 2 <= len(slots) <= MAX_SLOTS:
                    examples.append(example(slots))
                    by_family[family].append((gold, left_slots, focal, right_slots))
                if rng.random() < 0.35:
                    examples.append(example([focal], left_text, right_text))
                if len(left_slots) > 2 or len(right_slots) > 2:
                    cropped = [*left_slots[-2:], focal, *right_slots[:2]]
                    before = "".join(slot["candidates"][0] for slot in left_slots[:-2])
                    after = "".join(slot["candidates"][0] for slot in right_slots[2:])
                    if 2 <= len(cropped) <= MAX_SLOTS and rng.random() < 0.35:
                        examples.append(example(cropped, before, after))

    period = {"read": "。", "candidates": ["。"]}
    comma = {"read": "、", "candidates": ["、"]}
    pair_pool = []
    for family, entries in by_family.items():
        by_gold = defaultdict(list)
        for item in entries:
            by_gold[item[0]].append(item)
        golds = list(by_gold)
        if len(golds) < 2:
            continue
        for i, first_gold in enumerate(golds):
            for second_gold in golds[i + 1:]:
                pair_pool.append((by_gold[first_gold], by_gold[second_gold]))
    if pair_pool:
        for index in range(pairs):
            group_a, group_b = rng.choice(pair_pool)
            if rng.random() < 0.5:
                group_a, group_b = group_b, group_a
            _, left1, focal1, right1 = rng.choice(group_a)
            _, left2, focal2, right2 = rng.choice(group_b)
            # Mix sentence-boundary pairs with compact intra-sentence pairs so
            # two same-reading slots in one clause stay locally bound.
            mode = index % 3
            if mode == 0:
                slots = [*left1, focal1, *right1, period, *left2, focal2, *right2]
                if len(slots) > MAX_SLOTS:
                    slots = [*left1[-2:], focal1, *right1[:2], period, *left2[-2:], focal2, *right2[:2]]
            elif mode == 1:
                slots = [*left1[-1:], focal1, *right1[:1], comma, *left2[-1:], focal2, *right2[:1]]
            else:
                slots = [*left1[-1:], focal1, *right1[:1], *left2[-1:], focal2, *right2[:1]]
            if len(slots) <= MAX_SLOTS:
                text = "".join(slot["candidates"][0] for slot in slots)
                if sentence_key(text) not in excluded:
                    examples.append(example(slots))

    triple_families = []
    for family, entries in by_family.items():
        by_gold = defaultdict(list)
        for item in entries:
            by_gold[item[0]].append(item)
        if len(by_gold) >= 3:
            triple_families.append(list(by_gold.values()))
    if triple_families:
        for index in range(triples):
            groups = rng.sample(rng.choice(triple_families), 3)
            parts = []
            for group in groups:
                _, left_s, focal_s, right_s = rng.choice(group)
                parts.append([*left_s[-2:], focal_s, *right_s[:1]])
            sep = comma if index % 2 else period
            slots = [*parts[0], sep, *parts[1], sep, *parts[2]]
            if len(slots) <= MAX_SLOTS:
                text = "".join(slot["candidates"][0] for slot in slots)
                if sentence_key(text) not in excluded:
                    examples.append(example(slots))
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--base-data", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--background", type=int, default=6500)
    parser.add_argument("--pairs", type=int, default=1200)
    parser.add_argument("--repeat-focus", type=int, default=3)
    parser.add_argument("--combinations", type=Path)
    parser.add_argument("--repeat-combinations", type=int, default=1)
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--frame-pairs", type=int, default=1200)
    parser.add_argument("--frame-triples", type=int, default=400)
    parser.add_argument("--repeat-frames", type=int, default=1)
    args = parser.parse_args()
    if min(args.background, args.pairs, args.repeat_focus, args.repeat_combinations, args.repeat_frames) < 1:
        parser.error("sample sizes must be positive")
    rng = random.Random(2409)
    excluded = {sentence_key("".join(conversion(case, i)[1])) for i, case in enumerate(CASES)}
    with args.holdout.open(encoding="utf-8") as source:
        for row in map(json.loads, filter(str.strip, source)):
            excluded.add(sentence_key("".join(slot["candidates"][0] for slot in row["slots"])))
    builder = SlotBuilder(fugashi.Tagger(), {}, {})
    rows = list(annotation_rows(args.annotations, builder, excluded))
    focused = focus_examples(rows, rng, args.pairs)
    with args.base_data.open(encoding="utf-8") as source:
        background = [json.loads(line) for line in source if line.strip()]
    samples = rng.sample(background, min(len(background), args.background))
    samples.extend(focused * args.repeat_focus)
    combined = combination_examples(args.combinations, builder, excluded) if args.combinations else []
    samples.extend(combined * args.repeat_combinations)
    framed = (
        frame_examples(args.frames, builder, excluded, rng, args.frame_pairs, args.frame_triples)
        if args.frames else []
    )
    samples.extend(framed * args.repeat_frames)
    rng.shuffle(samples)
    write_jsonl(args.output, samples)
    print(f"{len(rows)} annotated spans, {len(focused)} context examples, "
          f"{len(combined)} multi-target examples, {len(framed)} frame examples, "
          f"{len(samples)} training rows")


if __name__ == "__main__":
    main()

