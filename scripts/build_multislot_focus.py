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
    args = parser.parse_args()
    if min(args.background, args.pairs, args.repeat_focus, args.repeat_combinations) < 1:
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
    rng.shuffle(samples)
    write_jsonl(args.output, samples)
    print(f"{len(rows)} annotated spans, {len(focused)} context examples, "
          f"{len(combined)} multi-target examples, {len(samples)} training rows")


if __name__ == "__main__":
    main()

