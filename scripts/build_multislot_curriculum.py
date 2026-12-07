"""Build grouped contrastive Multi-Slot training data and a disjoint holdout."""

from __future__ import annotations

import argparse
import bz2
from collections import defaultdict
from functools import lru_cache
from hashlib import blake2s
from itertools import chain
import json
from pathlib import Path
import random
import re
import sys
import unicodedata

import fugashi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_multislot_dataset import KANJI, KATAKANA

KANJI_STEM = re.compile(r"^([一-龯々]+)([ぁ-ゖ]+)$")
QUERY = re.compile(r"「([^「」]*?)____([^「」]*?)」")
SEPARATORS = "。！？、，． \t"
LIGHT_VERBS = {"する", "出来る", "できる", "為る"}
MAX_SLOTS = 20


def sentence_key(text):
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if ch.isalnum())


def partition(key):
    return int.from_bytes(blake2s(key.encode("utf-8"), digest_size=2).digest(), "big") % 100


def read_costs(directory):
    costs = {}
    if directory is None:
        return costs
    for path in sorted(directory.glob("dictionary[0-9][0-9].txt")):
        with path.open(encoding="utf-8") as source:
            for line in source:
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 5:
                    continue
                reading, _, _, cost, surface = fields[:5]
                if KANJI.search(surface):
                    key = reading, surface
                    value = int(cost)
                    if value < costs.get(key, 30_000):
                        costs[key] = value
    return costs


class SlotBuilder:
    def __init__(self, tagger, dictionary, costs):
        self.tagger = tagger
        self.dictionary = dictionary
        self.costs = costs

    @lru_cache(maxsize=100_000)
    def alternatives(self, reading, surface, base_reading, base):
        candidates = {word: self.costs.get((reading, word), 16_000)
                      for word in self.dictionary.get(reading, ()) if word != surface}
        stem = KANJI_STEM.fullmatch(base)
        if base_reading and stem and surface.startswith(stem[1]) and surface != base:
            for word in self.dictionary.get(base_reading, ()):
                other = KANJI_STEM.fullmatch(word)
                if other is None or other[2] != stem[2] or other[1] == stem[1]:
                    continue
                form = other[1] + surface[len(stem[1]):]
                score = self.costs.get((reading, form), self.costs.get((base_reading, word), 16_000))
                candidates[form] = min(candidates.get(form, 30_000), score)
        ordered = sorted(candidates, key=lambda word: (candidates[word], word))
        if ordered and candidates[ordered[0]] < 12_000:
            # Rare spellings with no Mozc entry teach a cheap dictionary lookup.
            ordered = [word for word in ordered if candidates[word] <= 13_000]
        return (surface, *ordered[:7])

    def slots(self, text):
        slots = []
        previous_pos = None
        for token in self.tagger(text):
            if token.surface.isspace():
                continue
            surface = token.surface
            feature = token.feature
            reading = feature.kana
            kana = reading.translate(KATAKANA) if reading not in (None, "*", "") else surface
            base = feature.orthBase or surface
            base_kana = (feature.kanaBase or "").translate(KATAKANA)
            light_verb = feature.pos1 == "動詞" and base in LIGHT_VERBS and previous_pos == "名詞"
            if slots and (feature.pos1 in {"助詞", "助動詞", "補助記号"} or light_verb):
                target = slots[-1]
                target["read"] += kana
                target["candidates"] = [word + surface for word in target["candidates"]]
            else:
                candidates = self.alternatives(kana, surface, base_kana, base) if KANJI.search(surface) else (surface,)
                slots.append({"read": kana, "candidates": list(candidates)})
            previous_pos = feature.pos1
        return slots

    def reading(self, text):
        return "".join(slot["read"] for slot in self.slots(text))


def example(slots, before="", after=""):
    return {"preceding_text": before, "following_text": after, "slots": slots}


def contrast_rows(paths, builder, excluded):
    groups = {}
    for path in paths:
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            match = QUERY.search(row.get("query", ""))
            if match is None:
                continue
            left, right = match.groups()
            positive, negative = row["positive"], row["negative"]
            if not all(word.startswith(left) and word.endswith(right) for word in (positive, negative)):
                continue
            end = -len(right) if right else None
            good, bad = positive[len(left):end], negative[len(left):end]
            if not (good and bad and good != bad and KANJI.search(good) and KANJI.search(bad)):
                continue
            # Existing corpora have occasional malformed inflections. Require
            # the template to differ only at the focal span and either the
            # declared dictionary reading or both analyzer readings to agree.
            target = row.get("reading", "")
            if not target or len(target) > 14 or not re.fullmatch(r"[ぁ-ゖー]+", target):
                continue
            key = sentence_key(positive)
            if key in excluded or partition(key) == 0:
                continue
            groups.setdefault((left, good, right, target), set()).add(bad)

    @lru_cache(maxsize=50_000)
    def isolated_reading(surface):
        return builder.reading(surface)

    examples = []
    for (left, good, right, target), wrong in groups.items():
        values = set(builder.dictionary.get(target, ()))
        actual = isolated_reading(good)
        if target not in (actual, "") and good not in values:
            if not actual.startswith(target) or len(actual) - len(target) > 3:
                continue
        reading = target if good in values or target == actual else actual
        wrong = sorted(
            (word for word in wrong if (good in values and word in values)
             or isolated_reading(word) == reading),
            key=lambda word: (builder.costs.get((reading, word), 16_000), word),
        )
        if not wrong:
            continue
        lslots, rslots = builder.slots(left), builder.slots(right)
        focus = {"read": reading, "candidates": [good, *wrong[:7]]}
        # Include an attached particle/suffix as seen at runtime. Do not use
        # independently generated negatives in the expert-labeled rows.
        if rslots and builder.tagger(right)[0].feature.pos1 in {"助詞", "助動詞"}:
            attached = rslots.pop(0)
            focus = {"read": reading + attached["read"],
                     "candidates": [word + attached["candidates"][0] for word in focus["candidates"]]}
        plain = lambda slots: [{"read": slot["read"], "candidates": slot["candidates"][:1]} for slot in slots]
        full = plain(lslots) + [focus] + plain(rslots)
        if 2 <= len(full) <= MAX_SLOTS:
            examples.append((left, right, reading, focus, full))
    return examples


def select_natural(corpus, builder, excluded, rng, limit, holdout_size):
    seen = set()
    train, holdout = [], []
    opener = bz2.open if corpus.suffix == ".bz2" else open
    with opener(corpus, "rt", encoding="utf-8") as source:
        for line in source:
            text = line.strip().split("\t")[-1].strip()
            if not 8 <= len(text) <= 80 or not KANJI.search(text):
                continue
            key = sentence_key(text)
            if key in seen or key in excluded:
                continue
            seen.add(key)
            group = partition(key)
            if (group == 0 and len(holdout) >= holdout_size) or (group != 0 and len(train) >= limit):
                if len(holdout) >= holdout_size and len(train) >= limit:
                    break
                continue
            slots = builder.slots(text)
            if not 3 <= len(slots) <= MAX_SLOTS:
                continue
            ambiguous = [slot for slot in slots if len(slot["candidates"]) >= 2]
            if not ambiguous:
                continue
            if group == 0:
                holdout.append(example(slots))
                continue
            before = after = ""
            if len(slots) > 3 and rng.random() < 0.30 and len(slots[0]["candidates"]) == 1:
                before = slots.pop(0)["candidates"][0]
            if len(slots) > 3 and rng.random() < 0.25 and len(slots[-1]["candidates"]) == 1:
                after = slots.pop()["candidates"][0]
            train.append(example(slots, before, after))
    return train, holdout


def contrast_examples(rows, rng, limit, pairs):
    if not rows:
        return [], []
    rng.shuffle(rows)
    rows = rows[:limit]
    selected = []
    by_reading = defaultdict(list)
    by_answer = defaultdict(list)
    for left, right, reading, focus, slots in rows:
        if len(slots) >= 3:
            selected.append(example(slots))
        if rng.random() < 0.55 or len(slots) < 3:
            # Also teach the exact behavior when surrounding text is already
            # committed. It has the same focal candidates as the kana row.
            selected.append(example([focus], left, right))
        by_reading[reading].append((focus, slots))
        by_answer[reading, focus["candidates"][0]].append((focus, slots))

    eligible = [key for key, group in by_answer.items()
                if any(focus["candidates"][0] != key[1] for focus, _ in by_reading[key[0]])]
    paired_examples = []
    if eligible:
        for _ in range(pairs):
            reading, first = rng.choice(eligible)
            a, left = rng.choice(by_answer[reading, first])
            candidates = [(focus, slots) for focus, slots in by_reading[reading]
                          if focus["candidates"][0] != first]
            if not candidates:
                continue
            b, right = rng.choice(candidates)
            if len(left) + len(right) + 1 > MAX_SLOTS:
                continue
            joiner = {"read": "。", "candidates": ["。"]}
            paired_examples.append(example([*left, joiner, *right]))
    return selected, paired_examples


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--homophones", type=Path, required=True)
    parser.add_argument("--mozc-dictionary", type=Path)
    parser.add_argument("--contrast", type=Path, action="append", default=[])
    parser.add_argument("--extra", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--natural-limit", type=int, default=30_000)
    parser.add_argument("--contrast-limit", type=int, default=16_000)
    parser.add_argument("--paired-count", type=int, default=4_000)
    parser.add_argument("--holdout-size", type=int, default=600)
    args = parser.parse_args()

    from scripts.benchmark_multislot import CASES, conversion
    excluded = {sentence_key("".join(conversion(case, i)[1])) for i, case in enumerate(CASES)}
    groups = json.loads(args.homophones.read_text(encoding="utf-8"))
    dictionary = {
        item["reading"]: tuple(word for word in item["candidates"] if KANJI.search(word))
        for item in (groups.values() if isinstance(groups, dict) else groups)
    }
    builder = SlotBuilder(fugashi.Tagger(), dictionary, read_costs(args.mozc_dictionary))
    rng = random.Random(2407)
    natural, holdout = select_natural(args.corpus, builder, excluded, rng,
                                      args.natural_limit, args.holdout_size)
    holdout_keys = {
        sentence_key("".join(slot["candidates"][0] for slot in row["slots"]))
        for row in holdout
    }
    rows = contrast_rows(args.contrast, builder, excluded | holdout_keys)
    contrast, paired = contrast_examples(rows, rng, args.contrast_limit, args.paired_count)
    extra = []
    for path in args.extra:
        with path.open(encoding="utf-8") as source:
            for row in map(json.loads, filter(str.strip, source)):
                gold = sentence_key("".join(slot["candidates"][0] for slot in row["slots"]))
                if gold not in excluded and gold not in holdout_keys:
                    extra.append(row)
    merged = list(chain(natural, contrast, paired, extra))
    rng.shuffle(merged)
    write_jsonl(args.output, merged)
    write_jsonl(args.holdout, holdout)
    print(f"natural={len(natural)} expert={len(contrast)} paired={len(paired)} "
          f"extra={len(extra)} train={len(merged)} heldout={len(holdout)}")


if __name__ == "__main__":
    main()

