"""Extract supervised conversion slots from a Japanese UTF-8 or Tatoeba TSV corpus."""

from __future__ import annotations

import argparse
import bz2
import json
from pathlib import Path
import random
import re

import fugashi

KATAKANA = str.maketrans({i: i - 0x60 for i in range(0x30A1, 0x30F7)})
KANJI = re.compile(r"[一-龯々]")


def sentence_slots(text, tagger, dictionary):
    slots = []
    for token in tagger(text):
        surface = token.surface
        pronunciation = token.feature.kana
        reading = pronunciation.translate(KATAKANA) if pronunciation not in (None, "*") else surface
        if token.feature.pos1 in {"助詞", "助動詞", "補助記号"} and slots:
            previous = slots[-1]
            previous["read"] += reading
            previous["candidates"] = [word + surface for word in previous["candidates"]]
            continue
        alternatives = dictionary.get(reading, ())
        candidates = list(dict.fromkeys([surface, *alternatives]))
        slots.append({"read": reading, "candidates": candidates[:10]})
    return slots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--homophones", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=20_000)
    args = parser.parse_args()
    dictionary = {
        item["reading"]: [word for word in item["candidates"] if KANJI.search(word)]
        for item in json.loads(args.homophones.read_text(encoding="utf-8"))
    }
    tagger = fugashi.Tagger()
    opener = bz2.open if args.corpus.suffix == ".bz2" else open
    rng = random.Random(24)
    seen = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with opener(args.corpus, "rt", encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as target:
        for line in source:
            text = line.rstrip("\n").split("\t")[-1].strip()
            if not 9 <= len(text) <= 95 or not KANJI.search(text) or text in seen:
                continue
            seen.add(text)
            slots = sentence_slots(text, tagger, dictionary)
            if not 3 <= len(slots) <= 20:
                continue
            before, after = "", ""
            first, last = rng.randrange(3) == 0, rng.randrange(3) == 0
            if first and len(slots) > 3:
                before = slots.pop(0)["candidates"][0]
            if last and len(slots) > 3:
                after = slots.pop()["candidates"][0]
            for slot in slots:
                # Kana alternatives should not dominate supervision when the
                # corpus supplies no actual homophone contrast.
                if not KANJI.search(slot["candidates"][0]):
                    slot["candidates"] = slot["candidates"][:1]
            if all(len(slot["candidates"]) < 2 for slot in slots):
                continue
            sample = {"preceding_text": before, "following_text": after, "slots": slots}
            target.write(json.dumps(sample, ensure_ascii=False) + "\n")
            count += 1
            if count == args.limit:
                break
    print(f"{count} training examples in {args.output}")


if __name__ == "__main__":
    main()

