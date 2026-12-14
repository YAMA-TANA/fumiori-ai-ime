"""Token layout shared by Multi-Slot training and ONNX inference."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

MAX_CONTEXT_TOKENS = 192
MAX_SLOTS = 24


class RuntimeTokenizer:
    """Read token IDs from the same tokenizer.json used for the ONNX model."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.cls_token_id = tokenizer.token_to_id("<cls>")
        self.mask_token_id = tokenizer.token_to_id("<mask>")
        self.sep_token_id = tokenizer.token_to_id("<sep>")
        if None in (self.cls_token_id, self.mask_token_id, self.sep_token_id):
            raise ValueError("Multi-Slot tokenizer is missing special token IDs")
        self._encode_cached = lru_cache(maxsize=4096)(self._encode_uncached)

    def _encode_uncached(self, text: str, add_special_tokens: bool) -> tuple[int, ...]:
        return tuple(self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

    def encode(self, text, *, add_special_tokens):
        return list(self._encode_cached(text, bool(add_special_tokens)))


def pack_slots(tokenizer, before: str, readings: Sequence[str], after: str):
    """Keep one mask per reading and reserve the rest for document context."""
    mask = tokenizer.mask_token_id
    sep = tokenizer.sep_token_id
    if not readings or len(readings) > MAX_SLOTS:
        raise ValueError("invalid slot count")
    slots = [
        tokenizer.encode(text, add_special_tokens=False)
        for text in readings
    ]
    before_ids = tokenizer.encode(before, add_special_tokens=False)[-32:] if before else []
    after_ids = tokenizer.encode(after, add_special_tokens=False)[:32] if after else []
    # Preserve the position and initial tokens of every reading even in a long
    # composition. Document context only uses the remaining budget.
    budget = MAX_CONTEXT_TOKENS - len(slots) - 3
    if sum(map(len, slots)) > budget:
        while sum(map(len, slots)) > budget:
            longest = max(range(len(slots)), key=lambda index: len(slots[index]))
            slots[longest].pop()
    remaining = budget - sum(map(len, slots))
    left_count = min(len(before_ids), (remaining + 1) // 2)
    right_count = min(len(after_ids), remaining - left_count)
    left_count = min(len(before_ids), remaining - right_count)
    ids = [tokenizer.cls_token_id]
    if left_count:
        ids.extend(before_ids[-left_count:])
    positions = []
    for slot in slots:
        positions.append(len(ids))
        ids.append(mask)
        ids.extend(slot)
    if right_count:
        ids.append(sep)
        ids.extend(after_ids[:right_count])
    ids.append(sep)
    return ids, positions

