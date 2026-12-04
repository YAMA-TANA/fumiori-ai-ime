"""Local user dictionary store with instant AI warm-up and TSV import/export.

Stored at ``%LOCALAPPDATA%\\YamatanaAIIME\\user_dictionary.json`` (UTF-8).
Both the Python AI Ranker and the Mozc C++ ``AiRewriter`` read this file so
newly registered words take effect immediately (0 ms, no restart required)
and are preserved cleanly across upgrades.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import unicodedata

from product_settings import product_data_dir

USER_DICTIONARY_SCHEMA = 1

POS_CHOICES: Tuple[str, ...] = (
    "名詞",
    "固有名詞",
    "人名",
    "組織",
    "地名",
    "短縮よみ",
    "動詞",
    "形容詞",
    "副詞",
    "顔文字",
    "記号",
)

_KATAKANA_START = 0x30A1
_KATAKANA_END = 0x30F6


@dataclass
class UserDictionaryEntry:
    reading: str
    word: str
    pos: str = "名詞"
    comment: str = ""
    created_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def default_user_dictionary_path() -> Path:
    return product_data_dir() / "user_dictionary.json"


def normalize_reading(reading: str) -> str:
    """Normalize katakana / full-width ASCII reading into clean hiragana/ASCII."""
    text = unicodedata.normalize("NFKC", str(reading or "")).strip()
    chars: List[str] = []
    for ch in text:
        code = ord(ch)
        if _KATAKANA_START <= code <= _KATAKANA_END:
            chars.append(chr(code - 0x60))
        else:
            chars.append(ch)
    return "".join(chars).strip()


def validate_entry(reading: str, word: str, pos: str = "名詞", comment: str = "") -> UserDictionaryEntry:
    norm_reading = normalize_reading(reading)
    clean_word = str(word or "").strip()
    if not norm_reading:
        raise ValueError("よみを入力してください。")
    if len(norm_reading) > 128:
        raise ValueError("よみが長すぎます（128文字以内）。")
    if any(ch in norm_reading for ch in "\r\n\t"):
        raise ValueError("よみに改行やタブは使えません。")
    if not clean_word:
        raise ValueError("単語を入力してください。")
    if len(clean_word) > 256:
        raise ValueError("単語が長すぎます（256文字以内）。")
    if any(ch in clean_word for ch in "\r\n\t"):
        raise ValueError("単語に改行やタブは使えません。")
    clean_pos = str(pos or "名詞").strip()
    if clean_pos not in POS_CHOICES:
        clean_pos = "名詞"
    clean_comment = str(comment or "").replace("\r", " ").replace("\n", " ").replace("\t", " ").strip()[:120]
    return UserDictionaryEntry(
        reading=norm_reading,
        word=clean_word,
        pos=clean_pos,
        comment=clean_comment,
        created_at=time.time(),
    )


def load_user_dictionary(path: Optional[str | Path] = None) -> List[UserDictionaryEntry]:
    dict_path = Path(path) if path else default_user_dictionary_path()
    if not dict_path.exists():
        return []
    try:
        raw = json.loads(dict_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return []
    items = raw.get("entries", []) if isinstance(raw, dict) else []
    entries: List[UserDictionaryEntry] = []
    seen: set[Tuple[str, str]] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            entry = validate_entry(
                item.get("reading", ""),
                item.get("word", ""),
                item.get("pos", "名詞"),
                item.get("comment", ""),
            )
            entry.created_at = float(item.get("created_at", 0.0) or 0.0)
        except (ValueError, TypeError):
            continue
        key = (entry.reading, entry.word)
        if key not in seen:
            seen.add(key)
            entries.append(entry)
    return entries


def save_user_dictionary(
    entries: Sequence[UserDictionaryEntry],
    path: Optional[str | Path] = None,
) -> Path:
    dict_path = Path(path) if path else default_user_dictionary_path()
    dict_path.parent.mkdir(parents=True, exist_ok=True)
    deduped: List[UserDictionaryEntry] = []
    seen: set[Tuple[str, str]] = set()
    for item in entries:
        key = (item.reading, item.word)
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    payload = {
        "schema": USER_DICTIONARY_SCHEMA,
        "updated_at": time.time(),
        "entries": [entry.to_dict() for entry in deduped],
    }
    tmp = dict_path.with_suffix(dict_path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, dict_path)
    return dict_path


def add_user_dictionary_entry(
    reading: str,
    word: str,
    pos: str = "名詞",
    comment: str = "",
    path: Optional[str | Path] = None,
) -> Tuple[UserDictionaryEntry, List[UserDictionaryEntry]]:
    entry = validate_entry(reading, word, pos, comment)
    entries = load_user_dictionary(path)
    entries = [
        item for item in entries
        if not (item.reading == entry.reading and item.word == entry.word)
    ]
    entries.insert(0, entry)
    save_user_dictionary(entries, path)
    return entry, entries


def delete_user_dictionary_entry(
    reading: str,
    word: str,
    path: Optional[str | Path] = None,
) -> List[UserDictionaryEntry]:
    norm_reading = normalize_reading(reading)
    clean_word = str(word or "").strip()
    entries = [
        item for item in load_user_dictionary(path)
        if not (item.reading == norm_reading and item.word == clean_word)
    ]
    save_user_dictionary(entries, path)
    return entries


def parse_bulk_dictionary_text(text: str) -> Tuple[List[UserDictionaryEntry], List[str]]:
    """Parse TSV / CSV / MS-IME / Mozc-style bulk dictionary lines.

    Accepts lines in ``reading<TAB>word[<TAB>pos[<TAB>comment]]`` or
    ``reading,word[,pos[,comment]]`` or ``reading word`` format.
    """
    entries: List[UserDictionaryEntry] = []
    errors: List[str] = []
    for line_no, raw_line in enumerate(str(text or "").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        if "\t" in line:
            parts = [p.strip() for p in line.split("\t")]
        elif "," in line:
            parts = [p.strip() for p in line.split(",")]
        else:
            parts = re.split(r"[\s\u3000]+", line, maxsplit=3)
        if len(parts) < 2:
            errors.append(f"{line_no}行目: よみと単語を区切って入力してください")
            continue
        reading = parts[0]
        word = parts[1]
        pos = parts[2] if len(parts) >= 3 and parts[2] else "名詞"
        comment = parts[3] if len(parts) >= 4 else ""
        try:
            entries.append(validate_entry(reading, word, pos, comment))
        except ValueError as exc:
            errors.append(f"{line_no}行目: {exc}")
    return entries, errors


def import_bulk_dictionary_text(
    text: str,
    path: Optional[str | Path] = None,
) -> Tuple[int, List[str], List[UserDictionaryEntry]]:
    parsed, errors = parse_bulk_dictionary_text(text)
    existing = load_user_dictionary(path)
    existing_keys = {(e.reading, e.word) for e in existing}
    added = 0
    for entry in reversed(parsed):
        key = (entry.reading, entry.word)
        if key not in existing_keys:
            existing.insert(0, entry)
            existing_keys.add(key)
            added += 1
    if added:
        save_user_dictionary(existing, path)
    return added, errors, existing


def export_dictionary_tsv(entries: Sequence[UserDictionaryEntry]) -> str:
    """Export entries in Google Japanese Input / Mozc TSV format."""
    lines = [
        f"{e.reading}\t{e.word}\t{e.pos}\t{e.comment}".rstrip("\t")
        for e in entries
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def build_reading_lookup(entries: Iterable[UserDictionaryEntry]) -> Dict[str, List[str]]:
    """Build ``normalized_reading -> [words...]`` map preserving entry priority."""
    lookup: Dict[str, List[str]] = {}
    for entry in entries:
        bucket = lookup.setdefault(entry.reading, [])
        if entry.word not in bucket:
            bucket.append(entry.word)
    return lookup
