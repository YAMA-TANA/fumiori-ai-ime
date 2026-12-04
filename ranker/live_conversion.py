"""Space-free live conversion session with user-editable segment boundaries.

Designed around four UX guarantees:
1. Space-free live conversion: converts reading into context-aware kanji as the
   user types, using cache-only dot-product ranking (<1 ms).
2. Human boundary control: users can freely expand/shrink any segment boundary
   (e.g. Shift+Left / Shift+Right); resized segments are locked against AI
   overwrites.
3. Human candidate priority: selecting an alternate candidate locks the segment
   and teaches the ranker on commit so the AI never repeats the mistake.
4. Zero blocking cache misses: context and candidate embeddings are prefetched
   proactively on commit and during typing so live updates never stall.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence


def _default_lexicon_path() -> Optional[Path]:
    root = Path(__file__).resolve().parents[1]
    candidate = root / "data" / "massive_homophone_database.json"
    return candidate if candidate.exists() else None


class LocalCandidateDictionary:
    """Fast longest-match Japanese segmenter backed by the local homophone DB."""

    def __init__(self, entries: Optional[Dict[str, List[str]]] = None) -> None:
        self._entries: Dict[str, List[str]] = {}
        self._max_key_len = 1
        if entries is not None:
            for reading, cands in entries.items():
                clean = [str(c) for c in cands if str(c)]
                if reading and clean:
                    self._entries[str(reading)] = clean
                    self._max_key_len = max(self._max_key_len, len(str(reading)))

    @classmethod
    def from_default_database(cls) -> "LocalCandidateDictionary":
        path = _default_lexicon_path()
        entries: Dict[str, List[str]] = {}
        if path is not None:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                for reading, payload in raw.items():
                    cands = payload.get("candidates", []) if isinstance(payload, dict) else []
                    if reading and cands:
                        entries[str(reading)] = [str(c) for c in cands if str(c)]
            except (OSError, json.JSONDecodeError):
                pass
        # Common functional suffixes and high-frequency phrases for smooth UX demos.
        builtins = {
            "けっさい": ["決済", "決裁", "ケッサイ", "けっさい"],
            "けっさいされた": ["決済された", "決裁された", "ケッサイサレタ"],
            "しりょう": ["資料", "史料", "飼料", "シリョウ"],
            "しりょうを": ["資料を", "史料を", "飼料を", "シリョウヲ"],
            "かくにん": ["確認", "各員", "カクニン"],
            "かくにんした": ["確認した", "各員した", "カクニンシタ"],
            "はな": ["花", "鼻", "華", "端", "ハナ"],
            "はなが": ["花が", "鼻が", "華が", "ハナガ"],
            "あめ": ["雨", "飴", "アメ", "あめ"],
            "あめだ": ["雨だ", "飴だ", "アメダ", "あめだ"],
            "いこう": ["以降", "移行", "意向", "イコウ"],
            "いこうして": ["以降して", "移行して", "意向して"],
            "しこう": ["思考", "施行", "試行", "指向", "シコウ"],
            "しこうした": ["思考した", "試行した", "施行した"],
            "こうせい": ["構成", "校正", "公正", "更生", "コウセイ"],
            "せいさん": ["生産", "精算", "清算", "セイサン"],
            "ほしょう": ["保証", "補償", "保障", "ホショウ"],
            "なおす": ["直す", "治す", "ナオス"],
            "ふる": ["降る", "振る", "フル", "ふる"],
            "はかる": ["図る", "計る", "測る", "量る", "謀る"],
            "くらうど": ["クラウド", "くらうど"],
            "しすてむ": ["システム", "しすてむ"],
            "ぱそこん": ["パソコン", "ぱそこん"],
            "を": ["を"],
            "が": ["が"],
            "は": ["は"],
            "に": ["に"],
            "で": ["で"],
            "の": ["の"],
            "と": ["と"],
            "へ": ["へ"],
            "も": ["も"],
            "た": ["た"],
            "だ": ["だ"],
            "した": ["した"],
            "する": ["する"],
            "された": ["された"],
            "います": ["います"],
            "です": ["です"],
            "ます": ["ます"],
        }
        for reading, cands in builtins.items():
            existing = entries.get(reading, [])
            merged = list(dict.fromkeys([*cands, *existing]))
            entries[reading] = merged
        return cls(entries)

    def lookup(self, reading: str) -> List[str]:
        if not reading:
            return []
        found = self._entries.get(reading)
        if found:
            return list(found[:10])
        return [reading]

    def segment(self, reading: str) -> List[str]:
        """Greedy longest-match segmentation with safe single-character fallback."""
        if not reading:
            return []
        segments: List[str] = []
        pos = 0
        length = len(reading)
        while pos < length:
            matched: Optional[str] = None
            upper = min(length, pos + self._max_key_len)
            for end in range(upper, pos, -1):
                chunk = reading[pos:end]
                if chunk in self._entries:
                    matched = chunk
                    break
            if matched is not None:
                segments.append(matched)
                pos += len(matched)
            else:
                # Merge consecutive unknown characters into one editable segment.
                start = pos
                pos += 1
                while pos < length:
                    has_next = any(
                        reading[pos:end] in self._entries
                        for end in range(min(length, pos + self._max_key_len), pos, -1)
                    )
                    if has_next:
                        break
                    pos += 1
                segments.append(reading[start:pos])
        return segments


@dataclass
class LiveSegment:
    reading: str
    candidates: List[str]
    selected_index: int = 0
    ai_promoted_index: Optional[int] = None
    user_locked: bool = False
    boundary_resized: bool = False
    confidence: float = 0.5

    @property
    def surface(self) -> str:
        if not self.candidates:
            return self.reading
        return self.candidates[min(self.selected_index, len(self.candidates) - 1)]


@dataclass
class LiveUpdateMetrics:
    latency_ms: float = 0.0
    cache_hit: bool = True
    ai_promoted_segments: int = 0
    locked_segments: int = 0
    segment_count: int = 0


class LiveConversionSession:
    """Interactive space-free live conversion controller."""

    def __init__(
        self,
        ranker: Any,
        dictionary: Optional[LocalCandidateDictionary] = None,
        *,
        committed_text: str = "",
        candidate_provider: Optional[Callable[[str], List[str]]] = None,
        segmenter: Optional[Callable[[str], List[str]]] = None,
    ) -> None:
        self.ranker = ranker
        self.dictionary = dictionary or LocalCandidateDictionary.from_default_database()
        self._lookup = candidate_provider or self.dictionary.lookup
        self._segmenter = segmenter or self.dictionary.segment
        self.committed_text = str(committed_text)
        self.raw_reading = ""
        self.segments: List[LiveSegment] = []
        self.focused_index: int = 0
        self.last_metrics = LiveUpdateMetrics()
        self._request_counter = 0

        if self.committed_text:
            self._prefetch_committed_context()

    def _next_request_id(self, prefix: str) -> str:
        self._request_counter += 1
        return f"{prefix}-{self._request_counter}"

    def _prefetch_committed_context(self) -> None:
        if not self.committed_text:
            return
        req = {
            "request_id": self._next_request_id("ctx"),
            "inference_trigger": "context_prefetch",
            "segments": [{
                "id": "post-commit-context",
                "preceding_text": self.committed_text,
                "following_text": "",
                "read": "",
                "candidates": [{"id": "c0", "text": "文脈", "rank": 1}],
            }],
        }
        if hasattr(self.ranker, "prefetch_context_batch_async"):
            self.ranker.prefetch_context_batch_async(req)
        elif hasattr(self.ranker, "prefetch_context_batch"):
            self.ranker.prefetch_context_batch(req)

    def set_committed_text(self, text: str) -> None:
        self.committed_text = str(text)
        self._prefetch_committed_context()

    def update_reading(self, reading: str, *, allow_sync_warmup: bool = False) -> str:
        """Update the live composition reading without requiring Space."""
        self.raw_reading = str(reading)
        if not self.raw_reading:
            self.segments = []
            self.focused_index = 0
            self.last_metrics = LiveUpdateMetrics()
            return ""

        pieces = self._segmenter(self.raw_reading)
        self.segments = [
            LiveSegment(reading=piece, candidates=self._lookup(piece) or [piece])
            for piece in pieces
        ]
        self.focused_index = min(self.focused_index, max(0, len(self.segments) - 1))
        self._apply_live_ranking(allow_sync_warmup=allow_sync_warmup)
        return self.preview_text

    def _build_batch_request(self, trigger: str) -> tuple[Dict[str, Any], List[int]]:
        batch_segments = []
        segment_indices: List[int] = []
        running_prefix = self.committed_text
        for idx, seg in enumerate(self.segments):
            if not seg.user_locked and not seg.boundary_resized and len(seg.candidates) >= 2:
                following = "".join(s.surface for s in self.segments[idx + 1:])
                batch_segments.append({
                    "id": f"s{idx}",
                    "preceding_text": running_prefix,
                    "following_text": following,
                    "read": seg.reading,
                    "candidates": [
                        {"id": f"c{c_idx}", "text": text, "rank": c_idx + 1}
                        for c_idx, text in enumerate(seg.candidates[:10])
                    ],
                })
                segment_indices.append(idx)
            running_prefix += seg.surface
        return (
            {
                "request_id": self._next_request_id(trigger),
                "inference_trigger": trigger,
                "segments": batch_segments,
            },
            segment_indices,
        )

    def _apply_live_ranking(self, *, allow_sync_warmup: bool = False) -> None:
        started = time.perf_counter()
        req, indices = self._build_batch_request("realtime")
        if not req["segments"]:
            self.last_metrics = LiveUpdateMetrics(
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
                cache_hit=True,
                ai_promoted_segments=0,
                locked_segments=sum(1 for s in self.segments if s.user_locked or s.boundary_resized),
                segment_count=len(self.segments),
            )
            return

        cache_hit = True
        if allow_sync_warmup and hasattr(self.ranker, "prefetch_batch"):
            self.ranker.prefetch_batch(req)
        if hasattr(self.ranker, "rank_realtime_batch"):
            res = self.ranker.rank_realtime_batch(req)
            cache_hit = getattr(res, "cacheable", True) is not False
        else:
            res = self.ranker.rank_batch(req)

        promoted = 0
        by_id = {item["id"]: item for item in res.get("segments", [])}
        for seg_idx in indices:
            seg = self.segments[seg_idx]
            result = by_id.get(f"s{seg_idx}")
            if result is None:
                continue
            seg.confidence = float(result.get("confidence", 0.5))
            winner_id = str(result.get("winner_id", "c0"))
            if seg.confidence >= 0.65 and winner_id.startswith("c"):
                try:
                    winner_idx = int(winner_id[1:])
                except ValueError:
                    winner_idx = 0
                if 0 <= winner_idx < len(seg.candidates):
                    seg.selected_index = winner_idx
                    if winner_idx > 0:
                        seg.ai_promoted_index = winner_idx
                        promoted += 1

        self.last_metrics = LiveUpdateMetrics(
            latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            cache_hit=cache_hit,
            ai_promoted_segments=promoted,
            locked_segments=sum(1 for s in self.segments if s.user_locked or s.boundary_resized),
            segment_count=len(self.segments),
        )

    def resize_segment(self, segment_index: int, delta_chars: int) -> bool:
        """Let the user freely expand (+N) or shrink (-N) a segment boundary.

        Resized segments are immediately marked ``boundary_resized=True`` and
        ``user_locked=True`` so AI never overwrites the human's chosen unit.
        """
        if not self.segments or delta_chars == 0:
            return False
        if not (0 <= segment_index < len(self.segments)):
            return False

        seg = self.segments[segment_index]
        if delta_chars > 0:
            # Absorb characters from following segment(s).
            tail_reading = "".join(s.reading for s in self.segments[segment_index + 1:])
            if not tail_reading:
                return False
            take = min(delta_chars, len(tail_reading))
            new_reading = seg.reading + tail_reading[:take]
            remaining = tail_reading[take:]
        else:
            # Shrink current segment and push trailing chars into the rest.
            shrink = min(-delta_chars, len(seg.reading) - 1)
            if shrink <= 0:
                return False
            new_reading = seg.reading[:-shrink]
            moved = seg.reading[-shrink:]
            remaining = moved + "".join(s.reading for s in self.segments[segment_index + 1:])

        new_seg = LiveSegment(
            reading=new_reading,
            candidates=self._lookup(new_reading) or [new_reading],
            selected_index=0,
            user_locked=True,
            boundary_resized=True,
        )
        rest_pieces = self._segmenter(remaining) if remaining else []
        rest_segments = [
            LiveSegment(reading=piece, candidates=self._lookup(piece) or [piece])
            for piece in rest_pieces
        ]
        self.segments = self.segments[:segment_index] + [new_seg] + rest_segments
        self.focused_index = segment_index
        # Re-rank only unlocked trailing segments; the resized segment stays locked.
        self._apply_live_ranking(allow_sync_warmup=False)
        return True

    def select_candidate(self, segment_index: int, candidate_index: int) -> bool:
        """Explicitly select a candidate for a segment and lock it against AI."""
        if not (0 <= segment_index < len(self.segments)):
            return False
        seg = self.segments[segment_index]
        if not (0 <= candidate_index < len(seg.candidates)):
            return False
        seg.selected_index = candidate_index
        seg.user_locked = True
        self.focused_index = segment_index
        # Downstream unlocked segments can refine using the user's new prefix.
        self._apply_live_ranking(allow_sync_warmup=False)
        return True

    def cycle_candidate(self, segment_index: int, step: int = 1) -> bool:
        if not (0 <= segment_index < len(self.segments)):
            return False
        seg = self.segments[segment_index]
        if not seg.candidates:
            return False
        next_index = (seg.selected_index + step) % len(seg.candidates)
        return self.select_candidate(segment_index, next_index)

    def commit(self) -> str:
        """Commit the current composition, teach any human overrides, and warm next context."""
        if not self.segments:
            return ""
        feedback_segments = []
        running_prefix = self.committed_text
        for idx, seg in enumerate(self.segments):
            chosen = seg.surface
            # If the user overrode an AI choice or manually locked a candidate,
            # teach the ranker so it respects the user's choice next time.
            if seg.user_locked and len(seg.candidates) >= 2:
                rejected = ""
                if (
                    seg.ai_promoted_index is not None
                    and seg.ai_promoted_index != seg.selected_index
                    and seg.ai_promoted_index < len(seg.candidates)
                ):
                    rejected = seg.candidates[seg.ai_promoted_index]
                elif seg.selected_index != 0:
                    rejected = seg.candidates[0]
                if rejected and rejected != chosen:
                    feedback_segments.append({
                        "id": f"fb{idx}",
                        "preceding_text": running_prefix,
                        "following_text": "",
                        "read": seg.reading,
                        "candidates": [
                            {"id": "c0", "text": chosen, "rank": 1},
                            {"id": "c1", "text": rejected, "rank": 2},
                        ],
                    })
            running_prefix += chosen

        if feedback_segments and hasattr(self.ranker, "record_feedback_batch"):
            self.ranker.record_feedback_batch({
                "request_id": self._next_request_id("fb"),
                "inference_trigger": "feedback",
                "segments": feedback_segments,
            })

        committed_piece = self.preview_text
        self.committed_text += committed_piece
        self.raw_reading = ""
        self.segments = []
        self.focused_index = 0
        self._prefetch_committed_context()
        return committed_piece

    @property
    def preview_text(self) -> str:
        return "".join(seg.surface for seg in self.segments)
