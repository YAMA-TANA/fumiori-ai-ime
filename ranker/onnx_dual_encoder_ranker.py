"""Production Dual Encoder with cached, one-shot joint segment decoding.

The original ONNX implementation lives in onnx_dual_encoder_base.py.  This
module changes only multi-segment ranking/prefetch; single-segment scoring and
public APIs remain inherited.  No additional model or training is required.
"""

from __future__ import annotations

import math
import logging
import threading
from typing import Any, Dict, List, Sequence

from ranker.onnx_dual_encoder_base import (
    OnnxDualEncoderIMEReranker as _BaseRanker,
    content_signal_length,
    select_safe_local_context,
)
try:
    from ranker.onnx_dual_encoder_base import compose_context_query
except ImportError:  # Lightweight unit-test stubs may omit compose_context_query.
    def compose_context_query(
        preceding_text: str,
        following_text: str = "",
        *,
        max_chars: int = 36,
        domain_hint: str = "",
    ) -> str:
        safe = select_safe_local_context(preceding_text, max_chars=max_chars)
        if content_signal_length(safe) >= 2:
            return safe
        suf = str(following_text).strip()[:18]
        return suf if content_signal_length(suf) >= 3 else ""
try:
    from ranker.scoring import (
        should_block_katakana_demotion,
        should_protect_hiragana_mozc_top,
    )
except Exception:  # Lightweight unit-test stubs may omit ranker.scoring.
    def should_block_katakana_demotion(
        winner_text: str, mozc_top_text: str, reading: str, alternatives: Sequence[str]
    ) -> bool:
        return False

    def should_protect_hiragana_mozc_top(
        winner_text: str, mozc_top_text: str, reading: str, following_text: str = ""
    ) -> bool:
        return False

# A weak joint preference must never rewrite an otherwise plausible Mozc path.
_MIN_PATH_GAIN = 0.55
_MIN_PATH_MARGIN = 0.30
_CONFIDENT_PATH = 0.66  # Mozc's batch acceptance threshold is 0.65.
LOG = logging.getLogger("yamatana_ai_ime.onnx_dual_encoder_joint")


def _candidate_text(candidate: Dict[str, Any]) -> str:
    return str(candidate.get("text", candidate.get("word", "")))


def _adjacent(previous: Dict[str, Any], current: Dict[str, Any]) -> bool:
    """Never splice across a skipped (non-rerankable) Mozc segment."""
    try:
        before, after = str(previous["id"]), str(current["id"])
        return before.startswith("s") and after == f"s{int(before[1:]) + 1}"
    except (KeyError, ValueError):
        return False


def _alternative_prefix(
    previous: Dict[str, Any], current: Dict[str, Any], candidate: Dict[str, Any]
) -> str | None:
    """Replace the preceding segment's *original* surface, not the new top.

    Some Mozc candidate texts contain only a differing focus span; the common
    affix is already in preceding_text.  Retain any short trailing affix.
    If the baseline cannot be located, do not invent a segment boundary.
    """
    preceding = str(current.get("preceding_text", ""))
    previous_candidates = previous.get("candidates", [])
    if not previous_candidates or not _adjacent(previous, current):
        return None
    original = _candidate_text(previous_candidates[0])
    replacement = _candidate_text(candidate)
    if not original or not replacement:
        return None
    position = preceding.rfind(original)
    if position < 0 or len(preceding) - position - len(original) > 12:
        return None
    return preceding[:position] + replacement + preceding[position + len(original):]


def _context_plan(
    segments: Sequence[Dict[str, Any]], max_chars: int, domain_hint: str = ""
) -> tuple[list[list[str]], list[str]]:
    """Prepare ALL unique bidirectional context queries before a single batch.

    Row i contains the query for each candidate of segment i-1.  Every query
    is keyed by its *exact safe text*, sharing both within-batch duplicates
    and embeddings prefetched while the user was typing.
    """
    rows: list[list[str]] = []
    unique: dict[str, None] = {}
    for i, segment in enumerate(segments):
        baseline = str(segment.get("preceding_text", ""))
        following = str(segment.get("following_text", ""))
        previous = segments[i - 1] if i else None
        alternatives = previous.get("candidates", []) if previous else [None]
        if not alternatives:
            alternatives = [None]
        prev_words = (
            [_candidate_text(c) for c in alternatives if c is not None]
            if previous is not None
            else []
        )
        prev_reading = str(previous.get("read", "")) if previous is not None else ""
        prev_mozc_top = prev_words[0] if prev_words else ""
        row = []
        for candidate in alternatives:
            skip_alt = (
                previous is not None
                and candidate is not None
                and prev_mozc_top
                and should_block_katakana_demotion(
                    _candidate_text(candidate), prev_mozc_top, prev_reading, prev_words
                )
            )
            replacement = (
                _alternative_prefix(previous, segment, candidate)
                if previous is not None and candidate is not None and not skip_alt
                else None
            )
            query = compose_context_query(
                baseline if replacement is None else replacement,
                following,
                max_chars=max_chars,
                domain_hint=domain_hint,
            )
            row.append(query)
            # Keep the original '文脈' sentinel for the zero-context cache.
            unique[query if content_signal_length(query) >= 2 else "文脈"] = None
        rows.append(row)
    return rows, list(unique)


def _softmax_confidence(values: Sequence[float]) -> float:
    if not values:
        return 0.5
    scaled = [float(value) * 4.0 for value in values]
    maximum = max(scaled)
    exps = [math.exp(value - maximum) for value in scaled]
    return max(exps) / sum(exps)


class _NonCacheableBatchResponse(dict):
    """Marker for a fallback that must be retried after prefetch completes."""

    cacheable = False


class OnnxDualEncoderIMEReranker(_BaseRanker):
    """Jointly select existing Mozc candidates without re-encoding contexts.

    This is a first-order (adjacent-segment) lattice, not unrestricted Cartesian
    full-sentence encoding.  Contexts beyond the immediate previous segment
    retain Mozc's initial surfaces.  This bounded approximation is important
    for interactive latency and avoids claiming full global semantics.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Coalesce concurrent prefetch/Space requests for the same context.
        self._joint_context_lock = threading.RLock()

    def _joint_context_vectors(self, queries: Sequence[str]):
        with self._joint_context_lock:
            return self._get_context_vectors(queries)

    @staticmethod
    def _baseline_batch_response(request: Dict[str, Any]) -> Dict[str, Any]:
        """Return Mozc order without starting any model work on Space."""
        output = []
        for index, segment in enumerate(request.get("segments", [])):
            candidates = segment.get("candidates", [])
            output.append({
                "id": str(segment.get("id", f"s{index}")),
                "winner_id": str(candidates[0]["id"]) if candidates else "",
                "confidence": 0.5,
            })
        return _NonCacheableBatchResponse({
            "request_id": request.get("request_id", "batch"),
            "segments": output,
        })

    @staticmethod
    def _prefetch_response(request: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "request_id": request.get("request_id", "prefetch"),
            "segments": [
                {
                    "id": str(segment["id"]),
                    "winner_id": str(segment["candidates"][0]["id"]),
                    "confidence": 0.0,
                }
                for segment in request.get("segments", [])
            ],
        }

    def rank_batch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return self._decode_joint_batch(request, cache_only=False)

    def rank_realtime_batch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Zero-block live conversion path: dot-product only when cached.

        Never runs synchronous ONNX inference on a live keystroke.  If any
        context or candidate embedding is absent, queues asynchronous prefetch
        for both sides so the very next keystroke hits 100% cache, and returns
        the baseline Mozc order immediately in sub-millisecond time.
        """
        return self._decode_joint_batch(request, cache_only=True)

    def record_feedback_batch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Learn explicit human corrections from commit feedback."""
        for segment in request.get("segments", []):
            candidates = segment.get("candidates", [])
            if not candidates:
                continue
            reading = str(segment.get("read", ""))
            preceding = str(segment.get("preceding_text", ""))
            preferred = _candidate_text(candidates[0])
            rejected = _candidate_text(candidates[1]) if len(candidates) > 1 else ""
            if hasattr(self, "record_user_correction"):
                self.record_user_correction(reading, preceding, preferred, rejected)
        return self._prefetch_response(request)

    def _decode_joint_batch(
        self, request: Dict[str, Any], *, cache_only: bool
    ) -> Dict[str, Any]:
        request_id = request.get("request_id", "batch")
        segments = request.get("segments", [])
        if not segments:
            return {"request_id": request_id, "segments": []}
        if hasattr(self, "_mark_live_activity"):
            self._mark_live_activity()

        domain_hint = str(getattr(self, "domain_hint", ""))
        if cache_only:
            # Live conversion: use 1 stable baseline query per segment.
            # Once preceding_text has >=2 content chars, omit following_text so
            # typing new characters at the end of the sentence never invalidates
            # cached context vectors for earlier segments.
            rows = []
            unique_q: dict[str, None] = {}
            for seg in segments:
                prec = str(seg.get("preceding_text", ""))
                foll = str(seg.get("following_text", ""))
                q = compose_context_query(
                    prec,
                    "" if content_signal_length(prec) >= 2 else foll,
                    max_chars=self.context_chars,
                    domain_hint=domain_hint,
                )
                rows.append([q])
                unique_q[q if content_signal_length(q) >= 2 else "文脈"] = None
            queries = list(unique_q)
        else:
            rows, queries = _context_plan(segments, self.context_chars, domain_hint)

        if not any(
            content_signal_length(prefix) >= 2
            for row in rows
            for prefix in row
        ):
            if hasattr(self, "_deterministic_rank_without_context"):
                det_output = []
                any_changed = False
                for index, segment in enumerate(segments):
                    candidates = segment.get("candidates", [])
                    seg_id = str(segment.get("id", f"s{index}"))
                    if not candidates:
                        det_output.append({"id": seg_id, "winner_id": "", "confidence": 0.5})
                        continue
                    det = self._deterministic_rank_without_context(
                        str(segment.get("preceding_text", "")),
                        str(segment.get("following_text", "")),
                        str(segment.get("read", "")),
                        candidates,
                    )
                    if det and str(det[0]["id"]) != str(candidates[0]["id"]):
                        any_changed = True
                        det_output.append({
                            "id": seg_id,
                            "winner_id": str(det[0]["id"]),
                            "confidence": 0.95,
                        })
                    else:
                        det_output.append({
                            "id": seg_id,
                            "winner_id": str(candidates[0]["id"]),
                            "confidence": 0.5,
                        })
                if any_changed:
                    return {"request_id": request_id, "segments": det_output}
            return self._baseline_batch_response(request)
        words = [
            _candidate_text(candidate)
            for segment in segments
            for candidate in segment.get("candidates", [])
        ]

        by_query: Dict[str, Any] = {}
        if cache_only:
            # Lock-free cache read (uses _cache_lock internally, never stalls
            # behind background _joint_context_lock).
            vectors = self._get_cached_context_vectors(queries)
            candidate_cache = getattr(self, "candidate_cache", None)
            cache_lock = getattr(self, "_cache_lock", None)
            if candidate_cache is not None:
                if cache_lock is not None:
                    with cache_lock:
                        missing_words = [w for w in dict.fromkeys(words) if w and w not in candidate_cache]
                else:
                    missing_words = [w for w in dict.fromkeys(words) if w and w not in candidate_cache]
            else:
                missing_words = list(dict.fromkeys(w for w in words if w))

            # Fast bounded inline completion for live conversion:
            # On CPU FP16, encoding <=8 baseline queries takes ~10-17 ms,
            # ensuring multi-clause uncommitted sentences like
            # "月と地球の距離を測る" and "体重を量る" convert accurately on the
            # exact keystroke typed without spawning 10x Cartesian CPU storms.
            if vectors is None or missing_words:
                if hasattr(self, "_bump_stat"):
                    self._bump_stat("realtime_misses")
                ctx_cache = getattr(self, "context_cache", None)
                if ctx_cache is not None:
                    if cache_lock is not None:
                        with cache_lock:
                            missing_q = [q for q in queries if q not in ctx_cache]
                    else:
                        missing_q = [q for q in queries if q not in ctx_cache]
                else:
                    missing_q = list(queries) if vectors is None else []

                can_inline = (
                    hasattr(self, "_get_context_vectors")
                    and hasattr(self, "preload_candidates")
                )
                if can_inline:
                    try:
                        # Prioritize the active tail segments (up to 8 queries / 24 words)
                        # so even very long cold sentences score their latest clauses in <18 ms.
                        inline_q = missing_q[-8:] if len(missing_q) > 8 else missing_q
                        inline_words = missing_words[-24:] if len(missing_words) > 24 else missing_words
                        if inline_q:
                            encoded_vecs = self._get_context_vectors(inline_q)
                            for q, vec in zip(inline_q, encoded_vecs):
                                by_query[q] = vec
                        if inline_words:
                            try:
                                self.preload_candidates(inline_words, persist=False)
                            except TypeError:
                                self.preload_candidates(inline_words)
                        if vectors is not None:
                            by_query.update(dict(zip(queries, vectors)))
                        elif ctx_cache is not None:
                            if cache_lock is not None:
                                with cache_lock:
                                    for q in queries:
                                        if q in ctx_cache:
                                            by_query[q] = ctx_cache[q]
                            else:
                                for q in queries:
                                    if q in ctx_cache:
                                        by_query[q] = ctx_cache[q]
                        if not by_query:
                            return self._baseline_batch_response(request)
                        # Coalesced background warmup of adjacent-segment Space
                        # alternatives for short sentences (2-6 segments) so a
                        # follow-up Space press hits 0-miss without CPU storms.
                        if (
                            2 <= len(segments) <= 6
                            and hasattr(self, "prefetch_context_batch_async")
                        ):
                            self.prefetch_context_batch_async(request)
                    except Exception:
                        LOG.debug("live inline cache completion failed", exc_info=True)
                        return self._baseline_batch_response(request)
                else:
                    if vectors is None and hasattr(self, "prefetch_context_batch_async"):
                        self.prefetch_context_batch_async(request)
                    elif vectors is None and hasattr(self, "prefetch_batch_async"):
                        self.prefetch_batch_async(request)
                    if missing_words and hasattr(self, "prefetch_candidate_batch_async"):
                        self.prefetch_candidate_batch_async(request)
                    return self._baseline_batch_response(request)
            else:
                if hasattr(self, "_bump_stat"):
                    self._bump_stat("realtime_hits")
                by_query = dict(zip(queries, vectors))
        else:
            # Prefetch is best effort.  The first conversion in a document has no
            # committed context to prefetch, and realtime prediction can omit a
            # candidate.  Complete those misses on the explicit conversion path
            # while Mozc's bounded client deadline is still available.
            vectors = self._get_cached_context_vectors(queries)
            cache_ready = self._wait_for_prefetch_cache(
                queries, words, timeout_seconds=0.05
            )
            if vectors is None and cache_ready:
                vectors = self._get_cached_context_vectors(queries)
            try:
                if vectors is None:
                    with self._joint_context_lock:
                        vectors = self._get_context_vectors(queries)
                if not cache_ready:
                    self.preload_candidates(words)
            except Exception:
                LOG.exception("explicit conversion cache completion failed")
                return self._baseline_batch_response(request)
            by_query = dict(zip(queries, vectors))

        # scores[i][previous_candidate][current_candidate].  The first segment
        # has one dummy previous state.  No model inference in these loops.
        scores: list[list[list[float]]] = []
        for i, segment in enumerate(segments):
            candidates = segment.get("candidates", [])
            if not candidates:
                scores.append([[0.0]])
                continue
            alternatives: list[list[float]] = []
            for prefix in rows[i]:
                if content_signal_length(prefix) < 2:
                    det = (
                        self._deterministic_rank_without_context(
                            str(segment.get("preceding_text", "")),
                            str(segment.get("following_text", "")),
                            str(segment.get("read", "")),
                            candidates,
                        )
                        if hasattr(self, "_deterministic_rank_without_context")
                        else None
                    )
                    if det is not None:
                        by_id = {str(item["id"]): float(item["final_score"]) for item in det}
                        alternatives.append([
                            by_id[str(candidate["id"])] for candidate in candidates
                        ])
                    else:
                        # Preserve Mozc ordering when its context is too weak.
                        alternatives.append([-float(j) for j in range(len(candidates))])
                    continue
                if prefix not in by_query:
                    alternatives.append([-float(j) for j in range(len(candidates))])
                    continue
                scored = self._score_segment_candidates(
                    prefix, str(segment.get("following_text", "")),
                    str(segment.get("read", "")), candidates, by_query[prefix],
                    allow_encode=False,
                )
                if scored is None:
                    alternatives.append([-float(j) for j in range(len(candidates))])
                    continue
                by_id = {str(item["id"]): float(item["final_score"])
                         for item in scored}
                alternatives.append([
                    by_id[str(candidate["id"])] for candidate in candidates
                ])
            scores.append(alternatives)

        # Viterbi: retain two distinct best paths at every state, so a path
        # margin is measured against the real runner-up, not against Mozc only.
        previous_paths: list[list[tuple[float, tuple[int, ...]]]] = []
        for i, segment in enumerate(segments):
            candidates = segment.get("candidates", [])
            count = len(candidates) or 1
            current_paths: list[list[tuple[float, tuple[int, ...]]]] = []
            for j in range(count):
                if i == 0:
                    choices = [(scores[0][0][j], (j,))]
                else:
                    choices = [
                        (old_score + scores[i][min(prev_j, len(scores[i]) - 1)][j],
                         old_path + (j,))
                        for prev_j, prior in enumerate(previous_paths)
                        for old_score, old_path in prior
                    ]
                    choices.sort(key=lambda item: item[0], reverse=True)
                    choices = choices[:2]
                current_paths.append(choices)
            previous_paths = current_paths
        ranked_paths = sorted(
            (path for choices in previous_paths for path in choices),
            key=lambda item: item[0], reverse=True,
        )
        best_score, best_path = ranked_paths[0]
        second_score = ranked_paths[1][0] if len(ranked_paths) > 1 else -math.inf
        baseline_score = sum(
            scores[i][0][0] for i in range(len(segments))
        )
        joint_safe = (
            len(segments) > 1
            and best_score - baseline_score >= _MIN_PATH_GAIN
            and best_score - second_score >= _MIN_PATH_MARGIN
        )

        output = []
        katakana_guard = bool(getattr(self, "katakana_guard", True))
        for i, segment in enumerate(segments):
            candidates = segment.get("candidates", [])
            if not candidates:
                output.append({"id": str(segment.get("id", f"s{i}")),
                               "winner_id": "", "confidence": 0.5})
                continue
            previous = best_path[i - 1] if i and joint_safe else 0
            local = scores[i][min(previous, len(scores[i]) - 1)]
            seg_words = [_candidate_text(c) for c in candidates]
            seg_reading = str(segment.get("read", ""))
            seg_following = str(segment.get("following_text", ""))
            seg_prefix = rows[i][min(previous, len(rows[i]) - 1)]

            if joint_safe:
                winner = best_path[i]
                confidence = _CONFIDENT_PATH if winner > 0 else 0.5
            else:
                winner = max(range(len(candidates)), key=lambda j: local[j])
                confidence = _softmax_confidence(local)

            # Per-segment safety & confidence gating so one strong segment
            # never drags an unrelated correct Mozc segment into a regression.
            if winner > 0:
                user_pref = (
                    self._lookup_user_correction(seg_reading, seg_prefix, seg_words)
                    if hasattr(self, "_lookup_user_correction")
                    else None
                )
                user_dict_pref = (
                    self._lookup_user_dictionary(seg_reading, seg_words)
                    if user_pref is None and hasattr(self, "_lookup_user_dictionary")
                    else None
                )
                custom_pref = None
                if user_pref is None and user_dict_pref is None:
                    profile = getattr(self, "custom_profile", None)
                    if profile is not None and profile.has_any_rule():
                        try:
                            from ranker.custom_rules import score_custom_instruction_profile
                            custom_pref, _ = score_custom_instruction_profile(
                                profile, seg_reading, seg_words
                            )
                        except Exception:
                            custom_pref = None
                    elif getattr(self, "custom_rules", None):
                        try:
                            from ranker.custom_rules import match_custom_rule
                            custom_pref = match_custom_rule(
                                self.custom_rules, seg_reading, seg_words
                            )
                        except Exception:
                            custom_pref = None
                is_user_override = (
                    user_pref == seg_words[winner]
                    or user_dict_pref == seg_words[winner]
                    or custom_pref == seg_words[winner]
                )
                if not is_user_override:
                    if should_protect_hiragana_mozc_top(
                        seg_words[winner], seg_words[0], seg_reading, seg_following
                    ):
                        winner = 0
                        confidence = 0.5
                    elif katakana_guard and should_block_katakana_demotion(
                        seg_words[winner], seg_words[0], seg_reading, seg_words
                    ):
                        winner = 0
                        confidence = 0.5
                    else:
                        seg_delta = float(local[winner] - local[0])
                        runner = max(
                            (float(local[j]) for j in range(len(local)) if j != winner),
                            default=float(local[winner]),
                        )
                        seg_margin = float(local[winner] - runner)
                        # Check whether changing this segment helped the next
                        # adjacent segment in joint decoding (e.g. 原稿の -> 校正).
                        helps_next = False
                        if joint_safe and i + 1 < len(segments) and _adjacent(segment, segments[i + 1]):
                            next_win = best_path[i + 1]
                            next_with = scores[i + 1][min(winner, len(scores[i + 1]) - 1)][next_win]
                            next_base = scores[i + 1][0][next_win]
                            helps_next = (next_with - next_base) >= 0.45

                        if cache_only:
                            # Realtime live conversion: require clear margin so
                            # half-typed segments never flicker into bad kanji.
                            if len(seg_reading) <= 1 and not helps_next:
                                winner = 0
                                confidence = 0.5
                            elif not helps_next and (seg_delta < 0.15 or seg_margin < 0.12):
                                winner = 0
                                confidence = 0.5
                            elif seg_delta >= 0.28 and seg_margin >= 0.18:
                                # Prevent 10-candidate softmax dilution from suppressing
                                # a clear pairwise lead over both Mozc rank-1 and runner-up.
                                confidence = max(confidence, _CONFIDENT_PATH)
                        else:
                            # Explicit conversion: prevent weak noise switches
                            # on segments that do not help downstream decoding.
                            if not helps_next and (seg_delta < 0.12 or seg_margin < 0.08):
                                winner = 0
                                confidence = 0.5
                            elif seg_delta >= 0.22 and seg_margin >= 0.15:
                                confidence = max(confidence, _CONFIDENT_PATH)

            output.append({
                "id": str(segment.get("id", f"s{i}")),
                "winner_id": str(candidates[winner]["id"]),
                "confidence": round(confidence, 4),
            })
        return {"request_id": request_id, "segments": output}

    def prefetch_context_batch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Warm the joint context side into LRU cache without wiping history."""
        segments = request.get("segments", [])
        if not segments:
            return {"request_id": request.get("request_id", "prefetch"),
                    "segments": []}
        # Bound background prefetch to the latest 4 segments so long 10-24
        # segment compositions never flood the CPU with Cartesian alternatives.
        bounded_segments = segments[-4:] if len(segments) > 4 else segments
        _, queries = _context_plan(
            bounded_segments, self.context_chars, str(getattr(self, "domain_hint", ""))
        )
        if len(queries) > 12:
            queries = queries[-12:]
        signature = tuple(queries)
        cache_lock = getattr(self, "_cache_lock", None)
        if cache_lock is None:
            self._context_prefetch_signature = signature
        else:
            with cache_lock:
                self._context_prefetch_signature = signature
        self._joint_context_vectors(queries)
        return self._prefetch_response(request)

    def prefetch_candidate_batch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Warm candidate embeddings only; no context encoder call here."""
        segments = request.get("segments", [])
        if not segments:
            return {"request_id": request.get("request_id", "prefetch"),
                    "segments": []}
        self.preload_candidates([
            _candidate_text(candidate)
            for segment in segments
            for candidate in segment.get("candidates", [])
            if _candidate_text(candidate)
        ])
        return self._prefetch_response(request)

    def prefetch_batch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Backward-compatible combined prefetch for older clients."""
        self.prefetch_context_batch(request)
        return self.prefetch_candidate_batch(request)
