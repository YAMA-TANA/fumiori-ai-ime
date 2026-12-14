"""Production Dual Encoder with cached, one-shot joint segment decoding.

The original ONNX implementation lives in onnx_dual_encoder_base.py.  This
module changes only multi-segment ranking/prefetch; single-segment scoring and
public APIs remain inherited.  No additional model or training is required.
"""

from __future__ import annotations

import math
import logging
import os
import threading
from collections import OrderedDict
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from ranker.repairs import hints
from ranker.case_frames import resolve as resolve_case_frame
from ranker.typo_corrector import permits_typo_promotion
from ranker.protocol import BATCH_SCORE_GAP_REQUEST_PREFIX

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
        should_protect_katakana_mozc_top,
        should_protect_numeric_mozc_top,
        should_protect_symbol_mozc_top,
        english_continuation,
        contextual_english_evidence,
        is_ambiguous_english,
        multislot_collocation_bonus,
    )
except Exception:  # Lightweight unit-test stubs may omit ranker.scoring.
    def english_continuation(raw_ascii, preceding_text, candidate):
        return False

    def contextual_english_evidence(text, prefix, suffix):
        return 0.0

    def is_ambiguous_english(text, reading=""):
        return False

    def multislot_collocation_bonus(prefix, suffix, text):
        return 0.0

    def should_block_katakana_demotion(
        winner_text: str, mozc_top_text: str, reading: str, alternatives: Sequence[str]
    ) -> bool:
        return False

    def should_protect_hiragana_mozc_top(
        winner_text: str, mozc_top_text: str, reading: str, following_text: str = ""
    ) -> bool:
        return False

    def should_protect_katakana_mozc_top(
        winner_text: str, mozc_top_text: str, reading: str = ""
    ) -> bool:
        return False

    def should_protect_numeric_mozc_top(
        winner_text: str,
        mozc_top_text: str,
        reading: str = "",
        preceding_text: str = "",
        following_text: str = "",
    ) -> bool:
        return False

    def should_protect_symbol_mozc_top(
        winner_text: str, mozc_top_text: str, reading: str = ""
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

    multislot_rank_prior = 0.004
    multislot_log_rank_prior = 0.004
    multislot_cost_weight = 0.008
    multislot_wcost_weight = 0.012
    multislot_cost_clip = 8.0
    multislot_history_bonus = 0.015
    multislot_explicit_margin = 0.025
    multislot_realtime_margin = 0.04
    multislot_realtime_context_margin = 0.010
    multislot_realtime_max_inline_encode = 8
    multislot_hysteresis_min_margin = 0.03
    multislot_hysteresis_delta = 0.02
    enable_collocation_bonus = True
    enable_conditional_twopass = True
    twopass_high_margin = 0.06
    twopass_low_margin = 0.035

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._multislot_cache = OrderedDict()
        self._live_hysteresis: OrderedDict[tuple[str, tuple[str, ...]], list[tuple[str, float]]] = OrderedDict()
        self.multislot_rank_prior = 0.004
        self.multislot_log_rank_prior = 0.004
        self.multislot_cost_weight = 0.008
        self.multislot_wcost_weight = 0.012
        self.multislot_cost_clip = 8.0
        # Learned corrections lack right context: treat them as a bounded prior,
        # not a hard override. Explicit user dictionary/custom rules stay strong.
        self.multislot_history_bonus = 0.015
        self.multislot_explicit_margin = 0.025
        self.multislot_realtime_margin = 0.04
        self.multislot_realtime_context_margin = 0.010
        self.multislot_realtime_max_inline_encode = 8
        self.multislot_hysteresis_min_margin = 0.03
        self.multislot_hysteresis_delta = 0.02
        env_colloc = os.environ.get("YAMATANA_COLLOCATION_BONUS", "").strip().lower()
        if env_colloc in {"0", "false", "no", "off"}:
            self.enable_collocation_bonus = False
        elif env_colloc in {"1", "true", "yes", "on"}:
            self.enable_collocation_bonus = True
        else:
            self.enable_collocation_bonus = bool(
                getattr(self, "settings", {}).get("enable_collocation_bonus", True)
            )
        env_twopass = os.environ.get("YAMATANA_CONDITIONAL_TWOPASS", "").strip().lower()
        if env_twopass in {"0", "false", "no", "off"}:
            self.enable_conditional_twopass = False
        elif env_twopass in {"1", "true", "yes", "on"}:
            self.enable_conditional_twopass = True
        else:
            self.enable_conditional_twopass = bool(
                getattr(self, "settings", {}).get("enable_conditional_twopass", True)
            )
        try:
            self.twopass_gpu_max_segments = int(
                os.environ.get("FUMIORI_TWOPASS_GPU_MAX_SEGMENTS", "8")
            )
        except ValueError:
            self.twopass_gpu_max_segments = 8
        if getattr(self, "model_architecture", "v1") == "v2-multislot":
            self._load_multislot_calibration()
        # Coalesce concurrent prefetch/Space requests for the same context.
        self._joint_context_lock = threading.RLock()

    def _load_multislot_calibration(self) -> None:
        path = Path(self.model_path).with_name("ranking_calibration.json")
        if not path.is_file():
            return
        try:
            calibration = json.loads(path.read_text(encoding="utf-8"))
            keys = ("rank_prior", "explicit_margin", "realtime_margin")
            values = [calibration[key] for key in keys]
            if not all(type(value) in (int, float) and 0 <= value <= 0.2 for value in values):
                raise ValueError("Unexpected score calibration")
            if values[2] < values[1]:
                raise ValueError("Live margin must not be lower than the explicit margin")
        except (OSError, ValueError, KeyError, TypeError):
            LOG.warning("Ignoring invalid Multi-Slot calibration at %s", path)
            return
        (self.multislot_rank_prior, self.multislot_explicit_margin,
         self.multislot_realtime_margin) = values
        self.multislot_realtime_context_margin = min(
            self.multislot_realtime_margin,
            max(self.multislot_explicit_margin, float(calibration.get("realtime_context_margin", 0.008))),
        )
        if isinstance(calibration.get("cost_weight"), (int, float)) and 0 <= calibration["cost_weight"] <= 0.1:
            self.multislot_cost_weight = float(calibration["cost_weight"])
        if isinstance(calibration.get("wcost_weight"), (int, float)) and 0 <= calibration["wcost_weight"] <= 0.1:
            self.multislot_wcost_weight = float(calibration["wcost_weight"])
        if isinstance(calibration.get("cost_clip"), (int, float)) and 0 < calibration["cost_clip"] <= 30.0:
            self.multislot_cost_clip = float(calibration["cost_clip"])
        if isinstance(calibration.get("log_rank_prior"), (int, float)) and 0 <= calibration["log_rank_prior"] <= 0.2:
            self.multislot_log_rank_prior = float(calibration["log_rank_prior"])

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
        if getattr(self, "model_architecture", "") == "v2-multislot":
            return self._decode_multislot(request, realtime=False)
        return self._decode_joint_batch(request, cache_only=False)

    def rank_realtime_batch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Use cached candidates with bounded inline inference on a live key."""
        if getattr(self, "model_architecture", "") == "v2-multislot":
            return self._decode_multislot(request, realtime=True)
        return self._decode_joint_batch(request, cache_only=True)

    def rank_paths(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Score competing Mozc segmentation paths (path 0 = Mozc 1-best).

        Fast path: evaluates only path 0 first (populating the shared multi-slot
        cache so the subsequent rank_batch call gets a 0ms cache hit). If every
        non-punctuation segment of path 0 already aligns well (min_dot >= 0.36),
        returns path 0 immediately without scoring alternative paths.
        """
        req_id = str(request.get("request_id", "paths"))
        paths = request.get("paths") or []
        if len(paths) < 2 or getattr(self, "model_architecture", "") != "v2-multislot":
            first_id = str(paths[0]["id"]) if paths else "p0"
            return {"request_id": req_id, "ok": True, "winner_id": first_id}

        limit = self.context_chars if self.context_enabled else 0
        before = str(request.get("preceding_text", ""))
        after = str(request.get("following_text", ""))
        before = before[-limit:] if limit else ""
        after = after[:limit] if limit else ""
        punct = set("、。！？,.!?:;・「」『』（）()[]【】…ー-")

        def _seg_cands(seg: Dict[str, Any]) -> list[str]:
            cands = [str(c) for c in (seg.get("cands") or ()) if c]
            sf = str(seg.get("text", ""))
            if sf and sf not in cands:
                cands.insert(0, sf)
            return cands[:4]

        def _score_one(path: Dict[str, Any], embeddings: Dict[str, np.ndarray]) -> tuple[float, float]:
            segs = path.get("segments") or []
            readings = tuple(str(s.get("read", "")) for s in segs)
            key = (before, readings, after)
            with self._cache_lock:
                slot_vecs = self._multislot_cache.get(key)
                if slot_vecs is not None:
                    self._multislot_cache.move_to_end(key)
            if slot_vecs is None:
                slot_vecs = self.encode_slots(before, readings, after)
                with self._cache_lock:
                    self._multislot_cache[key] = slot_vecs
                    if len(self._multislot_cache) > 128:
                        self._multislot_cache.popitem(last=False)
            dots: list[float] = []
            weights: list[float] = []
            min_dot = 1.0
            for vec, rd, seg in zip(slot_vecs, readings, segs):
                cands = _seg_cands(seg)
                if not cands or all(ch in punct for ch in cands[0]):
                    continue
                best_d = -1.0
                for c_idx, sf in enumerate(cands):
                    emb = embeddings.get(sf)
                    if emb is None:
                        continue
                    # Small rank tie-breaker (-0.01 * idx) while letting the best
                    # lexical candidate under this segmentation shine (e.g. すを -> 巣を).
                    d = float(vec @ emb) - 0.008 * c_idx
                    if d > best_d:
                        best_d = d
                if best_d <= -0.99:
                    continue
                w = float(max(1, len(rd)))
                dots.append(best_d)
                weights.append(w)
                if len(rd) >= 2 and best_d < min_dot:
                    min_dot = best_d
            if not dots:
                return 0.0, 0.0
            if min_dot == 1.0:
                min_dot = min(dots)
            wmean = sum(d * w for d, w in zip(dots, weights)) / max(1.0, sum(weights))
            return wmean, min_dot

        # 1. Fast path: score only p0 first.
        p0 = paths[0]
        p0_surfaces = list(dict.fromkeys(
            sf for s in (p0.get("segments") or []) for sf in _seg_cands(s)
        ))
        emb0 = self._multislot_candidate_embeddings(p0_surfaces, max_inline_encode=24)
        wmean0, min_dot0 = _score_one(p0, emb0)
        if min_dot0 >= 0.30:
            return {"request_id": req_id, "ok": True, "winner_id": str(p0["id"])}

        # Filter out phonotactically invalid alternative paths (e.g. a segment
        # starting with っ/ゃ/ゅ/ょ/ん/ー like 非|っちゃく or はっ|ちゅう).
        bad_heads = set("っゃゅょぁぃぅぇぉんーッャュョァィゥェォン")
        valid_alts = [
            path for path in paths[1:]
            if not any((str(s.get("read", ""))[:1] in bad_heads) for s in (path.get("segments") or []))
        ]
        if not valid_alts:
            return {"request_id": req_id, "ok": True, "winner_id": str(p0["id"])}

        # 2. Anomaly detected (weakest segment dot < 0.30): score valid alt paths in ONE batched ONNX call.
        all_surfaces = list(dict.fromkeys(
            sf
            for path in valid_alts
            for s in (path.get("segments") or [])
            for sf in _seg_cands(s)
        ))
        emb_all = dict(emb0)
        missing_surfaces = [s for s in all_surfaces if s not in emb_all]
        if missing_surfaces:
            emb_all.update(self._multislot_candidate_embeddings(missing_surfaces, max_inline_encode=64))

        # Batch-encode all uncached alternative paths in one forward pass.
        uncached_keys: list[tuple[str, tuple[str, ...], str]] = []
        seen_uncached: set[tuple[str, tuple[str, ...], str]] = set()
        for path in valid_alts:
            readings = tuple(str(s.get("read", "")) for s in (path.get("segments") or []))
            key = (before, readings, after)
            with self._cache_lock:
                hit = key in self._multislot_cache
            if not hit and key not in seen_uncached:
                seen_uncached.add(key)
                uncached_keys.append(key)
        if uncached_keys:
            batch_vecs = self.encode_slots_batch(uncached_keys)
            with self._cache_lock:
                for key, vecs in zip(uncached_keys, batch_vecs):
                    self._multislot_cache[key] = vecs
                    self._multislot_cache.move_to_end(key)
                    if len(self._multislot_cache) > 128:
                        self._multislot_cache.popitem(last=False)

        cost0 = int(p0.get("cost", 0) or 0)
        score0 = 0.65 * wmean0 + 0.35 * min_dot0
        best_id = str(p0["id"])
        best_score = score0
        best_min_dot = min_dot0
        for path in valid_alts:
            wm, md = _score_one(path, emb_all)
            delta_cost = max(0.0, min(8.0, (int(path.get("cost", cost0) or cost0) - cost0) / 1000.0))
            sc = 0.65 * wm + 0.35 * md - 0.008 * delta_cost
            if sc > best_score:
                best_score = sc
                best_min_dot = md
                best_id = str(path["id"])

        # Strict safety gate: only switch boundaries if BOTH combined score and
        # weakest-link segment alignment improve substantially.
        if best_id != str(p0["id"]) and (best_score - score0) >= 0.045 and (best_min_dot - min_dot0) >= 0.10:
            return {"request_id": req_id, "ok": True, "winner_id": best_id}
        return {"request_id": req_id, "ok": True, "winner_id": str(p0["id"])}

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

    def _english_winner(self, segment: Dict[str, Any]):
        if not getattr(self, "seamless_english", False) or not getattr(self, "auto_english_phrase", True):
            return None
        raw = str(segment.get("raw_ascii", ""))
        preceding = str(segment.get("preceding_text", ""))
        for candidate in segment["candidates"]:
            if english_continuation(raw, preceding, _candidate_text(candidate)):
                return str(candidate["id"])
        return None

    def _multislot_vectors(self, request):
        segments = request["segments"]
        composition = request.get("composition")
        if composition is None:
            readings = tuple(str(segment["read"]) for segment in segments)
            offsets = list(range(len(readings)))
            before = str(segments[0].get("preceding_text", ""))
            after = str(segments[-1].get("following_text", ""))
        else:
            readings = tuple(composition["readings"])
            offsets = [int(segment["id"][1:]) for segment in segments]
            before = composition["preceding_text"]
            after = composition["following_text"]
        limit = self.context_chars if self.context_enabled else 0
        before = before[-limit:] if limit else ""
        after = after[:limit]
        cached, evaluated_now = self._cached_slots(before, readings, after)
        return cached[offsets], evaluated_now

    def _cached_slots(self, before, readings, after):
        key = before, tuple(readings), after
        with self._cache_lock:
            cached = self._multislot_cache.get(key)
            if cached is not None:
                self._multislot_cache.move_to_end(key)
        evaluated_now = cached is None
        if evaluated_now:
            self._bump_stat("context_misses")
            self._bump_stat("multislot_context_onnx_started")
            cached = self.encode_slots(before, readings, after)
            self._bump_stat("multislot_context_onnx_completed")
            with self._cache_lock:
                self._multislot_cache[key] = cached
                if len(self._multislot_cache) > 128:
                    self._multislot_cache.popitem(last=False)
        else:
            self._bump_stat("context_hits")
        return cached, evaluated_now

    def rank(self, request: Dict[str, Any]) -> Dict[str, Any]:
        if getattr(self, "model_architecture", "") != "v2-multislot":
            return super().rank(request)
        if not request.get("candidates"):
            return {"request_id": request.get("request_id", 0), "candidates": []}
        segment = {**request, "id": "s0"}
        result = self._decode_multislot({"segments": [segment]}, realtime=False)
        winner = result["segments"][0]["winner_id"]
        ordered = sorted(request["candidates"], key=lambda item: str(item["id"]) != winner)
        return {
            "request_id": request.get("request_id", 0),
            "candidates": [
                {"id": str(item["id"]), "score": float(-i), "rank": i + 1}
                for i, item in enumerate(ordered)
            ],
        }

    def _multislot_candidate_prior(self, candidates: Sequence[Dict[str, Any]], rank: int) -> float:
        """Compute Mozc Bayesian log-prior penalty using cost, wcost, and rank."""
        if rank <= 0:
            return 0.0
        cand = candidates[rank]
        top_cost = candidates[0].get("cost")
        cand_cost = cand.get("cost")
        top_wcost = candidates[0].get("wcost")
        cand_wcost = cand.get("wcost")
        # Supplemental deterministic candidates (spoken numerals, IT acronyms) omit
        # cost/wcost while rank-0 has real Mozc costs; do not penalize them as tail ranks.
        if cand_cost is None and cand_wcost is None and isinstance(top_cost, int):
            return 0.0
        prior = self.multislot_log_rank_prior * math.log1p(rank)
        if (
            self.multislot_cost_weight > 0.0
            and isinstance(top_cost, int)
            and isinstance(cand_cost, int)
        ):
            delta_cost = max(0.0, min(self.multislot_cost_clip, (cand_cost - top_cost) / 1000.0))
            prior += self.multislot_cost_weight * delta_cost
        if (
            self.multislot_wcost_weight > 0.0
            and isinstance(top_wcost, int)
            and isinstance(cand_wcost, int)
        ):
            delta_wcost = max(0.0, min(self.multislot_cost_clip, (cand_wcost - top_wcost) / 1000.0))
            prior += self.multislot_wcost_weight * delta_wcost
        return prior

    def _lookup_live_hysteresis(
        self, before: str, readings: tuple[str, ...]
    ) -> dict[int, tuple[str, float]]:
        """Find previously stable decisions for unchanged leading segments."""
        history = getattr(self, "_live_hysteresis", None)
        if not readings or history is None:
            return {}
        with self._cache_lock:
            best_prefix_len = 0
            best_decisions: list[tuple[str, float]] = []
            for (prev_before, prev_readings), decisions in reversed(history.items()):
                if prev_before != before:
                    continue
                if len(prev_readings) > len(readings):
                    continue
                common = 0
                limit = min(len(prev_readings), len(readings))
                while common < limit and prev_readings[common] == readings[common]:
                    common += 1
                # Only reuse decisions from segments strictly before the growing tail
                # (or exact-same readings when a duplicate refresh fires).
                stable_end = common if prev_readings == readings else min(common, len(readings) - 1)
                if stable_end > best_prefix_len:
                    best_prefix_len = stable_end
                    best_decisions = decisions[:stable_end]
        return {
            idx: item
            for idx, item in enumerate(best_decisions)
            if item[1] >= self.multislot_hysteresis_min_margin
        }

    def _record_live_hysteresis(
        self, before: str, readings: tuple[str, ...], decisions: list[tuple[str, float]]
    ) -> None:
        history = getattr(self, "_live_hysteresis", None)
        if not readings or history is None:
            return
        key = (before, readings)
        with self._cache_lock:
            history[key] = decisions
            history.move_to_end(key)
            while len(history) > 64:
                history.popitem(last=False)

    def _decode_multislot(self, request, *, realtime):
        result = self._baseline_batch_response(request)
        include_gap = result["request_id"].startswith(BATCH_SCORE_GAP_REQUEST_PREFIX)
        segments = request.get("segments", [])
        if not segments:
            return result
        self._bump_stat("multislot_requests")
        self._mark_live_activity()
        words = [
            [str(c.get("surface") or _candidate_text(c)) for c in segment.get("candidates", [])]
            for segment in segments
        ]
        # Order unique words by candidate rank first (prioritizing the active tail segments)
        # so bounded inline encoding in realtime mode always covers the highest-value candidates.
        ordered_words: list[str] = []
        max_row_len = max((len(row) for row in words), default=0)
        for rank in range(max_row_len):
            for row in reversed(words):
                if rank < len(row) and row[rank]:
                    ordered_words.append(row[rank])
        unique = list(dict.fromkeys(ordered_words))
        req_id = str(request.get("request_id", ""))
        is_live_focus = req_id.startswith("focus-")
        use_live_hysteresis = realtime or is_live_focus
        scorer = getattr(self, "parallel", None)
        job = None
        if scorer and all(_adjacent(a, b) for a, b in zip(segments, segments[1:])):
            left = segments[0].get("preceding_text", "") if self.context_enabled else ""
            left = left[-self.context_chars:] if self.context_chars > 0 else ""
            job = scorer.start(segments, words, left, 0.075 if use_live_hysteresis else 0.150)
        protected = set()
        pool = getattr(self, "_context_pool", None)
        future = pool.submit(self._multislot_vectors, request) if pool is not None else None
        if future is None:
            vectors, inferred = self._multislot_vectors(request)
        if realtime or is_live_focus:
            inline_cap = self.multislot_realtime_max_inline_encode
        else:
            inline_cap = None
        try:
            depth = getattr(self, "_inline_depth", 0)
            # Only defer uncached tails when a GPU job covers multiple slots.
            # An explicit 0 restores unlimited depth within the inline cap.
            if (
                job is not None and len(words) > 1 and not depth
                and "FUMIORI_INLINE_DEPTH" not in os.environ
            ):
                depth = 2
            kwargs = {}
            if depth and inline_cap is not None:
                kwargs["inline_allowed"] = {word for row in words for word in row[:depth]}
            embeddings = self._multislot_candidate_embeddings(unique, max_inline_encode=inline_cap, **kwargs)
        except TypeError:
            embeddings = self._multislot_candidate_embeddings(unique)
        finally:
            if future is not None:
                vectors, inferred = future.result()
        semantic_scores = [
            [
                float(vector @ embeddings[word]) - self._multislot_candidate_prior(segment["candidates"], rank)
                if word and word in embeddings else -math.inf
                for rank, word in enumerate(row)
            ]
            for vector, segment, row in zip(vectors, segments, words)
        ]
        composition = request.get("composition")
        if composition is not None:
            comp_before = str(composition.get("preceding_text", ""))
            comp_readings = tuple(str(r) for r in composition.get("readings", ()))
            seg_offsets = [int(str(s["id"])[1:]) for s in segments]
        else:
            comp_before = str(segments[0].get("preceding_text", ""))
            comp_readings = tuple(str(s.get("read", "")) for s in segments)
            seg_offsets = list(range(len(segments)))
        prior_stable = (
            self._lookup_live_hysteresis(comp_before, comp_readings) if use_live_hysteresis else {}
        )
        current_decisions: list[tuple[str, float]] = [("", 0.0)] * len(comp_readings)
        slot_margins: dict[int, tuple[int, str, float]] = {}  # seg_index -> (seg_pos, chosen_surface, margin)
        promoted = False
        for index, (segment, alternatives, base_scores) in enumerate(zip(segments, words, semantic_scores)):
            seg_pos = seg_offsets[index] if index < len(seg_offsets) else index
            if len(alternatives) <= 1 or not all(alternatives):
                if seg_pos < len(current_decisions) and alternatives:
                    current_decisions[seg_pos] = (alternatives[0], 0.0)
                continue
            if not any(math.isfinite(s) for s in base_scores):
                if seg_pos < len(current_decisions):
                    current_decisions[seg_pos] = (alternatives[0], 0.0)
                continue
            prefix = str(segment.get("preceding_text", ""))
            suffix = str(segment.get("following_text", ""))
            reading = str(segment["read"])
            candidates = segment["candidates"]
            full_candidates = [{**item, "text": word} for item, word in zip(candidates, alternatives)]
            deterministic = self._deterministic_rank_without_context(
                prefix, suffix, reading, full_candidates, use_user_correction=False,
            )
            if deterministic is not None and not any(
                str(item["id"]) == str(deterministic[0]["id"]) and item.get("typing_correction")
                for item in candidates
            ):
                protected.add(index)
                winner_id = str(deterministic[0]["id"])
                result["segments"][index].update(winner_id=winner_id, confidence=0.95)
                if seg_pos < len(current_decisions):
                    current_decisions[seg_pos] = (str(deterministic[0].get("text", alternatives[0])), 1.0)
                continue
            english = self._english_winner(segment)
            if english is not None:
                protected.add(index)
                self._bump_stat("english_auto_hits")
                result["segments"][index].update(winner_id=english, confidence=0.95)
                continue
            local_prefix = prefix
            if index and words[index - 1]:
                previous = segments[index - 1]
                previous_top = words[index - 1][0]
                previous_winner = result["segments"][index - 1]["winner_id"]
                if _adjacent(previous, segment) and previous_top and prefix.endswith(previous_top):
                    previous_surface = next(
                        word for candidate, word in zip(previous["candidates"], words[index - 1])
                        if str(candidate["id"]) == previous_winner
                    )
                    local_prefix = prefix[:-len(previous_top)] + previous_surface
            local_suffix = suffix
            if index + 1 < len(segments) and _adjacent(segment, segments[index + 1]):
                following_words = words[index + 1]
                following_scores = semantic_scores[index + 1]
                if following_words and following_words[0] and suffix.startswith(following_words[0]):
                    following_winner = max(range(len(following_scores)), key=following_scores.__getitem__)
                    if following_scores[following_winner] - following_scores[0] >= self.multislot_realtime_margin:
                        local_suffix = following_words[following_winner] + suffix[len(following_words[0]):]
            if self.enable_collocation_bonus:
                collocations = [multislot_collocation_bonus(local_prefix, local_suffix, word)
                                for word in alternatives]
            else:
                collocations = [0.0] * len(alternatives)
            scores = [score + bonus for score, bonus in zip(base_scores, collocations)]
            learned = self._lookup_user_correction(reading, prefix, alternatives)
            if learned is not None:
                protected.add(index)
                self._bump_stat("user_correction_hits")
                scores = [
                    score + self.multislot_history_bonus if word == learned else score
                    for word, score in zip(alternatives, scores)
                ]
            if self.seamless_english and any(
                not word.isascii() and not is_ambiguous_english(word) for word in alternatives
            ):
                for candidate_index, word in enumerate(alternatives):
                    if is_ambiguous_english(word, reading):
                        evidence = contextual_english_evidence(word, prefix, suffix)
                        scores[candidate_index] += 0.34 * evidence if evidence else -0.15
            order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            winner, runner = order[:2]
            margin = scores[winner] - scores[runner] if math.isfinite(scores[runner]) else 0.10
            # Live hysteresis: protect previously high-margin segments from minor flicker
            # while still allowing genuine rightward-context disambiguation (>= +delta).
            hysteresis_kept_promoted = False
            if use_live_hysteresis and seg_pos in prior_stable:
                prev_surface, prev_margin = prior_stable[seg_pos]
                if prev_surface in alternatives:
                    if alternatives[winner] != prev_surface:
                        prev_idx = alternatives.index(prev_surface)
                        if math.isfinite(scores[prev_idx]):
                            lead_over_prev = scores[winner] - scores[prev_idx]
                            if lead_over_prev < self.multislot_hysteresis_delta:
                                winner = prev_idx
                                margin = max(prev_margin, 0.06)
                                order = [prev_idx] + [j for j in order if j != prev_idx]
                                self._bump_stat("hysteresis_holds")
                                hysteresis_kept_promoted = prev_idx != 0
                    elif winner != 0:
                        hysteresis_kept_promoted = True
            if include_gap:
                safe_gap = max(0, round(margin * 10_000)) if math.isfinite(margin) else 0
                result["segments"][index].update(
                    score_gap=safe_gap,
                    candidate_order=[str(candidates[j]["id"]) for j in order],
                )
            is_context_free_head = (
                seg_pos == 0
                and content_signal_length(comp_before) == 0
                and content_signal_length(prefix) == 0
            )
            has_rich_context = (
                not is_context_free_head
                and (
                    content_signal_length(comp_before) >= 2
                    or content_signal_length(prefix) >= 2
                    or content_signal_length(suffix) >= 3
                    or len(comp_readings) >= 2
                )
            )
            if realtime:
                required_margin = (
                    self.multislot_realtime_context_margin
                    if has_rich_context
                    else (
                        max(self.multislot_realtime_margin, 0.030)
                        if is_context_free_head
                        else self.multislot_realtime_margin
                    )
                )
            else:
                required_margin = (
                    max(self.multislot_explicit_margin, 0.025)
                    if is_context_free_head
                    else self.multislot_explicit_margin
                )
            effective_margin = (
                max(0.0, required_margin - self.multislot_hysteresis_delta)
                if hysteresis_kept_promoted
                else required_margin
            )
            if winner == 0 or margin < effective_margin:
                if seg_pos < len(current_decisions):
                    top_margin = max(0.0, scores[0] - max((s for i, s in enumerate(scores) if i != 0), default=scores[0]))
                    safe_top_m = top_margin if math.isfinite(top_margin) else 0.0
                    current_decisions[seg_pos] = (alternatives[0], safe_top_m)
                    slot_margins[index] = (seg_pos, alternatives[0], safe_top_m)
                continue
            if hysteresis_kept_promoted and margin < required_margin:
                self._bump_stat("hysteresis_holds")
            if should_protect_symbol_mozc_top(alternatives[winner], alternatives[0], reading):
                if seg_pos < len(current_decisions):
                    current_decisions[seg_pos] = (alternatives[0], 0.0)
                continue
            confirmed_kana = alternatives[winner] == reading and collocations[winner] > 0
            if not confirmed_kana and should_protect_hiragana_mozc_top(
                alternatives[winner], alternatives[0], reading, suffix,
            ):
                if seg_pos < len(current_decisions):
                    current_decisions[seg_pos] = (alternatives[0], 0.0)
                continue
            if should_protect_numeric_mozc_top(
                alternatives[winner],
                alternatives[0],
                reading,
                preceding_text=local_prefix,
                following_text=local_suffix,
            ):
                self._bump_stat("numeric_blocks")
                if seg_pos < len(current_decisions):
                    current_decisions[seg_pos] = (alternatives[0], 0.0)
                continue
            if self.katakana_guard and (
                should_block_katakana_demotion(
                    alternatives[winner], alternatives[0], reading, alternatives,
                )
                or should_protect_katakana_mozc_top(
                    alternatives[winner], alternatives[0], reading,
                )
            ):
                self._bump_stat("katakana_blocks")
                if seg_pos < len(current_decisions):
                    current_decisions[seg_pos] = (alternatives[0], 0.0)
                continue
            confidence = min(0.98, 0.65 + margin)
            if candidates[winner].get("typing_correction"):
                if not permits_typo_promotion(
                    str(segment.get("raw_ascii", "")), reading, gain=scores[winner] - scores[0],
                    margin=margin, enabled=self.typo_auto_commit_live,
                ):
                    continue
                self._bump_stat("typo_correction_hits")
                confidence = max(confidence, 0.9)
            result["segments"][index].update(winner_id=str(candidates[winner]["id"]),
                                               confidence=round(confidence, 4))
            if seg_pos < len(current_decisions):
                current_decisions[seg_pos] = (alternatives[winner], margin)
                slot_margins[index] = (seg_pos, alternatives[winner], margin)
            promoted = True

        # Task 3.2: Conditional 2-pass refinement (triggered only when >=2 ambiguous slots
        # contain both a high-confidence anchor and a low-confidence ambiguous slot).
        # When the GPU joint selector is running in parallel on long compositions (>8
        # segments), skip the second CPU ModernBERT pass to avoid tail latency spikes;
        # CPU-only mode (job is None) keeps 2-pass active for all lengths.
        if (
            self.enable_conditional_twopass
            and len(slot_margins) >= 2
            and (job is None or len(comp_readings) <= getattr(self, "twopass_gpu_max_segments", 8))
            and (not use_live_hysteresis or len(comp_readings) >= 3)
            and hasattr(self, "encode_slots")
            and getattr(self, "_slot_tokenizer", None) is not None
        ):
            high_anchors = {
                seg_pos: surf
                for _, (seg_pos, surf, m) in slot_margins.items()
                if m >= self.twopass_high_margin and surf
            }
            low_targets = [
                seg_idx
                for seg_idx, (s_pos, _, m) in slot_margins.items()
                if m < self.twopass_low_margin and (not use_live_hysteresis or s_pos not in prior_stable)
            ]
            if high_anchors and low_targets:
                comp_after = (
                    str(composition.get("following_text", ""))
                    if composition is not None
                    else str(segments[-1].get("following_text", ""))
                )
                limit = self.context_chars if self.context_enabled else 0
                b_ctx = comp_before[-limit:] if limit else ""
                a_ctx = comp_after[:limit]
                refined_inputs = [
                    high_anchors.get(pos, r) for pos, r in enumerate(comp_readings)
                ]
                if tuple(refined_inputs) != comp_readings:
                    self._bump_stat("twopass_triggered")
                    try:
                        refined_all, _ = self._cached_slots(b_ctx, refined_inputs, a_ctx)
                        for seg_idx in low_targets:
                            seg_pos = seg_offsets[seg_idx] if seg_idx < len(seg_offsets) else seg_idx
                            if seg_pos >= len(refined_all):
                                continue
                            vec2 = refined_all[seg_pos]
                            segment = segments[seg_idx]
                            alternatives = words[seg_idx]
                            candidates = segment["candidates"]
                            reading = str(segment["read"])
                            suffix = str(segment.get("following_text", ""))
                            scores2 = [
                                float(vec2 @ embeddings[w]) - self._multislot_candidate_prior(candidates, r_idx)
                                if w and w in embeddings else -math.inf
                                for r_idx, w in enumerate(alternatives)
                            ]
                            order2 = sorted(range(len(scores2)), key=scores2.__getitem__, reverse=True)
                            w2, r2 = order2[:2]
                            m2 = scores2[w2] - scores2[r2] if math.isfinite(scores2[r2]) else 0.10
                            prefix2 = str(segment.get("preceding_text", ""))
                            req_m = self.multislot_realtime_context_margin if realtime else self.multislot_explicit_margin
                            if seg_pos == 0 and content_signal_length(comp_before) == 0 and content_signal_length(prefix2) == 0:
                                req_m = max(req_m, 0.025)
                            if w2 == 0 or m2 < req_m:
                                continue
                            if should_protect_symbol_mozc_top(alternatives[w2], alternatives[0], reading):
                                continue
                            if should_protect_hiragana_mozc_top(alternatives[w2], alternatives[0], reading, suffix):
                                continue
                            if should_protect_numeric_mozc_top(
                                alternatives[w2],
                                alternatives[0],
                                reading,
                                preceding_text=prefix2,
                                following_text=suffix,
                            ):
                                continue
                            if self.katakana_guard and (
                                should_block_katakana_demotion(
                                    alternatives[w2], alternatives[0], reading, alternatives
                                )
                                or should_protect_katakana_mozc_top(
                                    alternatives[w2], alternatives[0], reading
                                )
                            ):
                                continue
                            new_wid = str(candidates[w2]["id"])
                            if new_wid != result["segments"][seg_idx]["winner_id"]:
                                result["segments"][seg_idx].update(
                                    winner_id=new_wid,
                                    confidence=round(min(0.98, 0.65 + m2), 4),
                                )
                                if include_gap:
                                    result["segments"][seg_idx].update(
                                        candidate_order=[str(candidates[j]["id"]) for j in order2],
                                        score_gap=max(0, round(m2 * 10_000)),
                                    )
                                if seg_pos < len(current_decisions):
                                    current_decisions[seg_pos] = (alternatives[w2], m2)
                                self._bump_stat("twopass_changed")
                                promoted = True
                    except Exception:
                        LOG.debug("conditional 2-pass refine skipped", exc_info=True)
        if job is not None:
            self._bump_stat("parallel_requests")
            rows = result["segments"]
            choice = job.finish(rows)
            if job.scored:
                self._bump_stat("parallel_scored")
            if choice and all(segments[i]["candidates"][choice[i]]["id"] == rows[i]["winner_id"]
                              for i in protected):
                for i, candidate_index in enumerate(choice):
                    row = rows[i]
                    winner = segments[i]["candidates"][candidate_index]["id"]
                    if row["winner_id"] == winner:
                        continue
                    row.update(winner_id=winner, confidence=0.65)
                    if "candidate_order" in row:
                        row["candidate_order"] = [winner] + [c for c in row["candidate_order"] if c != winner]
                        row["score_gap"] = 0
                    current_decisions[seg_offsets[i]] = (words[i][candidate_index], 0.0)
                    promoted |= candidate_index != 0
                    self._bump_stat("parallel_changed")
        if (
            getattr(self, "enable_collocation_bonus", False)
            and getattr(self, "context_enabled", False)
            and getattr(self, "context_chars", 0) > 0
        ):
            # Use the actual final choice to the left, including dictionary overrides.
            tail = ""
            for i, (segment, row, options) in enumerate(zip(segments, result["segments"], words)):
                if not i or not _adjacent(segments[i - 1], segment):
                    tail = str(segment.get("preceding_text", ""))[-self.context_chars:]
                candidates = segment["candidates"]
                old = next((k for k, c in enumerate(candidates)
                            if str(c["id"]) == str(row["winner_id"])), None)
                if old is None:
                    tail = ""
                    continue
                # No inline embeddings means dictionary/history checks were skipped.
                new = None
                if (i not in protected and len(options) > 1 and all(options)
                        and any(math.isfinite(score) for score in semantic_scores[i])):
                    new = resolve_case_frame(tail, options, candidates, old)
                    # Literal phrase fallback when CUDA is off or timed out.
                    if new is None and (job is None or not job.scored):
                        for word, strength in hints(segment["read"], tail):
                            if strength >= 9 and word in options:
                                k = options.index(word)
                                if k != old and not candidates[k].get("typing_correction"):
                                    new = k
                                break
                if new is not None:
                    winner = str(candidates[new]["id"])
                    row.update(winner_id=winner, confidence=0.8)
                    if "candidate_order" in row:
                        row["candidate_order"] = [winner] + [c for c in row["candidate_order"] if c != winner]
                        row["score_gap"] = 0
                    current_decisions[seg_offsets[i]] = (options[new], 0.0)
                    promoted |= new != 0
                    self._bump_stat("case_frame_changed")
                    old = new
                tail = (tail + options[old])[-self.context_chars:]
        if use_live_hysteresis:
            self._record_live_hysteresis(comp_before, comp_readings, current_decisions)
        self._bump_stat("multislot_evaluated")
        self._bump_stat("multislot_context_inferred", int(inferred))
        self._bump_stat("multislot_promoted", int(promoted))
        return dict(result)

    def _queue_prefetch(self, request: Dict[str, Any], *, context: bool) -> None:
        if getattr(self, "model_architecture", "") != "v2-multislot":
            super()._queue_prefetch(request, context=context)

    def _decode_joint_batch(
        self, request: Dict[str, Any], *, cache_only: bool
    ) -> Dict[str, Any]:
        request_id = request.get("request_id", "batch")
        segments = request.get("segments", [])
        if not segments:
            return {"request_id": request_id, "segments": []}
        if hasattr(self, "_mark_live_activity"):
            self._mark_live_activity()

        english_winners = {
            str(segment["id"]): winner
            for segment in segments
            if (winner := self._english_winner(segment)) is not None
        }
        if english_winners:
            rest = {**request, "segments": [segment for segment in segments
                                           if str(segment["id"]) not in english_winners]}
            remaining = self._decode_joint_batch(rest, cache_only=cache_only)
            by_id = {item["id"]: item for item in remaining["segments"]}
            for key, winner in english_winners.items():
                by_id[key] = {"id": key, "winner_id": winner, "confidence": 0.95}
            self._bump_stat("english_auto_hits", len(english_winners))
            combined = {"request_id": request_id, "segments": [by_id[str(s["id"])] for s in segments]}
            return _NonCacheableBatchResponse(combined) if isinstance(remaining, _NonCacheableBatchResponse) else combined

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

            if winner > 0 and candidates[winner].get("typing_correction"):
                winner, confidence = 0, 0.5
            output.append({
                "id": str(segment.get("id", f"s{i}")),
                "winner_id": str(candidates[winner]["id"]),
                "confidence": round(confidence, 4),
            })
            if len(local) > 1 and request_id.startswith(BATCH_SCORE_GAP_REQUEST_PREFIX):
                order = sorted(range(len(local)), key=local.__getitem__, reverse=True)
                output[-1].update(
                    score_gap=round((local[order[0]] - local[order[1]]) * 10_000),
                    candidate_order=[str(candidates[j]["id"]) for j in order],
                )
        return {"request_id": request_id, "segments": output}

    def prefetch_context_batch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Warm the joint context side into LRU cache without wiping history."""
        segments = request.get("segments", [])
        if not segments:
            return {"request_id": request.get("request_id", "prefetch"),
                    "segments": []}
        if getattr(self, "model_architecture", "") == "v2-multislot":
            self._multislot_vectors(request)
            return self._prefetch_response(request)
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
        v2 = getattr(self, "model_architecture", "") == "v2-multislot"
        self.preload_candidates([
            str(candidate.get("surface") or _candidate_text(candidate)) if v2 else _candidate_text(candidate)
            for segment in segments
            for candidate in segment.get("candidates", [])
            if _candidate_text(candidate)
        ])
        return self._prefetch_response(request)

    def prefetch_batch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Backward-compatible combined prefetch for older clients."""
        self.prefetch_context_batch(request)
        return self.prefetch_candidate_batch(request)
