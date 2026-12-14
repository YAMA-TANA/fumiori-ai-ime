"""Strict wire protocol for the AI IME ranker.

The ranker is deliberately a *re-ranker*.  Candidate text is input only; it is
never present in a response.  This module is shared by the server and tests so
that the same checks are applied at both ends of the IPC boundary.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List

MAX_CANDIDATES = 512
MAX_SEGMENTS = 24
MAX_CANDIDATES_PER_SEGMENT = 20
MAX_BATCH_CANDIDATES = MAX_SEGMENTS * MAX_CANDIDATES_PER_SEGMENT
MAX_TEXT_BYTES = 32_768
MAX_LINE_BYTES = 2_097_152


class ProtocolError(ValueError):
    """A request or response violates the protocol contract."""


def _reject_duplicate_keys(pairs: List[Any]) -> Dict[str, Any]:
    """Reject duplicate object members instead of silently taking the last one."""
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    # NaN/Infinity are Python extensions, not JSON, and can bypass strict
    # numeric validation when they occur in an otherwise ignored field.
    raise ProtocolError(f"invalid JSON number: {value}")


def loads_strict(payload: str) -> Any:
    """Parse one JSON value with no duplicate keys or non-standard constants."""
    return json.loads(payload, object_pairs_hook=_reject_duplicate_keys,
                      parse_constant=_reject_constant)


def _string(value: Any, name: str, *, max_bytes: int = MAX_TEXT_BYTES) -> str:
    if not isinstance(value, str):
        raise ProtocolError(f"{name} must be a string")
    if len(value) * 4 > max_bytes and len(value.encode("utf-8")) > max_bytes:
        raise ProtocolError(f"{name} is too large")
    return value


def validate_request(message: Any) -> Dict[str, Any]:
    if not isinstance(message, dict):
        raise ProtocolError("request must be an object")
    required = {"request_id", "preceding_text", "read", "candidates"}
    allowed = required | {"following_text", "inference_trigger"}
    if not required.issubset(message) or not set(message).issubset(allowed):
        raise ProtocolError("request has unexpected or missing fields")

    request_id = _string(message["request_id"], "request_id", max_bytes=128)
    if not request_id:
        raise ProtocolError("request_id must not be empty")
    preceding = _string(message["preceding_text"], "preceding_text")
    following = _string(message["following_text"], "following_text") if "following_text" in message else ""
    inference_trigger = (
        _string(message["inference_trigger"], "inference_trigger", max_bytes=32)
        if "inference_trigger" in message
        else "interactive"
    )
    if inference_trigger not in {
        "explicit", "interactive", "realtime", "prefetch",
        "context_prefetch", "candidate_prefetch", "feedback",
    }:
        raise ProtocolError(
            "inference_trigger must be explicit, interactive, realtime, prefetch, "
            "context_prefetch, candidate_prefetch, or feedback"
        )
    reading = _string(message["read"], "read", max_bytes=512)
    candidates = message["candidates"]
    if not isinstance(candidates, list) or not candidates:
        raise ProtocolError("candidates must be a non-empty array")
    if len(candidates) > MAX_CANDIDATES:
        raise ProtocolError("too many candidates")

    normalized = _validate_candidates(candidates, MAX_CANDIDATES)
    return {
        "request_id": request_id,
        "preceding_text": preceding,
        "following_text": following,
        "inference_trigger": inference_trigger,
        "read": reading,
        "candidates": normalized,
    }


def _validate_candidates(
    candidates: Any, max_candidates: int, *, allow_surface: bool = False
) -> List[Dict[str, Any]]:
    if not isinstance(candidates, list) or not candidates:
        raise ProtocolError("candidates must be a non-empty array")
    if len(candidates) > max_candidates:
        raise ProtocolError("too many candidates")

    seen = set()
    normalized: List[Dict[str, Any]] = []
    for item in candidates:
        required = {"id", "text", "rank"}
        allowed = required | ({"surface", "typing_correction", "cost", "wcost"} if allow_surface else {"cost", "wcost"})
        if not isinstance(item, dict) or not required <= item.keys() <= allowed:
            raise ProtocolError("candidate fields are missing or unexpected")
        cid = _string(item["id"], "candidate.id", max_bytes=128)
        text = _string(item["text"], "candidate.text", max_bytes=4096)
        rank = item["rank"]
        if not cid or cid in seen:
            raise ProtocolError("candidate ids must be unique and non-empty")
        if (isinstance(rank, bool) or not isinstance(rank, int) or
                rank != len(normalized) + 1):
            raise ProtocolError("candidate.rank must be contiguous starting at 1")
        seen.add(cid)
        candidate = {"id": cid, "text": text, "rank": rank}
        if "surface" in item:
            candidate["surface"] = _string(item["surface"], "candidate.surface", max_bytes=4096)
        if "typing_correction" in item:
            if not isinstance(item["typing_correction"], bool):
                raise ProtocolError("candidate.typing_correction must be boolean")
            candidate["typing_correction"] = item["typing_correction"]
        for cost_field in ("cost", "wcost"):
            if cost_field in item:
                value = item[cost_field]
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ProtocolError(f"candidate.{cost_field} must be an integer")
                candidate[cost_field] = value
        normalized.append(candidate)
    return normalized


def validate_batch_request(message: Any) -> Dict[str, Any]:
    """Validate a compact multi-segment conversion request.

    Each segment keeps its own bidirectional context and candidate IDs.  The
    ranker receives all segments in one request so it can flatten every
    candidate into one inference batch.
    """
    if not isinstance(message, dict):
        raise ProtocolError("batch request must be an object")
    required = {"request_id", "inference_trigger", "segments"}
    if not required <= message.keys() <= required | {"composition"}:
        raise ProtocolError("batch request has unexpected or missing fields")

    request_id = _string(message["request_id"], "request_id", max_bytes=128)
    if not request_id:
        raise ProtocolError("request_id must not be empty")
    inference_trigger = _string(
        message["inference_trigger"], "inference_trigger", max_bytes=32
    )
    if inference_trigger not in {
        "explicit", "interactive", "realtime", "prefetch",
        "context_prefetch", "candidate_prefetch", "feedback",
    }:
        raise ProtocolError(
            "inference_trigger must be explicit, interactive, realtime, prefetch, "
            "context_prefetch, candidate_prefetch, or feedback"
        )

    segments = message["segments"]
    if not isinstance(segments, list) or not segments:
        raise ProtocolError("segments must be a non-empty array")
    if len(segments) > MAX_SEGMENTS:
        raise ProtocolError("too many segments")

    seen_ids = set()
    total_candidates = 0
    normalized_segments: List[Dict[str, Any]] = []
    for segment in segments:
        fields = {
            "id", "preceding_text", "following_text", "read", "candidates"
        }
        if not isinstance(segment, dict) or not fields <= segment.keys() <= fields | {"raw_ascii"}:
            raise ProtocolError("batch segment fields are missing or unexpected")
        segment_id = _string(segment["id"], "segment.id", max_bytes=64)
        if not segment_id or segment_id in seen_ids:
            raise ProtocolError("segment ids must be unique and non-empty")
        seen_ids.add(segment_id)
        preceding = _string(segment["preceding_text"], "segment.preceding_text")
        following = _string(segment["following_text"], "segment.following_text")
        reading = _string(segment["read"], "segment.read", max_bytes=512)
        candidates = _validate_candidates(
            segment["candidates"], MAX_CANDIDATES_PER_SEGMENT, allow_surface=True
        )
        total_candidates += len(candidates)
        if total_candidates > MAX_BATCH_CANDIDATES:
            raise ProtocolError("too many batch candidates")
        normalized = {
            "id": segment_id,
            "preceding_text": preceding,
            "following_text": following,
            "read": reading,
            "candidates": candidates,
        }
        if "raw_ascii" in segment:
            raw_ascii = _string(segment["raw_ascii"], "segment.raw_ascii", max_bytes=512)
            if raw_ascii and not all(" " <= ch <= "~" for ch in raw_ascii):
                raise ProtocolError("segment.raw_ascii must contain printable ASCII")
            normalized["raw_ascii"] = raw_ascii
        normalized_segments.append(normalized)
    result = {
        "request_id": request_id,
        "inference_trigger": inference_trigger,
        "segments": normalized_segments,
    }
    if "composition" in message:
        composition = message["composition"]
        if not isinstance(composition, dict) or set(composition) != {
            "preceding_text", "following_text", "readings"
        }:
            raise ProtocolError("invalid composition fields")
        readings = composition["readings"]
        if not isinstance(readings, list) or not 1 <= len(readings) <= MAX_SEGMENTS:
            raise ProtocolError("invalid composition readings")
        readings = [_string(reading, "composition.reading", max_bytes=512) for reading in readings]
        for segment in normalized_segments:
            identifier = segment["id"]
            position = identifier[1:]
            if not identifier.startswith("s") or not position.isascii() or not position.isdecimal():
                raise ProtocolError("invalid composition segment identifier")
            index = int(position)
            if index >= len(readings) or readings[index] != segment["read"]:
                raise ProtocolError("segment does not match composition")
        result["composition"] = {
            "preceding_text": _string(composition["preceding_text"], "composition.preceding_text"),
            "following_text": _string(composition["following_text"], "composition.following_text"),
            "readings": readings,
        }
    return result


def validate_response(message: Any, request: Dict[str, Any]) -> Dict[str, Any]:
    """Validate that a response only re-ranks IDs from *request*.

    The response schema intentionally has no ``text`` field.  Unknown IDs,
    duplicate IDs, non-finite scores, gaps, and any extra fields are rejected.
    """
    if not isinstance(message, dict):
        raise ProtocolError("response must be an object")
    if set(message) != {"request_id", "candidates"}:
        raise ProtocolError("response has unexpected or missing fields")
    if message["request_id"] != request["request_id"]:
        raise ProtocolError("request_id mismatch")
    items = message["candidates"]
    if not isinstance(items, list) or len(items) != len(request["candidates"]):
        raise ProtocolError("response must contain every input candidate")
    allowed = {x["id"] for x in request["candidates"]}
    seen = set()
    normalized: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {"id", "score", "rank"}:
            raise ProtocolError("response candidate fields must be exactly id,score,rank")
        cid = _string(item["id"], "response.id", max_bytes=128)
        score = item["score"]
        rank = item["rank"]
        if cid not in allowed or cid in seen:
            raise ProtocolError("response contains unknown or duplicate id")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ProtocolError("response.score must be finite")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank != len(seen) + 1:
            raise ProtocolError("response ranks must be contiguous starting at 1")
        seen.add(cid)
        normalized.append({"id": cid, "score": float(score), "rank": rank})
    if seen != allowed:
        raise ProtocolError("response omitted an input id")
    return {"request_id": request["request_id"], "candidates": normalized}


BATCH_SCORE_GAP_REQUEST_PREFIX = "focus-"


def validate_batch_response(
    message: Any, request: Dict[str, Any]
) -> Dict[str, Any]:
    """Validate the compact winner/confidence response for a batch request."""
    if not isinstance(message, dict):
        raise ProtocolError("batch response must be an object")
    if set(message) != {"request_id", "segments"}:
        raise ProtocolError("batch response has unexpected or missing fields")
    if message["request_id"] != request["request_id"]:
        raise ProtocolError("batch response request_id mismatch")

    expected = {
        segment["id"]: {candidate["id"] for candidate in segment["candidates"]}
        for segment in request["segments"]
    }
    items = message["segments"]
    if not isinstance(items, list) or len(items) != len(expected):
        raise ProtocolError("batch response must contain every segment")

    seen = set()
    normalized: List[Dict[str, Any]] = []
    required = {"id", "winner_id", "confidence"}
    allow_gap = request["request_id"].startswith(BATCH_SCORE_GAP_REQUEST_PREFIX)
    allowed = required | ({"score_gap", "candidate_order"} if allow_gap else set())
    for item in items:
        if not isinstance(item, dict) or not required <= item.keys() <= allowed:
            raise ProtocolError(
                "batch response contains missing or unexpected segment fields"
            )
        segment_id = _string(item["id"], "response.segment.id", max_bytes=64)
        winner_id = _string(item["winner_id"], "response.winner_id", max_bytes=128)
        confidence = item["confidence"]
        if segment_id not in expected or segment_id in seen:
            raise ProtocolError("batch response contains unknown or duplicate segment")
        if winner_id not in expected[segment_id]:
            raise ProtocolError("batch response contains unknown winner id")
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or confidence < 0.0
            or confidence > 1.0
        ):
            raise ProtocolError("batch response confidence must be between 0 and 1")
        seen.add(segment_id)
        normalized.append({
            "id": segment_id,
            "winner_id": winner_id,
            "confidence": float(confidence),
        })
        if "score_gap" in item:
            gap = item["score_gap"]
            if type(gap) is not int or not 0 <= gap <= 1_000_000_000:
                raise ProtocolError("batch response score_gap must be a nonnegative integer")
            normalized[-1]["score_gap"] = gap
        if "candidate_order" in item:
            order = item["candidate_order"]
            if (
                not isinstance(order, list)
                or len(order) != len(expected[segment_id])
                or any(not isinstance(candidate, str) for candidate in order)
                or set(order) != expected[segment_id]
            ):
                raise ProtocolError("batch response candidate_order must rank each input ID")
            normalized[-1]["candidate_order"] = order
    if seen != set(expected):
        raise ProtocolError("batch response omitted a segment")
    return {"request_id": request["request_id"], "segments": normalized}
