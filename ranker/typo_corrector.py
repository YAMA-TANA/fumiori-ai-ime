"""Confidence gate for Mozc's dictionary-validated typing corrections."""

from __future__ import annotations


def permits_typo_promotion(
    raw: str, reading: str, *, gain: float, margin: float, enabled: bool
) -> bool:
    """Require strong model evidence before changing an otherwise valid reading."""
    return (
        enabled
        and len(raw) >= 4
        and raw.isascii()
        and raw.isalpha()
        and len(reading) > 2
        and gain >= 0.30
        and margin >= 0.20
    )

