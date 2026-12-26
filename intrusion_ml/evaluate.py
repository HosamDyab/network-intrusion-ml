"""Metrics that show where a detector fails, not only how often."""

from __future__ import annotations

import numpy as np

from .dataset import Connections


def evaluate(flags: np.ndarray, data: Connections, known_attacks: set[str]) -> dict:
    attack = data.is_attack
    unseen = attack & ~np.isin(data.names, sorted(known_attacks))

    def rate(mask: np.ndarray) -> float | None:
        return round(float(flags[mask].mean()), 4) if mask.any() else None

    return {
        "accuracy": round(float((flags == attack).mean()), 4),
        "precision": rate_of(attack, flags),
        "recall": rate(attack),
        "false_alarm_rate": rate(~attack),
        "recall_unseen_attacks": rate(unseen),
        "recall_by_category": {c: rate(data.categories == c) for c in ("dos", "probe", "r2l", "u2r")},
    }


def rate_of(truth: np.ndarray, selected: np.ndarray) -> float | None:
    return round(float(truth[selected].mean()), 4) if selected.any() else None
