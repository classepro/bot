# -*- coding: utf-8 -*-
"""
Ingénierie de caractéristiques.

Chaque couple (historique de manches, cible proposée) est transformé en un
vecteur numérique de 20 caractéristiques, exploitable par le modèle en ligne.
La cible fait partie des caractéristiques : le modèle apprend donc directement
« P(qu'au moins une des 3 prochaines manches atteigne la cible T | contexte) ».
"""
from __future__ import annotations

import math
from typing import Sequence

FEATURE_NAMES: tuple = (
    "log_cible", "cible", "cible_sur_moyenne", "cible_sur_p75",
    "moyenne50", "std50", "moyenne10", "cv10", "dernier",
    "p25", "p50", "p75", "p90",
    "part_ge_1_5", "part_ge_2", "serie_sous_1_5", "manches_depuis_ge_2",
    "part_cible_atteinte_20", "rapport_ema", "log_moyenne50",
)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _std(xs: Sequence[float]) -> float:
    m = _mean(xs)
    return math.sqrt(sum((v - m) ** 2 for v in xs) / len(xs))


def _percentile(sorted_xs: Sequence[float], p: float) -> float:
    if not sorted_xs:
        return 0.0
    idx = (p / 100.0) * (len(sorted_xs) - 1)
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return sorted_xs[int(lo)]
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (idx - lo)


def _ema(xs: Sequence[float], span: int) -> float:
    alpha = 2.0 / (span + 1.0)
    e = float(xs[0])
    for v in xs[1:]:
        e = alpha * float(v) + (1.0 - alpha) * e
    return e


def extract(history: Sequence[float], target: float) -> list:
    """Vecteur de caractéristiques pour le couple (historique, cible).

    `history` : coefficients des manches, du plus ancien au plus récent (>= 5 valeurs).
    `target`  : coefficient visé (cash-out) sur les 3 prochaines manches.
    """
    w = [float(c) for c in history[-50:]]
    n = len(w)
    if n < 2:
        raise ValueError("L'historique doit contenir au moins 2 manches.")
    last = w[-1]
    sorted_w = sorted(w)

    mean50 = _mean(w)
    std50 = _std(w)
    recent10 = w[-10:]
    mean10 = _mean(recent10)
    std10 = _std(recent10)
    cv10 = (std10 / mean10) if mean10 > 1e-9 else 0.0

    p25 = _percentile(sorted_w, 25)
    p50 = _percentile(sorted_w, 50)
    p75 = _percentile(sorted_w, 75)
    p90 = _percentile(sorted_w, 90)

    part15 = sum(1 for c in recent10 if c >= 1.5) / len(recent10)
    part20 = sum(1 for c in recent10 if c >= 2.0) / len(recent10)

    streak = 0
    for c in reversed(w):
        if c < 1.5:
            streak += 1
        else:
            break
    streak = min(streak, 20)

    since20 = 0
    for c in reversed(w):
        since20 += 1
        if c >= 2.0:
            break
    since20 = min(since20, 40)

    last20 = w[-20:]
    part_target = sum(1 for c in last20 if c >= target) / len(last20)

    ema_fast = _ema(w[-5:] if n >= 5 else w, min(5, n))
    ema_slow = _ema(w, min(20, n))
    ema_ratio = (ema_fast / ema_slow) if ema_slow > 1e-9 else 1.0

    return [
        math.log(max(target, 1.0)),
        target,
        target / mean50 if mean50 > 1e-9 else 1.0,
        target / p75 if p75 > 1e-9 else 1.0,
        mean50, std50, mean10, cv10, last,
        p25, p50, p75, p90,
        part15, part20, float(streak), math.log1p(since20),
        part_target, ema_ratio, math.log(max(mean50, 1e-9)),
    ]
