# -*- coding: utf-8 -*-
"""
Mémoire d'erreurs (raisonnement fondé sur les cas — « case-based reasoning »).

Chaque échec est stocké avec son vecteur de caractéristiques. Avant de proposer
une nouvelle cible, la situation courante est comparée aux échecs récents de la
MÊME zone de cible (± tolérance) :

- distance très faible   -> la cible est refusée (veto) ;
- distance faible        -> la probabilité estimée est pénalisée.

La comparaison se fait dans l'espace des caractéristiques standardisées (celui
qu'utilise le modèle), ce qui rend la distance meaningful : deux situations
vraiment proches sont détectées, les autres ne sont pas pénalisées à tort.

C'est la réponse directe à « éviter de répéter ses erreurs dans un court
instant » : pas besoin de réentraîner le modèle, l'IA SE SOUVIENT et agit
immédiatement, dès la manche suivante.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


class ErrorMemory:
    def __init__(self, maxlen: int = 300, max_age_s: float = 3 * 3600,
                 target_tol: float = 0.20, veto_distance: float = 0.75,
                 penalty_distance: float = 2.0,
                 transform_fn: Optional[Callable[[Sequence[float]], np.ndarray]] = None):
        self.max_age_s = max_age_s
        self.target_tol = target_tol
        self.veto_distance = veto_distance
        self.penalty_distance = penalty_distance
        self.transform_fn = transform_fn
        self.failures: deque = deque(maxlen=maxlen)  # (ts, target, features) — chronologique
        self.veto_count = 0
        self.penalty_count = 0
        self.last_min_distance: Optional[float] = None

    # ------------------------------------------------------------------ stockage
    def add_failure(self, ts: float, target: float, features: Sequence[float]) -> None:
        self.failures.append((float(ts), float(target), list(features)))

    def restore(self, entries: List[Dict]) -> None:
        """Recharge la mémoire depuis la base (les erreurs survivent aux redémarrages)."""
        for e in entries:
            self.failures.append((float(e["created_at"]), float(e["target"]), list(e["features"])))

    # ------------------------------------------------------------------ contrôle
    def check(self, now: float, features: Sequence[float],
              target: float) -> Tuple[str, Optional[float]]:
        """Compare la situation courante aux échecs non expirés de zone proche.

        Retourne ('ok' | 'penalty' | 'veto', distance minimale trouvée).
        """
        x = self._transform(features)
        cutoff = now - self.max_age_s
        best: Optional[float] = None
        for ts, t, feats in reversed(self.failures):
            if ts < cutoff:
                break  # la deque est chronologique : le reste est encore plus ancien
            if abs(t - target) > self.target_tol:
                continue  # zone de cible différente : ce n'est pas la même erreur
            y = self._transform(feats)
            d = float(np.linalg.norm(x - y))
            if best is None or d < best:
                best = d
        self.last_min_distance = best
        if best is None:
            return "ok", None
        if best <= self.veto_distance:
            self.veto_count += 1
            return "veto", best
        if best <= self.penalty_distance:
            self.penalty_count += 1
            return "penalty", best
        return "ok", best

    def _transform(self, values: Sequence[float]) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        if self.transform_fn is None:
            return arr
        return self.transform_fn(arr)

    # --------------------------------------------------------------------- état
    def stats(self) -> Dict:
        now = time.time()
        fresh = sum(1 for ts, _, _ in self.failures if ts >= now - self.max_age_s)
        return {
            "stored": len(self.failures),
            "fresh": fresh,
            "vetoes": self.veto_count,
            "penalties": self.penalty_count,
            "max_age_s": self.max_age_s,
            "veto_distance": self.veto_distance,
            "penalty_distance": self.penalty_distance,
            "target_tol": self.target_tol,
            "last_min_distance": self.last_min_distance,
        }
