# -*- coding: utf-8 -*-
"""
Modèle d'apprentissage en ligne — le cœur de l'amélioration V14.

Trois mécanismes combinés pour « apprendre de ses erreurs dans un court instant » :

1. `OnlineLogit`  : régression logistique mise à jour ÉCHANTILLON PAR ÉCHANTILLON
   (aucun réentraînement global nécessaire). Le pas d'apprentissage est ADAPTATIF :
   après une erreur franche (prédiction très éloignée du résultat), le pas est
   multiplié — le modèle « corrige fort », immédiatement. Après une réussite, le
   pas décroît progressivement pour stabiliser les connaissances.

2. `Calibrator`   : recalibration par régression isotonique INCRÉMENTALE
   (scikit-learn). Chaque résultat terminé met à jour la carte de calibration :
   les probabilités annoncées restent honnêtes même quand le marché change.

3. `ModelBundle`  : normalisation glissante (Welford) + rejouabilité (`replay`)
   utilisée par le détecteur de dérive de l'Engine pour un réentraînement rapide
   sur les observations récentes.

Évaluation « préquentielle » : chaque échantillon est prédit AVANT d'être appris,
ce qui donne une fiabilité en ligne sans triche (pas de fuite du futur).
"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression


class RunningScaler:
    """Normalisation en ligne (moyenne / variance glissantes, algorithme de Welford)."""

    def __init__(self, n_features: int):
        self.n = 0
        self.mean = np.zeros(n_features)
        self.m2 = np.zeros(n_features)

    def update(self, x: np.ndarray) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean = self.mean + delta / self.n
        self.m2 = self.m2 + delta * (x - self.mean)

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.n == 0:
            return x.copy()
        var = self.m2 / self.n
        std = np.sqrt(var)
        std = np.where(std < 1e-8, 1.0, std)
        return (x - self.mean) / std

    def reset(self) -> None:
        self.n = 0
        self.mean = np.zeros_like(self.mean)
        self.m2 = np.zeros_like(self.m2)


class OnlineLogit:
    """Régression logistique en ligne avec pas d'apprentissage adaptatif.

    - `eta_error_mul` : multiplicateur du pas après une erreur franche (|y - p| > 0.5).
    - `eta_ok_mul`    : multiplicateur du pas après une prédiction correcte.
    """

    def __init__(self, n_features: int, l2: float = 2e-4, eta0: float = 0.05,
                 eta_min: float = 0.004, eta_max: float = 0.30,
                 eta_error_mul: float = 1.5, eta_ok_mul: float = 0.92):
        self.n_features = n_features
        self.l2 = l2
        self.eta0 = eta0
        self.eta_min = eta_min
        self.eta_max = eta_max
        self.eta_error_mul = eta_error_mul
        self.eta_ok_mul = eta_ok_mul
        self.reset()

    def reset(self) -> None:
        self.w = np.zeros(self.n_features)
        self.b = 0.0
        self.eta = self.eta0
        self.n = 0
        self.last_was_error = False
        self.consecutive_errors = 0

    @staticmethod
    def _sigmoid(z: float) -> float:
        z = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def predict_proba(self, x: np.ndarray) -> float:
        return self._sigmoid(float(np.dot(self.w, x) + self.b))

    def learn(self, x: np.ndarray, y: int) -> Dict:
        """Met à jour le modèle avec UN échantillon et adapte le pas d'apprentissage."""
        p = self.predict_proba(x)
        err = y - p
        mistake = abs(err) > 0.5  # prédiction franchement à côté de la réalité
        if mistake:
            self.eta = min(self.eta * self.eta_error_mul, self.eta_max)
            self.consecutive_errors += 1
        else:
            self.eta = max(self.eta * self.eta_ok_mul, self.eta_min)
            self.consecutive_errors = 0
        grad = err * x - self.l2 * self.w
        self.w = self.w + self.eta * grad
        self.b = self.b + self.eta * err
        self.n += 1
        self.last_was_error = mistake
        return {"eta": self.eta, "mistake": bool(mistake), "p_before": p, "n": self.n}

    def retrain(self, samples: Sequence[Tuple[np.ndarray, int]], epochs: int = 6,
                eta: float = 0.05) -> None:
        """Réentraînement complet par descente de gradient (batch) — après une dérive."""
        self.reset()
        if not samples:
            return
        X = np.asarray([s[0] for s in samples], dtype=float)
        y = np.asarray([float(s[1]) for s in samples], dtype=float)
        m = X.shape[0]
        for _ in range(epochs):
            logits = np.clip(X @ self.w + self.b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_w = X.T @ (p - y) / m + self.l2 * self.w
            grad_b = float(np.mean(p - y))
            self.w = self.w - eta * grad_w
            self.b = self.b - eta * grad_b
        self.n = int(m)


class Calibrator:
    """Recalibration isotonique (scikit-learn), recalculée à chaque résultat.

    Tant que trop peu d'exemples sont disponibles, les probabilités brutes sont
    renvoyées telles quelles. Ensuite, un isotonique est ajusté sur le tampon
    glissant (~quelques millisecondes) : chaque erreur participe immédiatement
    à la correction des probabilités annoncées.
    """

    def __init__(self, min_samples: int = 120, buffer_size: int = 2000):
        self.min_samples = min_samples
        self.buffer: deque = deque(maxlen=buffer_size)
        self.n = 0
        self.iso: Optional[IsotonicRegression] = None

    def reset(self) -> None:
        self.buffer.clear()
        self.n = 0
        self.iso = None

    def update(self, p_raw: float, y: int) -> None:
        self.buffer.append((float(p_raw), int(y)))
        self.n += 1
        if self.n >= self.min_samples and self.n % 5 == 0:
            self._refit()

    def _refit(self) -> None:
        xs = [p for p, _ in self.buffer]
        ys = [y for _, y in self.buffer]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(xs, ys)
        self.iso = iso

    def calibrate(self, p: float) -> float:
        if self.iso is None:
            return float(p)
        return float(min(1.0, max(0.0, self.iso.predict([float(p)])[0])))

    @property
    def active(self) -> bool:
        return self.iso is not None


class ModelBundle:
    """Scaler glissant + logit en ligne + calibrateur isotonique."""

    def __init__(self, n_features: int, l2: float = 2e-4, eta0: float = 0.05,
                 min_samples: int = 120, buffer_size: int = 2000):
        self.n_features = n_features
        self.scaler = RunningScaler(n_features)
        self.logit = OnlineLogit(n_features, l2=l2, eta0=eta0)
        self.calibrator = Calibrator(min_samples=min_samples, buffer_size=buffer_size)

    # ---------------------------------------------------------------- prédiction
    def predict_raw(self, x_list: Sequence[float]) -> float:
        x = np.asarray(x_list, dtype=float)
        return self.logit.predict_proba(self.scaler.transform(x))

    def calibrate(self, p_raw: float) -> float:
        return self.calibrator.calibrate(p_raw)

    # -------------------------------------------------------------- apprentissage
    def learn(self, x_list: Sequence[float], y: int) -> Dict:
        """Apprentissage INSTANTANÉ : un seul échantillon, mise à jour immédiate."""
        x = np.asarray(x_list, dtype=float)
        xs = self.scaler.transform(x)          # on normalise d'abord…
        self.scaler.update(x)                  # …puis on met à jour les stats
        p_before = self.logit.predict_proba(xs)
        info = self.logit.learn(xs, y)
        info["p_raw"] = p_before
        self.calibrator.update(p_before, y)   # la calibration suit chaque résultat
        return info

    def retrain(self, samples: Iterable[Tuple[Sequence[float], int]], epochs: int = 6) -> int:
        """Réentraînement batch sur le tampon de rejouabilité (après dérive)."""
        transformed = [(self.scaler.transform(np.asarray(x, dtype=float)), int(y))
                       for x, y in samples]
        self.logit.retrain(transformed, epochs=epochs)
        self.calibrator.reset()  # la calibration de l'ancien modèle n'est plus valide
        return self.logit.n

    # --------------------------------------------------------------------- état
    @property
    def samples(self) -> int:
        return self.logit.n

    @property
    def eta(self) -> float:
        return self.logit.eta

    def state(self) -> Dict:
        return {
            "samples": self.logit.n,
            "eta": round(self.logit.eta, 4),
            "last_was_error": bool(self.logit.last_was_error),
            "consecutive_errors": int(self.logit.consecutive_errors),
            "calibration_active": self.calibrator.active,
            "calibration_samples": self.calibrator.n,
        }
