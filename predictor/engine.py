# -*- coding: utf-8 -*-
"""
Moteur d'apprentissage — orchestration complète.

Cycle à chaque manche finale :
  1. déduplication + enregistrement (SQLite) ;
  2. vérification de la prédiction en cours (rounds 1 → 3, comme la V13) ;
  3. apprentissage INSTANTANÉ du résultat :
       - le modèle est mis à jour avec UN échantillon (pas adaptatif renforcé après erreur) ;
       - la calibration isotonique est mise à jour ;
       - en cas d'échec, la situation est ajoutée à la mémoire d'erreurs ;
       - le seuil de recommandation τ est resserré (erreur) ou relâché (réussite) ;
  4. création d'une nouvelle prédiction : grille de cibles, probabilités calibrées,
     espérance mathématique, veto éventuel par la mémoire d'erreurs, abstention.

Contrairement à la V13, une seule prédiction est active à la fois : les manches
de vérification ne sont JAMAIS partagées entre deux prédictions. Les statistiques
sont donc indépendantes par construction (plus besoin de « déduplication a priori »).
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from config import Config
from features import FEATURE_NAMES, extract
from memory import ErrorMemory
from model import ModelBundle
from storage import Store

CALIBRATION_BINS = (
    (0.00, 0.80, "< 80 %"),
    (0.80, 0.90, "80–89 %"),
    (0.90, 0.95, "90–94 %"),
    (0.95, 1.01, "95–100 %"),
)


def _parse_server_time(server_time: Optional[str]) -> Optional[float]:
    if not server_time:
        return None
    try:
        return datetime.fromisoformat(str(server_time).replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return None


def wilson_lower(successes: int, attempts: int, z: float = 1.96) -> float:
    """Borne basse de Wilson à 95 % : évite de tirer conclusion d'un petit échantillon."""
    if attempts <= 0:
        return 0.0
    p = successes / attempts
    z2 = z * z
    denominator = 1 + z2 / attempts
    center = p + z2 / (2 * attempts)
    margin = z * math.sqrt((p * (1 - p) / attempts) + (z2 / (4 * attempts * attempts)))
    return max(0.0, (center - margin) / denominator)


class Engine:
    def __init__(self, cfg: Config, store: Store):
        self.cfg = cfg
        self.store = store
        self._lock = threading.RLock()

        self.rounds: deque = deque(maxlen=200)
        self.round_meta: deque = deque(maxlen=50)      # (coefficient, ts, round_id)
        self.pending: Optional[Dict[str, Any]] = None
        self.model = ModelBundle(n_features=len(FEATURE_NAMES))
        self.memory = ErrorMemory(
            maxlen=cfg.memory_maxlen, max_age_s=cfg.memory_max_age_s,
            target_tol=cfg.memory_target_tol, veto_distance=cfg.veto_distance,
            penalty_distance=cfg.penalty_distance,
            transform_fn=lambda v: self.model.scaler.transform(np.asarray(v, dtype=float)),
        )
        self.replay: deque = deque(maxlen=cfg.replay_size)   # (features, y) étiqueté
        self.outcomes: deque = deque(maxlen=400)             # (success, baseline_prob)
        self.cal_points: deque = deque(maxlen=2000)          # (prob_annoncée, y)

        self.tau = float(store.get_meta("tau", cfg.tau_init))
        self.tau_prev = self.tau
        self.tau_direction = "stable"
        self.drift_events = int(store.get_meta("drift_events", 0))
        self.last_drift_at = float(store.get_meta("last_drift_at", 0))
        self.collector: Optional[Any] = None  # injecté par l'application

        self._restore()

    # ------------------------------------------------------------------ reprise
    def _restore(self) -> None:
        """Recharge l'historique, la prédiction en cours, la mémoire d'erreurs,
        et réentraîne le modèle sur les résultats déjà observés."""
        with self._lock:
            total = self.store.count_rounds()
            for row in reversed(self.store.recent_rounds(limit=50)):
                self.round_meta.appendleft(
                    (row["coefficient"], row["recorded_at"], row["round_id"]))
            # Les 200 dernières manches dans l'ordre chronologique :
            recent = self.store.recent_rounds(limit=200)
            for row in reversed(recent):
                self.rounds.append(row["coefficient"])

            completed = self.store.completed_predictions()
            for pred in completed:
                y = 1 if pred["status"] == "success" else 0
                feats = pred.get("features") or []
                if feats:
                    self.model.learn(feats, y)
                    self.replay.append((feats, y))
                self.outcomes.append((y == 1, pred.get("baseline_prob")))
                self.cal_points.append((pred.get("prob") or 0.5, y))

            self.memory.restore(
                self.store.recent_errors(limit=self.cfg.memory_maxlen,
                                         max_age_s=self.cfg.memory_max_age_s))

            pending = self.store.pending_prediction()
            if pending is not None:
                self.pending = pending

            if total or completed:
                self.store.log(
                    "system",
                    f"♻️ Reprise de la session : {total} manches, {len(completed)} prédictions "
                    f"réapprises dans le modèle, τ = {self.tau:.2f}, "
                    f"{self.memory.stats()['stored']} erreurs en mémoire.")

    # ------------------------------------------------------- entrée : une manche
    def on_round(self, coefficient: float, round_id: Optional[str] = None,
                 server_time: Optional[str] = None, source: str = "live") -> Dict[str, Any]:
        coefficient = float(coefficient)
        if not math.isfinite(coefficient) or coefficient < 1.0:
            return {"event": "ignored", "reason": "coefficient invalide"}
        now = time.time()
        ts = _parse_server_time(server_time) or now

        with self._lock:
            if not self.store.add_round(coefficient, round_id, server_time,
                                        recorded_at=now, source=source):
                return {"event": "duplicate"}

            self.rounds.append(coefficient)
            self.round_meta.append((coefficient, ts, round_id))

            actions: List[Dict[str, Any]] = []
            if self.pending is not None:
                actions.extend(self._verify_pending(coefficient, round_id, ts, now))
            else:
                pred = self._maybe_create_prediction(now)
                if pred:
                    actions.append({"event": "prediction", "id": pred["id"]})
            self._maybe_check_drift(now)
            return {"event": "round", "coefficient": coefficient, "actions": actions}

    # ------------------------------------------------- vérification (rounds 1-3)
    def _verify_pending(self, coefficient: float, round_id: Optional[str],
                        ts: float, now: float) -> List[Dict[str, Any]]:
        p = self.pending
        p["observed"].append({"coefficient": coefficient, "round_id": round_id, "ts": ts})
        k = len(p["observed"])

        if coefficient >= p["target"]:
            self._finalize(p, success=True, verified_round=k, now=now)
            return [{"event": "resolved", "status": "success", "round": k}]

        if k < 3:
            p["current_round"] = k + 1
            self.store.update_prediction(p["id"], current_round=k + 1,
                                         observed_json=json.dumps(p["observed"]))
            return [{"event": "round_observed", "round": k}]

        self._finalize(p, success=False, verified_round=None, now=now)
        return [{"event": "resolved", "status": "failed", "round": None}]

    def _finalize(self, p: Dict[str, Any], success: bool,
                  verified_round: Optional[int], now: float) -> None:
        status = "success" if success else "failed"
        self.store.update_prediction(
            p["id"], status=status, verified_round=verified_round, completed_at=now,
            observed_json=json.dumps(p["observed"]))

        feats = p.get("features") or []
        info = self.model.learn(feats, 1 if success else 0) if feats else \
            {"eta": self.model.eta, "mistake": not success, "p_before": p.get("prob", 0.5)}

        self.replay.append((feats, 1 if success else 0))
        self.outcomes.append((success, p.get("baseline_prob")))
        self.cal_points.append((p.get("prob") or 0.5, 1 if success else 0))

        target = float(p["target"])
        prob = float(p.get("prob") or 0.0)

        if success:
            self.tau_prev = self.tau
            self.tau = max(self.cfg.tau_min, self.tau - self.cfg.tau_step_down)
            self.tau_direction = "baisse" if self.tau < self.tau_prev else "stable"
            self.store.set_meta("tau", self.tau)
            self.store.log(
                "success",
                f"✅ Validé au round {verified_round} — cible {target:.2f}x · P annoncée "
                f"{prob * 100:.1f} % · τ relâché à {self.tau:.3f} · pas d'apprentissage η = "
                f"{info['eta']:.3f}.")
        else:
            # ---- APPRENTISSAGE DE L'ERREUR, IMMÉDIAT ----
            self.memory.add_failure(now, target, feats)
            self.store.add_error(now, target, None, feats)
            self.tau_prev = self.tau
            self.tau = min(self.cfg.tau_max, self.tau + self.cfg.tau_step_up)
            self.tau_direction = "hausse" if self.tau > self.tau_prev else "stable"
            self.store.set_meta("tau", self.tau)
            eta_msg = (f"pas d'apprentissage η renforcé à {info['eta']:.3f}"
                       if info.get("mistake") else f"pas d'apprentissage η = {info['eta']:.3f}")
            self.store.log(
                "error",
                f"❌ Erreur apprise immédiatement — cible {target:.2f}x manquée après 3 manches · "
                f"situation placée en mémoire d'erreurs (veto/similarité) · τ resserré à "
                f"{self.tau:.3f} · {eta_msg}.")

        self.pending = None

    # ------------------------------------------------- création d'une prédiction
    def _maybe_create_prediction(self, now: float) -> Optional[Dict[str, Any]]:
        if len(self.rounds) < self.cfg.min_history:
            return None
        base = list(self.rounds)
        window = base[-200:]

        candidates: List[Dict[str, Any]] = []
        vetoed = 0
        penalized = 0

        # Rétraction (shrinkage) vers la référence empirique : quand le modèle est
        # jeune (< 500 apprentissages), sa probabilité est mélangée avec la
        # fréquence observée. Le modèle appris prend le pas à mesure qu'il mûrit.
        blend_w = min(1.0, self.model.samples / 500.0)

        for target in self.cfg.target_grid:
            feats = extract(base, float(target))
            action, dist = self.memory.check(now, feats, float(target))
            if action == "veto":
                vetoed += 1
                continue

            raw = self.model.predict_raw(feats)
            # Référence empirique honnête : fréquence observée des cibles >= T
            # dans les 200 dernières manches, projetée sur 3 manches.
            q_emp = sum(1 for c in window if c >= target) / max(1, len(window))
            p_emp = 1.0 - (1.0 - q_emp) ** 3
            prob = blend_w * self.model.calibrate(raw) + (1.0 - blend_w) * p_emp
            if action == "penalty":
                prob *= self.cfg.penalty_factor
                penalized += 1

            prob = min(0.999, max(0.001, prob))
            q1 = 1.0 - (1.0 - prob) ** (1.0 / 3.0)          # P(manche simple >= cible)
            ev = (target - 1.0) * q1 - (1.0 - q1)           # espérance par mise de 1 unité

            candidates.append({
                "target": float(target), "features": feats, "prob_raw": raw, "prob": prob,
                "ev": ev, "baseline_prob": p_emp, "penalized": action == "penalty",
            })

        if vetoed:
            self.store.log(
                "memory",
                f"🛡️ Mémoire d'erreurs : {vetoed} cible(s) refusée(s) — situation trop proche "
                f"d'un échec récent (distance ≤ {self.cfg.veto_distance}). "
                f"L'IA ne rejoue pas la même erreur.")
        if not candidates:
            self.store.log("abstain", "⏸️ Abstention : toutes les cibles sont vetoées par la mémoire d'erreurs.")
            return None

        best = max(candidates, key=lambda c: c["ev"])

        if best["prob"] < self.tau:
            self.store.log(
                "abstain",
                f"⏸️ Abstention : meilleure cible {best['target']:.2f}x à "
                f"{best['prob'] * 100:.1f} % < seuil appris τ = {self.tau:.2f}. "
                f"L'IA préfère ne pas recommander plutôt que de répéter une situation risquée.")
            return None

        if self.cfg.abstain_on_negative_ev and best["ev"] < 0:
            self.store.log(
                "abstain",
                f"⏸️ Abstention (EV) : aucune cible à espérance positive (meilleure EV "
                f"{best['ev'] * 100:+.1f} %).")
            return None

        conf = self._confidence(best["prob"])
        pred = {
            "created_at": now, "target": best["target"], "prob_raw": best["prob_raw"],
            "prob": best["prob"], "baseline_prob": best["baseline_prob"], "ev": best["ev"],
            "conf": conf, "status": "pending", "verified_round": None, "completed_at": None,
            "current_round": 1, "features": best["features"], "observed": [],
            "penalized": best["penalized"],
        }
        pid = self.store.insert_prediction(pred)
        pred["id"] = pid
        self.pending = pred

        emp_txt = (f"réf. empirique {best['baseline_prob'] * 100:.1f} %"
                   if best["baseline_prob"] is not None else "réf. empirique n/d")
        extra = " · prob. pénalisée (mémoire d'erreurs)" if best["penalized"] else ""
        self.store.log(
            "prediction",
            f"🎯 Nouvelle cible {best['target']:.2f}x — P(3 manches) = {best['prob'] * 100:.1f} % "
            f"({emp_txt}) · EV estimée {best['ev'] * 100:+.1f} % / mise · confiance {conf} % · "
            f"τ = {self.tau:.2f}{extra}.")
        return {"id": pid}

    def _confidence(self, prob: float) -> int:
        sample_score = min(1.0, len(self.rounds) / 200.0)
        ece = self._ece()
        cal_score = 0.5 if ece is None else max(0.0, 1.0 - 4.0 * ece)
        conf = 100.0 * (0.60 * prob + 0.25 * sample_score + 0.15 * cal_score)
        return int(max(5, min(99, round(conf))))

    # ------------------------------------------------------ dérive & réentraînement
    def _maybe_check_drift(self, now: float) -> None:
        window = list(self.outcomes)[-self.cfg.drift_window:]
        if len(window) < self.cfg.drift_window:
            return
        if now - self.last_drift_at < self.cfg.drift_cooldown_s:
            return
        model_acc = sum(1 for s, _ in window if s) / len(window)
        bases = [b for _, b in window if b is not None]
        if not bases:
            return
        base_acc = sum(bases) / len(bases)
        if model_acc < base_acc - self.cfg.drift_margin:
            n = self.model.retrain(list(self.replay), epochs=6)
            self.drift_events += 1
            self.last_drift_at = now
            self.tau = min(self.cfg.tau_max, self.tau + 0.01)
            self.store.set_meta("drift_events", self.drift_events)
            self.store.set_meta("last_drift_at", self.last_drift_at)
            self.store.set_meta("tau", self.tau)
            self.store.log(
                "drift",
                f"🔄 Dérive détectée : fiabilité {model_acc * 100:.0f} % < référence empirique "
                f"{base_acc * 100:.0f} % − marge → réinitialisation du modèle et réentraînement "
                f"sur {n} observations récentes · τ relevé à {self.tau:.3f}.")

    # ------------------------------------------------------------------ statistiques
    def _ece(self) -> Optional[float]:
        pts = list(self.cal_points)
        if len(pts) < 20:
            return None
        n = len(pts)
        total = 0.0
        for lo, hi, _ in CALIBRATION_BINS:
            group = [(p, y) for p, y in pts if lo <= p < hi]
            if not group:
                continue
            mean_p = sum(p for p, _ in group) / len(group)
            obs = sum(y for _, y in group) / len(group)
            total += (len(group) / n) * abs(mean_p - obs)
        return total

    def _calibration_table(self, completed: List[Dict]) -> Dict[str, Any]:
        if not completed:
            return {"bins": [], "ece": None, "brier": None,
                    "mean_announced": None, "mean_observed": None}
        n = len(completed)
        bins = []
        ece = 0.0
        for lo, hi, label in CALIBRATION_BINS:
            group = [p for p in completed if lo <= (p.get("prob") or 0.0) < hi]
            if group:
                mean_p = sum(p.get("prob") or 0.0 for p in group) / len(group)
                obs = sum(1 for p in group if p["status"] == "success") / len(group)
                ece += (len(group) / n) * abs(mean_p - obs)
                bins.append({"label": label, "count": len(group),
                             "mean_announced": mean_p, "observed": obs})
            else:
                bins.append({"label": label, "count": 0,
                             "mean_announced": None, "observed": None})
        brier = sum(((p.get("prob") or 0.0) - (1 if p["status"] == "success" else 0)) ** 2
                    for p in completed) / n
        mean_announced = sum(p.get("prob") or 0.0 for p in completed) / n
        mean_observed = sum(1 for p in completed if p["status"] == "success") / n
        return {"bins": bins, "ece": ece, "brier": brier,
                "mean_announced": mean_announced, "mean_observed": mean_observed}

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            completed = self.store.completed_predictions(limit=5000)
            successes = sum(1 for p in completed if p["status"] == "success")
            failed = len(completed) - successes
            rate = (successes / len(completed)) if completed else None
            wilson = wilson_lower(successes, len(completed)) if completed else None

            today = datetime.now().date().isoformat()
            today_done = today_ok = 0
            for p in completed:
                if p.get("completed_at") and \
                        datetime.fromtimestamp(p["completed_at"]).date().isoformat() == today:
                    today_done += 1
                    today_ok += 1 if p["status"] == "success" else 0

            # Validation par round (statistiques conditionnelles, comme la V13).
            r1_ok = sum(1 for p in completed if p["status"] == "success" and p.get("verified_round") == 1)
            r2_ok = sum(1 for p in completed if p["status"] == "success" and p.get("verified_round") == 2)
            r3_ok = sum(1 for p in completed if p["status"] == "success" and p.get("verified_round") == 3)
            r1_att = len(completed)
            r2_att = r2_ok + failed
            r3_att = r3_ok + failed

            calibration = self._calibration_table(completed)

            # Modèle vs référence empirique (honnêteté : le signal existe-t-il ?)
            with_base = [p for p in completed if p.get("baseline_prob") is not None]
            signal = None
            if len(with_base) >= 30:
                m_prob = sum(p.get("prob") or 0.0 for p in with_base) / len(with_base)
                m_base = sum(p["baseline_prob"] for p in with_base) / len(with_base)
                m_obs = sum(1 for p in with_base if p["status"] == "success") / len(with_base)
                gap_pp = (m_obs - m_base) * 100.0
                if gap_pp > 2.0:
                    verdict = (f"Avantage apparent : {gap_pp:+.1f} points au-dessus de la référence "
                               f"empirique. À confirmer avec plus de données — cela peut rester du hasard.")
                elif gap_pp < -2.0:
                    verdict = (f"Sous-performance vs référence ({gap_pp:+.1f} points) : le modèle "
                               f"annonce des probabilités trop optimistes pour ces manches. "
                               f"La rétraction vers la référence et le seuil τ adaptatif corrigent.")
                else:
                    verdict = ("Aucun avantage mesurable au-delà de la référence empirique : "
                               "comportement cohérent avec des manches statistiquement indépendantes.")
                signal = {"model_prob": m_prob, "baseline_prob": m_base,
                          "observed": m_obs, "gap_pp": gap_pp, "verdict": verdict,
                          "count": len(with_base)}

            mem = self.memory.stats()
            collector = self.collector.status() if self.collector else {
                "running": False, "state": "stopped", "message": "", "mode": self.cfg.mode}

            history = [{
                "id": p["id"], "target": p["target"], "prob": p.get("prob"), "conf": p.get("conf"),
                "ev": p.get("ev"), "status": p["status"], "verified_round": p.get("verified_round"),
                "current_round": p.get("current_round", 1), "created_at": p.get("created_at"),
                "completed_at": p.get("completed_at"),
                "baseline_prob": p.get("baseline_prob"),
                "observed": [o.get("coefficient") for o in p.get("observed", [])],
            } for p in self.store.recent_predictions(limit=30)]

            pending_out = None
            if self.pending:
                pp = self.pending
                pending_out = {
                    "id": pp["id"], "target": pp["target"], "prob": pp.get("prob"),
                    "prob_raw": pp.get("prob_raw"), "baseline_prob": pp.get("baseline_prob"),
                    "ev": pp.get("ev"), "conf": pp.get("conf"), "current_round": pp.get("current_round", 1),
                    "created_at": pp.get("created_at"), "penalized": bool(pp.get("penalized")),
                    "observed": [{"coefficient": o.get("coefficient"), "ts": o.get("ts")}
                                 for o in pp.get("observed", [])],
                }

            return {
                "now": time.time(),
                "mode": self.cfg.mode,
                "collector": collector,
                "rounds": {
                    "total": self.store.count_rounds(),
                    "recent": [{
                        "coefficient": c, "ts": ts, "round_id": rid,
                        "time": datetime.fromtimestamp(ts).strftime("%H:%M:%S"),
                    } for c, ts, rid in reversed(list(self.round_meta)[-12:])],
                },
                "prediction": pending_out,
                "stats": {
                    "completed": len(completed), "success": successes, "failed": failed,
                    "rate": rate, "wilson": wilson,
                    "today": {"success": today_ok, "done": today_done},
                    "round_validation": [
                        {"round": 1, "success": r1_ok, "attempts": r1_att,
                         "rate": (r1_ok / r1_att) if r1_att else None},
                        {"round": 2, "success": r2_ok, "attempts": r2_att,
                         "rate": (r2_ok / r2_att) if r2_att else None},
                        {"round": 3, "success": r3_ok, "attempts": r3_att,
                         "rate": (r3_ok / r3_att) if r3_att else None},
                    ],
                    "calibration": calibration,
                    "signal": signal,
                },
                "learning": {
                    "tau": self.tau, "tau_prev": self.tau_prev, "tau_direction": self.tau_direction,
                    "tau_bounds": [self.cfg.tau_min, self.cfg.tau_max],
                    "model": self.model.state(),
                    "replay_size": len(self.replay),
                    "drift": {"events": self.drift_events, "last_at": self.last_drift_at or None,
                              "window": self.cfg.drift_window, "margin": self.cfg.drift_margin},
                    "memory": mem,
                    "log": self.store.recent_log(limit=40),
                },
                "history": history,
                "config_public": {
                    "grid": list(self.cfg.target_grid), "min_history": self.cfg.min_history,
                    "abstain_on_negative_ev": self.cfg.abstain_on_negative_ev,
                    "target_rounds": 3,
                },
            }
