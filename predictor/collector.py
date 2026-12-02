# -*- coding: utf-8 -*-
"""
Collecteurs de manches.

- `SimulatedCollector` : génère des manches synthétiques (distribution type jeu
  crash, P(coef >= x) = (1 - marge) / x) pour la démo, les tests et le backtest.
  Utile aussi quand la passerelle API n'est pas joignable.
- `LiveCollector`      : interroge la même API que la V13 (GET /state, en-têtes
  customer-id / session-id) et lit `stopCoefficients[0]`. Les identifiants sont
  lus depuis l'environnement / `.env` — jamais codés en dur.

Les deux tournent dans un thread daemon et nourrissent `Engine.on_round`.
"""
from __future__ import annotations

import random
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import requests

from config import Config


class BaseCollector:
    mode = "base"

    def __init__(self, engine, cfg: Config):
        self.engine = engine
        self.cfg = cfg
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.running = False
        self.state = "stopped"       # stopped | ok | error
        self.message = ""
        self.last_poll: Optional[float] = None
        self.last_round_at: Optional[float] = None
        self.consecutive_errors = 0

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self.running = True
        self.state = "ok"
        self.message = ""
        self._thread = threading.Thread(target=self._safe_loop, daemon=True,
                                        name=f"collector-{self.mode}")
        self._thread.start()

    def stop(self) -> None:
        if not self.running and self._thread is None:
            return
        self._stop.set()
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._thread = None
        self.state = "stopped"
        self.message = ""

    def _safe_loop(self) -> None:
        try:
            self._loop()
        except Exception as exc:  # pragma: no cover — filet de sécurité
            self.state = "error"
            self.message = f"Erreur interne du collecteur : {exc}"
        finally:
            self.running = False

    def _loop(self) -> None:  # pragma: no cover
        raise NotImplementedError

    def status(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "state": self.state if self.running else "stopped",
            "message": self.message,
            "mode": self.mode,
            "last_poll": self.last_poll,
            "last_round_at": self.last_round_at,
            "consecutive_errors": self.consecutive_errors,
        }


class SimulatedCollector(BaseCollector):
    mode = "simulate"

    def __init__(self, engine, cfg: Config):
        super().__init__(engine, cfg)
        self._rng = random.Random()
        self._counter = 0

    def _draw(self) -> float:
        """Distribution type jeu crash : P(coef >= x) = (1 - marge) / x, plancher 1.00."""
        u = max(self._rng.random(), 1e-9)
        raw = (1.0 - self.cfg.sim_house_edge) / u
        return round(max(1.0, min(raw, 500.0)), 2)

    def _loop(self) -> None:
        while not self._stop.is_set():
            delay = self.cfg.sim_interval + self._rng.uniform(0, max(0.0, self.cfg.sim_jitter))
            if self._stop.wait(delay):
                break
            self._counter += 1
            coefficient = self._draw()
            self.last_poll = time.time()
            self.last_round_at = self.last_poll
            self.engine.on_round(
                coefficient,
                round_id=f"SIM-{self._counter:06d}",
                server_time=datetime.now(timezone.utc).isoformat(),
                source="simulate",
            )


class LiveCollector(BaseCollector):
    mode = "live"

    def __init__(self, engine, cfg: Config):
        super().__init__(engine, cfg)
        self._session = requests.Session()

    def _loop(self) -> None:
        if not self.cfg.state_url or not self.cfg.session_id:
            self.state = "error"
            self.message = ("Mode live sans configuration : définissez CRASH_STATE_URL, "
                            "CRASH_CUSTOMER_ID et CRASH_SESSION_ID dans .env")
            return
        self._session.headers.update({
            "accept": "application/json",
            "customer-id": self.cfg.customer_id,
            "session-id": self.cfg.session_id,
        })
        last_coefficient: Optional[float] = None
        last_seen = 0.0

        while not self._stop.is_set():
            poll = max(0.5, self.cfg.poll_interval)
            if self.consecutive_errors:
                poll *= min(8.0, 1.0 + self.consecutive_errors / 2.0)  # backoff progressif
            if self._stop.wait(poll):
                break
            try:
                res = self._session.get(self.cfg.state_url, timeout=8)
                self.last_poll = time.time()
                if res.status_code in (401, 403):
                    self.consecutive_errors += 1
                    self.state = "error"
                    self.message = ("Le session-id est refusé ou expiré (HTTP "
                                    f"{res.status_code}). Renouvelez-le dans .env.")
                    continue
                if res.status_code != 200:
                    self.consecutive_errors += 1
                    self.state = "error"
                    self.message = f"API : HTTP {res.status_code}"
                    continue

                data = res.json()
                raw = data.get("stopCoefficients")
                if isinstance(raw, (list, tuple)):
                    raw = raw[0] if raw else None
                if raw is None or raw == "":
                    self.state = "ok"
                    self.consecutive_errors = 0
                    self.message = ""
                    continue
                coefficient = float(raw)
                if not (coefficient >= 1.0):
                    continue

                round_cfg = data.get("roundConfig") or {}
                round_id = round_cfg.get("id")
                server_time = data.get("stateChangedAt") or data.get("currentTime")

                # Garde-fou V13 : sans identifiant de manche, même coefficient
                # reçu en moins de 7 s = même observation probable.
                now = time.time()
                if round_id is None and last_coefficient is not None \
                        and abs(coefficient - last_coefficient) < 1e-9 and (now - last_seen) < 7.0:
                    self.state = "ok"
                    continue

                result = self.engine.on_round(
                    coefficient,
                    round_id=str(round_id) if round_id is not None else None,
                    server_time=server_time,
                    source="live",
                )
                if result.get("event") != "duplicate":
                    self.last_round_at = now
                    last_coefficient = coefficient
                    last_seen = now
                self.state = "ok"
                self.consecutive_errors = 0
                self.message = ""
            except requests.RequestException as exc:
                self.consecutive_errors += 1
                self.state = "error"
                self.message = f"Connexion API impossible : {type(exc).__name__}. " \
                               f"Vérifie la session et l'accès réseau."
            except (ValueError, TypeError):
                self.state = "error"
                self.message = "Réponse API illisible (JSON invalide)."
