# -*- coding: utf-8 -*-
"""
Configuration du Predicteur Pro V14.

Toutes les options peuvent être fournies par variables d'environnement ou via un
fichier `.env` à la racine du dossier `predictor/` (voir `.env.example`).
Aucun secret (session-id, clés API) n'est jamais codé en dur dans le code source.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_credentials_file() -> dict:
    """Lit `credentials.py` (fichier LOCAL, ignoré par git) s'il existe.

    Permet de coder les clés directement dans le projet (utilisateur unique,
    mode test) sans passer par des variables d'environnement. Chargement par
    chemin explicite : aucun conflit de nom, aucune dépendance au sys.path.

    Format attendu :
        CRASH_STATE_URL   = "https://.../state"
        CRASH_CUSTOMER_ID = "..."
        CRASH_SESSION_ID  = "..."
    """
    path = BASE_DIR / "credentials.py"
    if not path.exists():
        return {}
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location("_predictor_credentials", path)
        if spec is None or spec.loader is None:
            return {}
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception:
        return {}
    return {
        "state_url": getattr(module, "CRASH_STATE_URL", "") or "",
        "customer_id": getattr(module, "CRASH_CUSTOMER_ID", "") or "",
        "session_id": getattr(module, "CRASH_SESSION_ID", "") or "",
    }


def _load_dotenv(path: Path) -> None:
    """Charge un fichier .env minimal (KEY=VALUE). L'environnement existant garde la priorité."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env(name: str, default, cast=str):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return cast(raw)
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "oui", "on")


def _env_float_tuple(name: str, default: tuple) -> tuple:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return tuple(float(part) for part in raw.split(",") if part.strip())
    except ValueError:
        return default


@dataclass
class Config:
    # ---- Source de données ----
    mode: str = "simulate"            # "simulate" (données synthétiques) | "live" (API crash)
    state_url: str = ""               # ex. https://.../state  (mode live uniquement)
    customer_id: str = ""             # en-tête customer-id   (mode live uniquement)
    session_id: str = ""              # en-tête session-id    (mode live) — JAMAIS dans git
    poll_interval: float = 1.5        # secondes entre deux interrogations (live)

    # ---- Simulateur de manches (démo / tests) ----
    sim_interval: float = 4.0         # durée moyenne d'une manche simulée (s)
    sim_jitter: float = 2.0           # bruit uniforme ajouté à l'intervalle
    sim_house_edge: float = 0.03      # distribution : P(coef >= x) = (1 - edge) / x

    # ---- Persistance ----
    db_path: str = str(BASE_DIR / "data" / "predictor.db")

    # ---- Serveur ----
    host: str = "0.0.0.0"
    port: int = 8000

    # ---- Moteur d'apprentissage ----
    min_history: int = 30             # manches observées avant la première prédiction
    tau_init: float = 0.75            # probabilité minimale requise pour recommander
    tau_min: float = 0.60
    tau_max: float = 0.97
    tau_step_up: float = 0.02         # resserrement du seuil après une ERREUR
    tau_step_down: float = 0.005      # relâchement du seuil après une réussite
    target_grid: tuple = field(default_factory=lambda: tuple(round(1.2 + 0.1 * i, 2) for i in range(19)))
    abstain_on_negative_ev: bool = False  # True => s'abstient si aucune cible n'a d'espérance positive

    # ---- Mémoire d'erreurs ----
    memory_maxlen: int = 300
    memory_max_age_s: float = 3 * 3600
    memory_target_tol: float = 0.20   # tolérance de cible : ±0.20x autour d'un échec stocké
    veto_distance: float = 0.75       # distance standardisée sous laquelle une cible est refusée
    penalty_distance: float = 2.0     # distance sous laquelle la probabilité est pénalisée
    penalty_factor: float = 0.85

    # ---- Apprentissage / dérive ----
    replay_size: int = 2000           # tampon de rejouabilité (dernières observations étiquetées)
    drift_window: int = 60            # fenêtre de prédictions terminées pour surveiller la dérive
    drift_margin: float = 0.08        # écart sous-référence toléré avant réentraînement
    drift_cooldown_s: float = 120.0

    @classmethod
    def from_env(cls) -> "Config":
        _load_dotenv(BASE_DIR / ".env")
        creds = _load_credentials_file()  # clés en dur dans credentials.py (local, hors git)
        defaults = cls()
        grid = _env_float_tuple("PREDICTOR_TARGET_GRID", ())
        return cls(
            mode=_env("PREDICTOR_MODE", "live" if creds.get("session_id") else "simulate").lower(),
            state_url=_env("CRASH_STATE_URL", creds.get("state_url", "")),
            customer_id=_env("CRASH_CUSTOMER_ID", creds.get("customer_id", "")),
            session_id=_env("CRASH_SESSION_ID", creds.get("session_id", "")),
            poll_interval=_env("PREDICTOR_POLL_INTERVAL", 1.5, float),
            sim_interval=_env("PREDICTOR_SIM_INTERVAL", 4.0, float),
            sim_jitter=_env("PREDICTOR_SIM_JITTER", 2.0, float),
            sim_house_edge=_env("PREDICTOR_SIM_HOUSE_EDGE", 0.03, float),
            db_path=_env("PREDICTOR_DB", defaults.db_path),
            host=_env("PREDICTOR_HOST", "0.0.0.0"),
            port=_env("PREDICTOR_PORT", 8000, int),
            min_history=_env("PREDICTOR_MIN_HISTORY", 30, int),
            tau_init=_env("PREDICTOR_TAU", 0.75, float),
            abstain_on_negative_ev=_env_bool("PREDICTOR_ABSTAIN", False),
            target_grid=grid if grid else defaults.target_grid,
        )
