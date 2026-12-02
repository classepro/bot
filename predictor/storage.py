# -*- coding: utf-8 -*-
"""
Persistance SQLite (sûre pour les threads) : manches, prédictions, mémoire
d'erreurs, journal d'apprentissage et méta-données.

Contrairement à la V13 (localStorage du navigateur), tout est centralisé côté
serveur : le modèle peut rejouer l'historique complet au démarrage et les
statistiques survivent aux rechargements de page.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, List, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rounds (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    round_id     TEXT,
    coefficient  REAL NOT NULL,
    server_time  TEXT,
    recorded_at  REAL NOT NULL,
    source       TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_rounds_round_id
    ON rounds (round_id) WHERE round_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_rounds_id ON rounds (id);

CREATE TABLE IF NOT EXISTS predictions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at     REAL NOT NULL,
    target         REAL NOT NULL,
    prob_raw       REAL,
    prob           REAL,
    baseline_prob  REAL,
    ev             REAL,
    conf           INTEGER,
    status         TEXT NOT NULL DEFAULT 'pending',  -- pending | success | failed
    verified_round INTEGER,
    completed_at   REAL,
    current_round  INTEGER DEFAULT 1,
    features_json  TEXT,
    observed_json  TEXT DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS error_memory (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    REAL NOT NULL,
    target        REAL NOT NULL,
    sim           REAL,
    features_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS learning_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    kind       TEXT NOT NULL,
    message    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

_PREDICTION_COLUMNS = (
    "created_at", "target", "prob_raw", "prob", "baseline_prob", "ev", "conf",
    "status", "verified_round", "completed_at", "current_round",
    "features_json", "observed_json",
)


def _row_to_prediction(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["observed"] = json.loads(d.pop("observed_json") or "[]")
    d["features"] = json.loads(d.pop("features_json") or "[]")
    return d


class Store:
    """Accès SQLite unique, protégé par un verrou ré-entrant."""

    def __init__(self, path: str):
        self._lock = threading.RLock()
        if path != ":memory:":
            parent = os.path.dirname(os.path.abspath(path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        try:
            self._conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass  # ignoré pour les bases en mémoire
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # ------------------------------------------------------------------ manches
    def add_round(self, coefficient: float, round_id: Optional[str] = None,
                  server_time: Optional[str] = None, recorded_at: Optional[float] = None,
                  source: str = "live") -> bool:
        """Insère une manche finale. Retourne False si c'est un doublon.

        Déduplication identique à la V13 : priorité à l'identifiant de manche de
        l'API ; à défaut, même coefficient reçu dans une fenêtre de 7 s.
        """
        coefficient = float(coefficient)
        recorded_at = float(recorded_at or time.time())
        with self._lock:
            if round_id is not None:
                rid = str(round_id)
                cur = self._conn.execute("SELECT 1 FROM rounds WHERE round_id = ?", (rid,))
                if cur.fetchone():
                    return False
            else:
                cur = self._conn.execute(
                    "SELECT coefficient, recorded_at FROM rounds ORDER BY id DESC LIMIT 1")
                last = cur.fetchone()
                if (last is not None
                        and abs(last["coefficient"] - coefficient) < 1e-9
                        and (recorded_at - last["recorded_at"]) < 7.0):
                    return False
            self._conn.execute(
                "INSERT INTO rounds (round_id, coefficient, server_time, recorded_at, source) "
                "VALUES (?, ?, ?, ?, ?)",
                (str(round_id) if round_id is not None else None,
                 coefficient, server_time, recorded_at, source),
            )
            self._conn.commit()
            return True

    def count_rounds(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) AS c FROM rounds").fetchone()["c"])

    def recent_rounds(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Dernières manches, de la plus récente à la plus ancienne."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT round_id, coefficient, server_time, recorded_at FROM rounds "
                "ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def iter_rounds_asc(self) -> Iterator[float]:
        """Toutes les manches, du plus ancien au plus récent (backtest / reprise)."""
        with self._lock:
            rows = self._conn.execute("SELECT coefficient FROM rounds ORDER BY id ASC").fetchall()
        for r in rows:
            yield float(r["coefficient"])

    # ------------------------------------------------------------- prédictions
    def insert_prediction(self, p: Dict[str, Any]) -> int:
        values = [
            p.get("created_at", time.time()), p["target"], p.get("prob_raw"), p.get("prob"),
            p.get("baseline_prob"), p.get("ev"), p.get("conf"), p.get("status", "pending"),
            p.get("verified_round"), p.get("completed_at"), p.get("current_round", 1),
            json.dumps(p.get("features", [])), json.dumps(p.get("observed", [])),
        ]
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO predictions (created_at, target, prob_raw, prob, baseline_prob, ev, "
                "conf, status, verified_round, completed_at, current_round, features_json, observed_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", values)
            self._conn.commit()
            return int(cur.lastrowid)

    def update_prediction(self, pid: int, **fields: Any) -> None:
        allowed = [c for c in _PREDICTION_COLUMNS if c in fields]
        if not allowed:
            return
        sets = ", ".join(f"{c} = ?" for c in allowed)
        values = []
        for c in allowed:
            v = fields[c]
            if c in ("features_json", "observed_json") and not isinstance(v, str):
                v = json.dumps(v)
            values.append(v)
        values.append(int(pid))
        with self._lock:
            self._conn.execute(f"UPDATE predictions SET {sets} WHERE id = ?", values)
            self._conn.commit()

    def get_prediction(self, pid: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM predictions WHERE id = ?", (int(pid),)).fetchone()
        return _row_to_prediction(row) if row else None

    def pending_prediction(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM predictions WHERE status = 'pending' ORDER BY id DESC LIMIT 1").fetchone()
        return _row_to_prediction(row) if row else None

    def completed_predictions(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Prédictions terminées (success/failed), ordre chronologique."""
        sql = "SELECT * FROM predictions WHERE status IN ('success', 'failed') ORDER BY id ASC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self._lock:
            rows = self._conn.execute(sql).fetchall()
        return [_row_to_prediction(r) for r in rows]

    def recent_predictions(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [_row_to_prediction(r) for r in rows]

    # -------------------------------------------------------- mémoire d'erreurs
    def add_error(self, created_at: float, target: float, sim: Optional[float],
                  features: List[float]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO error_memory (created_at, target, sim, features_json) VALUES (?, ?, ?, ?)",
                (float(created_at), float(target), sim, json.dumps(list(features))))
            self._conn.commit()

    def recent_errors(self, limit: int = 300, max_age_s: Optional[float] = None) -> List[Dict[str, Any]]:
        sql = "SELECT created_at, target, features_json FROM error_memory ORDER BY id DESC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(sql, (int(limit),)).fetchall()
        out = []
        now = time.time()
        for r in rows:
            if max_age_s is not None and (now - r["created_at"]) > max_age_s:
                continue
            out.append({
                "created_at": r["created_at"],
                "target": r["target"],
                "features": json.loads(r["features_json"] or "[]"),
            })
        return list(reversed(out))  # ordre chronologique

    def count_errors(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) AS c FROM error_memory").fetchone()["c"])

    # ------------------------------------------------------------------ journal
    def log(self, kind: str, message: str, created_at: Optional[float] = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO learning_log (created_at, kind, message) VALUES (?, ?, ?)",
                (float(created_at or time.time()), kind, message))
            self._conn.commit()

    def recent_log(self, limit: int = 40) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT created_at, kind, message FROM learning_log ORDER BY id DESC LIMIT ?",
                (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    # -------------------------------------------------------------------- méta
    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: Any) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
