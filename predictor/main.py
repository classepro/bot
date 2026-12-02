#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Point d'entrée CLI du Predicteur Pro V14.

Exemples :
    python main.py --simulate                 # démo avec données synthétiques
    python main.py --live                     # collecte depuis la passerelle API (.env requis)
    python main.py --port 9000 --no-autostart # serveur sans démarrer la collecte
    python main.py --abstain                  # abstention si aucune cible à EV positive

Réglages disponibles dans `.env` (voir `.env.example`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn  # noqa: E402

from app import create_app  # noqa: E402
from config import Config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Predicteur Pro V14 — IA en ligne (Python)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--simulate", action="store_true", help="données synthétiques (démo)")
    group.add_argument("--live", action="store_true", help="collecte API crash (voir .env)")
    parser.add_argument("--host", default=None, help="interface d'écoute (défaut 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="port HTTP (défaut 8000)")
    parser.add_argument("--db", default=None, help="chemin SQLite (défaut data/predictor.db)")
    parser.add_argument("--no-autostart", action="store_true",
                        help="ne pas démarrer la collecte au lancement")
    parser.add_argument("--abstain", action="store_true",
                        help="s'abstenir de recommander si aucune cible n'a d'espérance positive")
    args = parser.parse_args()

    cfg = Config.from_env()
    if args.simulate:
        cfg.mode = "simulate"
    if args.live:
        cfg.mode = "live"
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    if args.db:
        cfg.db_path = args.db
    if args.abstain:
        cfg.abstain_on_negative_ev = True

    if cfg.mode == "live" and (not cfg.state_url or not cfg.session_id):
        print("⚠️  Mode live demandé mais CRASH_STATE_URL / CRASH_SESSION_ID manquants (.env).")
        print("    Repli automatique sur le mode simulate (démo).")
        cfg.mode = "simulate"

    app = create_app(cfg, autostart=not args.no_autostart)
    print(f"🤖 Predicteur Pro V14 — mode {cfg.mode} — http://{cfg.host}:{cfg.port}")
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="warning")


if __name__ == "__main__":
    main()
