# -*- coding: utf-8 -*-
"""
Application web (FastAPI) : tableau de bord + API JSON.

Routes :
  GET  /                     tableau de bord (statique)
  GET  /api/state            instantané complet de l'état (polling 1,5 s côté UI)
  POST /api/collector/start  démarre la collecte
  POST /api/collector/stop   arrête la collecte
  GET  /api/health           son de vie

Aucun secret n'est exposé par l'API : seul `config_public` est renvoyé.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from collector import LiveCollector, SimulatedCollector
from config import BASE_DIR, Config
from engine import Engine
from storage import Store

STATIC_DIR = BASE_DIR / "static"


def create_app(cfg: Optional[Config] = None, autostart: bool = True) -> FastAPI:
    cfg = cfg or Config.from_env()

    if cfg.mode not in ("simulate", "live"):
        cfg.mode = "simulate"
    if cfg.mode == "live" and (not cfg.state_url or not cfg.session_id):
        cfg.mode = "simulate"  # repli explicite plutôt qu'un échec silencieux

    store = Store(cfg.db_path)
    engine = Engine(cfg, store)
    collector = LiveCollector(engine, cfg) if cfg.mode == "live" else SimulatedCollector(engine, cfg)
    engine.collector = collector
    if autostart:
        collector.start()

    app = FastAPI(title="Predicteur Pro V14", version="14.0.0", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/state")
    def state():
        return engine.snapshot()

    @app.post("/api/collector/start")
    def collector_start():
        collector.start()
        return {"ok": True, "collector": collector.status()}

    @app.post("/api/collector/stop")
    def collector_stop():
        collector.stop()
        return {"ok": True, "collector": collector.status()}

    @app.get("/api/health")
    def health():
        return {"ok": True, "mode": cfg.mode}

    @app.on_event("shutdown")
    def _shutdown():
        collector.stop()
        store.close()

    app.state.engine = engine
    app.state.collector = collector
    return app
