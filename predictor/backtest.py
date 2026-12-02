#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backtest honnête (walk-forward).

Rejoue des manches dans un moteur NEUF (aucune fuite du futur : chaque manche
est prédite puis apprise dans l'ordre chronologique) et affiche le rapport :
fiabilité du modèle vs référence empirique, calibration, Brier, dérive, veto.

Exemples :
    python backtest.py --rounds 5000 --seed 7
    python backtest.py --from-db data/predictor.db      # rejoue les manches collectées
"""
from __future__ import annotations

import argparse
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config          # noqa: E402
from engine import Engine          # noqa: E402
from storage import Store          # noqa: E402


def generate_rounds(n: int, seed: int, edge: float):
    rng = random.Random(seed)
    for i in range(n):
        u = max(rng.random(), 1e-9)
        yield round(max(1.0, min((1.0 - edge) / u, 500.0)), 2), f"BT-{i:06d}"


def run(rounds, cfg: Config, db_path: str):
    store = Store(db_path)
    engine = Engine(cfg, store)
    processed = 0
    for coefficient, round_id in rounds:
        engine.on_round(coefficient, round_id=round_id, source="backtest")
        processed += 1
    snap = engine.snapshot()
    store.close()
    return processed, snap


def fmt_pct(x):
    return "—" if x is None else f"{x * 100:.1f} %"


def report(processed: int, snap: dict) -> None:
    st = snap["stats"]
    cal = st["calibration"]
    sig = st["signal"]
    lrn = snap["learning"]
    mem = lrn["memory"]
    print("=" * 72)
    print("RAPPORT DE BACKTEST (walk-forward, apprentissage en ligne)")
    print("=" * 72)
    print(f"Manches rejouées            : {processed}")
    print(f"Prédictions terminées       : {st['completed']}  "
          f"(validées {st['success']} · échouées {st['failed']})")
    print(f"Taux de validation          : {fmt_pct(st['rate'])}  "
          f"(borne basse Wilson 95 % : {fmt_pct(st['wilson'])})")
    print(f"Seuil τ final               : {lrn['tau']:.3f}  "
          f"(init {lrn['tau_bounds'][0]:.2f} → bornes {lrn['tau_bounds']})")
    print(f"Échantillons du modèle      : {lrn['model']['samples']}  · "
          f"η courant {lrn['model']['eta']}  · calibration active : "
          f"{'oui' if lrn['model']['calibration_active'] else 'non'}")
    print(f"Erreur de calibration (ECE) : "
          f"{'—' if cal['ece'] is None else format(cal['ece'] * 100, '.1f') + ' / 100'}  · "
          f"Brier : {'—' if cal['brier'] is None else format(cal['brier'] * 100, '.2f') + ' / 100'}")
    print(f"P moyenne annoncée          : {fmt_pct(cal['mean_announced'])}  · "
          f"réussite observée : {fmt_pct(cal['mean_observed'])}")
    if sig:
        print(f"Référence empirique         : {fmt_pct(sig['baseline_prob'])}  · "
              f"observé : {fmt_pct(sig['observed'])}  · écart : {sig['gap_pp']:+.1f} pts")
        print(f"Verdict                     : {sig['verdict']}")
    else:
        print("Référence empirique         : échantillon insuffisant (< 30 prédictions)")
    print(f"Mémoire d'erreurs           : {mem['stored']} échecs stockés · "
          f"{mem['vetoes']} vetos · {mem['penalties']} pénalisations")
    print(f"Événements de dérive        : {lrn['drift']['events']}")
    print("-" * 72)
    print("Lecture honnête : si l'écart avec la référence empirique reste faible,")
    print("les manches se comportent comme des événements indépendants — aucun")
    print("modèle ne peut les prédire. Le backtest mesure exactement cela.")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest walk-forward du Predicteur V14")
    parser.add_argument("--rounds", type=int, default=3000, help="nombre de manches simulées")
    parser.add_argument("--seed", type=int, default=7, help="graine aléatoire")
    parser.add_argument("--edge", type=float, default=0.03, help="marge maison simulée")
    parser.add_argument("--from-db", default=None, help="rejoue les manches d'une base existante")
    args = parser.parse_args()

    cfg = Config()
    cfg.min_history = 30

    if args.from_db:
        src = Store(args.from_db)
        rounds = ((c, f"DB-{i}") for i, c in enumerate(src.iter_rounds_asc()))
        src.close()
    else:
        rounds = generate_rounds(args.rounds, args.seed, args.edge)

    with tempfile.TemporaryDirectory() as tmp:
        processed, snap = run(rounds, cfg, str(Path(tmp) / "backtest.db"))
    report(processed, snap)


if __name__ == "__main__":
    main()
