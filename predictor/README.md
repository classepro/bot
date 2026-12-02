# 🤖 Predicteur Pro V14 — Python & apprentissage en ligne

Réécriture complète du prédicteur HTML V13 en **Python**, avec un véritable
apprentissage automatique : le système **apprend de ses erreurs dans un court
instant** et **évite de les répéter**, au lieu des simples ajustements
heuristiques (`aiLearn`, pas fixe de 0.05) de la V13.

> ⚠️ **Lecture honnête d'abord.** Les manches de jeux de type crash (Lucky Jet,
> Aviator…) sont produites par un générateur aléatoire : elles sont
> statistiquement **indépendantes** et **aucun algorithme ne peut les prédire
> durablement**. Le V13 affichait « 92 % de réussite » surtout parce que sa cible
> (≈ 1.6–1.7x) est naturellement atteinte dans ~9 manches sur 10. Cette V14 ne
> promet pas de gain : elle **mesure la réalité** (référence empirique,
> calibration, espérance mathématique, abstention) et apprend à ne pas répéter
> ses erreurs. L'espérance reste négative (avantage maison). Voir la section
> « Limites » plus bas.

---

## Ce qui change par rapport à la V13

| Sujet | V13 (HTML/JS) | V14 (Python) |
|---|---|---|
| Apprentissage | Heuristique `aiLearn` (±0.05 sur 5 paramètres) | Régression logistique **en ligne** + pas adaptatif renforcé après chaque erreur |
| Erreurs passées | Oubliées (seuls des paramètres bougent) | **Mémoire d'erreurs** : veto/pénalisation immédiate des situations proches d'un échec |
| Probabilités annoncées | Formule théorique `P(3r)` non vérifiée | **Calibration isotonique incrémentale** (scikit-learn) + ECE/Brier affichés |
| Statistiques | Prédictions **chevauchantes** (même manche comptée plusieurs fois) | Une seule prédiction active → **échantillon indépendant par construction** |
| Dérive du marché | Non détectée | **Détection de dérive** + réentraînement sur un tampon de rejouabilité |
| Stockage | localStorage (navigateur, perdu au cache) | **SQLite** serveur : survit aux redémarrages, rejouable en backtest |
| Honnêteté | Aucun point de comparaison | **Référence empirique**, **espérance mathématique**, **abstention** (τ adaptatif), verdict « signal détecté ? » |
| Secrets | session-id + clés **codés en dur** dans le HTML | Variables d'environnement / `.env` (ignoré par git) |

## Architecture

```
predictor/
├── main.py          # point d'entrée CLI (python main.py --simulate | --live)
├── app.py           # serveur FastAPI (tableau de bord + API JSON)
├── config.py        # configuration (env / .env — aucun secret dans le code)
├── engine.py        # moteur : vérification, apprentissage, τ, dérive, stats
├── model.py         # OnlineLogit (pas adaptatif) + Calibrator isotonique + scaler Welford
├── memory.py        # mémoire d'erreurs (veto / pénalisation par distance)
├── features.py      # 20 caractéristiques (historique × cible)
├── storage.py       # persistance SQLite (manches, prédictions, erreurs, journal)
├── collector.py     # SimulatedCollector (démo) + LiveCollector (API /state)
├── backtest.py      # backtest walk-forward honnête
└── static/          # tableau de bord (index.html, style.css, app.js)
```

### Comment l'IA « apprend de ses erreurs dans un court instant »

1. **Mise à jour par échantillon** — chaque prédiction terminée (validée ou
   échouée) met immédiatement à jour le modèle (`partial`-style, un seul
   échantillon), sans batch ni réentraînement global.
2. **Pas adaptatif** — après une *erreur franche* (probabilité annoncée très
   éloignée du résultat), le pas d'apprentissage η est multiplié (×1.5, plafonné) :
   le modèle « corrige fort ». Après une réussite, η décroît (stabilisation).
3. **Mémoire d'erreurs** — chaque échec est stocké (vecteur de caractéristiques
   + cible). Avant toute nouvelle recommandation, la situation courante est
   comparée aux échecs **de la même zone de cible** (±0.20x) dans l'espace
   standardisé : distance ≤ 0.75 → **veto** (la cible est refusée) ;
   distance ≤ 2.0 → probabilité **pénalisée** (×0.85). Effet : dès la manche
   suivante, l'IA ne rejoue pas la même erreur.
4. **Seuil τ adaptatif** — τ (probabilité minimale pour recommander) monte de
   +0.02 après chaque erreur et redescend de −0.005 après chaque réussite.
   Quand τ dépasse la meilleure cible disponible → **abstention** affichée.
5. **Calibration isotonique** (scikit-learn) — recalée tous les 5 résultats :
   les pourcentages annoncés restent honnêtes même si le contexte change.
6. **Détection de dérive + replay** — si la fiabilité glissante (60
   prédictions) passe sous la référence empirique de 8 points, le modèle est
   réinitialisé et réentraîné (6 époques) sur les 2 000 dernières observations.
7. **Rétraction vers la référence** — quand le modèle est jeune (< 500
   apprentissages), sa probabilité est mélangée avec la fréquence empirique des
   cibles : pas de fausse confiance au démarrage.

### Sélection de la cible

Une grille de 19 cibles (1.20x → 3.00x) est évaluée à chaque manche :
probabilité calibrée P(atteinte en ≤ 3 manches), probabilité brute du modèle,
référence empirique, et **espérance mathématique** par unité misée :

```
q = 1 − (1 − P)^(1/3)          # probabilité d'atteindre la cible en une manche
EV = (T − 1)·q − (1 − q)       # gain net attendu par mise
```

La cible recommandée est celle qui maximise l'EV (avec veto/pénalisation de la
mémoire d'erreurs). Sur des manches réellement indépendantes, l'EV reste ≈ −3 %
(l'avantage maison) : le tableau de bord l'affiche alors en avertissement, et
l'option `--abstain` permet de ne recommander que les cibles à EV positive.

## Installation & lancement

```bash
cd predictor
python3 -m venv .venv && source .venv/bin/activate   # optionnel mais recommandé
pip install -r requirements.txt

# Démo avec des manches synthétiques (aucune connexion nécessaire) :
python main.py --simulate
```

### Mode live — clés en dur (utilisateur unique, hors git)

```bash
cp credentials.example.py credentials.py   # puis coller vos 3 valeurs dedans
python main.py --live                      # mode live automatique si credentials.py est renseigné
```

`credentials.py` est **ignoré par git** : les clés ne quittent jamais la machine.
Les variables d'environnement (`CRASH_STATE_URL`, `CRASH_CUSTOMER_ID`,
`CRASH_SESSION_ID`, voir `.env.example`) restent disponibles et ont la priorité.

📄 **`HANDOFF.md`** : document de passation complet (spécification de la
récupération des coefficients, architecture, algorithmes, étapes locales,
critères d'acceptation) destiné à un autre agent.

Le tableau de bord est servi sur `http://localhost:8000` (polling 1,5 s).
Boutons **Démarrer / Arrêter** pour contrôler la collecte à chaud.

### Backtest honnête

```bash
python backtest.py --rounds 5000 --seed 7        # données synthétiques
python backtest.py --from-db data/predictor.db   # rejoue les manches collectées
```

Le backtest est *walk-forward* : chaque manche est prédite **puis** apprise,
dans l'ordre — aucune fuite du futur. Le rapport compare le modèle à la
référence empirique, la calibration (ECE/Brier), les vetos et les dérivées.

### API

| Route | Description |
|---|---|
| `GET /api/state` | instantané complet (recommandation, stats, apprentissage, journal, historique) |
| `POST /api/collector/start` · `stop` | contrôle de la collecte |
| `GET /api/health` | son de vie |

Aucun secret n'est exposé par l'API.

## Limites (à lire absolument)

- **Indépendance des manches** : le backtest le montre systématiquement —
  l'écart entre le modèle et la référence empirique reste dans le bruit. Un
  taux de validation de 85–92 % ne veut **pas** dire que l'IA prédit : cela
  veut dire que les cibles ~1.3–1.7x sont souvent atteintes en 3 manches.
- **Espérance négative** : sur un jeu à marge maison, EV ≈ −(marge) par mise.
  Aucune stratégie de mise (martingale, zones, seuils) ne rend l'espérance
  positive sur la durée.
- **Le vrai progrès du V14** : la transparence. Calibration mesurée, référence
  empirique, abstention, mémoire d'erreurs — et des statistiques non truquées
  (plus de chevauchement de manches entre prédictions).
- **Jeton de session** : la V13 embarquait un `session-id` et des clés Firebase
  **en clair** dans le HTML. Considerez-les compromise : renouvelez le
  session-id et régénérez les clés. En V14, les clés vivent dans `credentials.py`
  ou `.env` (tous deux ignorés par git).
- Utilisation responsable : outillez-vous pour comprendre les probabilités, pas
  pour « battre » un RNG. Ne misez jamais plus que ce que vous pouvez perdre.
