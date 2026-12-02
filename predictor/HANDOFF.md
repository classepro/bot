# HANDOFF — Prédicteur de manches « crash » (V13 HTML → V14 Python)

Document de passation complet destiné à un agent qui doit **exécuter le système en
local** ou le **reconstruire**. Tout ce qu'il faut savoir est ici : mécanisme de
récupération des coefficients, clés, architecture, algorithmes, commandes.

---

## 1. Contexte

- **V13** (source) : `predictor-pro-v13-1-collecte-renforcee.html` — un seul fichier
  HTML/JS qui tourne dans le navigateur. Il interroge une passerelle de jeu de type
  *crash* (Lucky Jet), collecte les **coefficients finaux** de chaque manche, génère
  une prédiction (cible de cash-out), la vérifie sur 3 manches (« Round 1/3 → 3/3 »),
  et ajuste 5 paramètres via une heuristique `aiLearn` (pas fixe de 0.05).
  Données dans `localStorage`. **Firebase est chargé mais jamais utilisé** (vestige :
  aucun appel `.collection()` / `.set()`) → rien à migrer de ce côté.
- **V14** (cible, déjà implémentée dans ce dépôt) : réécriture Python complète avec
  apprentissage automatique en ligne (voir section 4).

## 2. Récupération des coefficients — spécification technique exacte

C'est le cœur du système. La V13 et la V14 Python l'implémentent identiquement.

### 2.1 Requête

```
GET {CRASH_STATE_URL}
```
- URL : passerelle d'état du jeu (voir `credentials.py`, clé `CRASH_STATE_URL`,
  se termine par `/state`).
- En-têtes **obligatoires** :
  - `customer-id: {CRASH_CUSTOMER_ID}`
  - `session-id: {CRASH_SESSION_ID}`  ← jeton de session sensible
  - `accept: application/json`
- Côté navigateur la V13 ajoute `mode: cors` + `credentials: include` (inutiles en
  Python/`requests` : pas de CORS côté serveur).
- **Cadencement** : une requête toutes les **1,5 s** (`PREDICTOR_POLL_INTERVAL`),
  en *single-flight* : la requête suivante n'est planifiée qu'à la fin de la
  précédente (aucune superposition). Backoff progressif en cas d'erreurs
  (`poll × min(8, 1+erreurs/2)`).

### 2.2 Réponse — champs utilisés

| Champ JSON | Usage |
|---|---|
| `stopCoefficients` | Tableau ; on prend **`[0]`** = coefficient **final** de la dernière manche terminée. Le champ `currentCoefficients` (coefficient en vol) est **ignoré volontairement**. |
| `roundConfig.id` | Identifiant stable de la manche → **clé de déduplication prioritaire**. |
| `stateChangedAt` (ou `currentTime` en repli) | Horodatage serveur de la manche. |

### 2.3 Validation et déduplication (règles V13, conservées en V14)

1. `stopCoefficients[0]` absent/vide → ignorer le cycle (pas d'erreur).
2. `Number(coef)` doit être fini et **≥ 1** ; arrondi à **2 décimales** ; la valeur
   réelle est conservée telle quelle (notamment **1.00**).
3. Déduplication :
   - avec `roundConfig.id` : ignorer si cet id est déjà enregistré ;
   - **sans** id : même coefficient reçu dans une fenêtre de **7 s** = même
     observation probable → ignorer.
4. Chaque manche retenue est horodatée et persistée (SQLite en V14, `localStorage`
   en V13, max 5000 manches).

### 2.4 Erreurs

- HTTP **401/403** → session-id refusé ou **expiré** : alerte visible, il faut en
  fournir un nouveau (le jeton se régénère côté jeu).
- Autres erreurs HTTP / réseau → état « Erreur API », nouvelle tentative au cycle
  suivant avec backoff.

### 2.5 Implémentation Python existante

`collector.py` → `LiveCollector` fait déjà tout ça (session `requests`, en-têtes,
parsing, déduplication via `Store.add_round`, backoff, états d'erreur visibles dans
l'API `/api/state`). Si l'agent doit reconstruire un système équivalent, c'est la
référence à copier.

## 3. Clés — où les mettre (mode « en dur », hors git)

Le système charge les clés depuis **`predictor/credentials.py`** (fichier local,
**ignoré par git** — les clés ne sont jamais poussées sur GitHub) :

```python
# predictor/credentials.py  (créer ce fichier, jamais le committer)
CRASH_STATE_URL   = "<URL de la passerelle, se termine par /state>"
CRASH_CUSTOMER_ID = "<customer-id>"
CRASH_SESSION_ID  = "<session-id>"
```

- Les valeurs réelles sont fournies **dans la conversation de passation** (message
  de l'utilisateur) — ne pas les inventer.
- Gabarit : `credentials.example.py`.
- Priorité : variables d'environnement (`CRASH_STATE_URL`, etc.) > `credentials.py`
  > vide. Si `credentials.py` contient un `session_id`, le **mode `live` devient le
  mode par défaut** de `main.py`.
- ⚠️ Confidentialité : le document de passation et `credentials.py` donnent accès à
  la session de jeu de l'utilisateur. Ne pas partager, ne pas committer. Jeton à
  renouveler côté jeu s'il fuit.
- Firebase (V13) : **inutile** — chargement mort de la V13. Les clés Firebase
  figuraient dans le HTML d'origine ; à ignorer pour le système Python.

## 4. Système V14 Python — architecture et algorithmes

```
predictor/
├── main.py          # CLI : python main.py [--simulate|--live] [--port N] [--db PATH] [--abstain]
├── app.py           # FastAPI : tableau de bord + API JSON (aucun secret exposé)
├── config.py        # Config.from_env() : credentials.py > env > .env > défauts
├── credentials.py   # (local, hors git) clés en dur — voir section 3
├── engine.py        # moteur : vérification, apprentissage, τ, dérive, stats, snapshot
├── model.py         # OnlineLogit + Calibrator isotonique + scaler Welford
├── memory.py        # mémoire d'erreurs (veto/pénalité par distance standardisée)
├── features.py      # 20 caractéristiques (historique × cible)
├── storage.py       # SQLite : rounds, predictions, error_memory, learning_log, meta
├── collector.py     # SimulatedCollector (démo) + LiveCollector (API /state)
├── backtest.py      # backtest walk-forward honnête
└── static/          # tableau de bord FR (index.html, style.css, app.js)
```

### 4.1 Semantics de prédiction (compatibles V13)

- Une cible = un coefficient de cash-out T (grille 1.20x → 3.00x par pas de 0.10).
- Validation sur **3 manches** : succès si une manche ≥ T au round 1, 2 ou 3 ;
  échec si aucune des 3.
- **Une seule prédiction active à la fois** (contrairement à la V13) → les manches
  de vérification ne sont jamais partagées → statistiques **indépendantes par
  construction** (plus de « chevauchement »).

### 4.2 Les 7 mécanismes d'apprentissage (« apprendre de ses erreurs vite »)

1. **Mise à jour par échantillon** : chaque prédiction terminée met à jour le modèle
   immédiatement (1 échantillon, pas de batch).
2. **Pas adaptatif** (`OnlineLogit`) : η de base 0.05 ; après une *erreur franche*
   (|y − p| > 0.5) η ×1.5 (plafond 0.30) ; après une réussite η ×0.92 (plancher
   0.004). Régularisation L2 = 2e-4.
3. **Mémoire d'erreurs** (`memory.py`) : chaque échec stocké (20 caractéristiques
   standardisées + cible, 3 h, max 300). Candidate : distance euclidienne aux
   échecs de **même zone de cible** (±0.20x) → distance ≤ 0.75 = **veto** ;
   ≤ 2.0 = probabilité **×0.85**.
4. **Seuil τ adaptatif** : probabilité minimale pour recommander. +0.02 par erreur,
   −0.005 par réussite, bornes [0.60 ; 0.97]. Si la meilleure cible < τ →
   **abstention** (journalisée).
5. **Calibration isotonique** (scikit-learn `IsotonicRegression`) : recalée tous les
   5 résultats après 120 échantillons (tampon 2000) → probabilités annoncées
   honnêtes. ECE + Brier affichés.
6. **Dérive + replay** : fenêtre glissante de 60 prédictions ; si fiabilité <
   référence empirique − 8 pts → reset du modèle + réentraînement batch (6 époques)
   sur les 2000 dernières observations étiquetées, τ +0.01, cooldown 120 s.
7. **Rétraction (shrinkage)** : probabilité annoncée = w·P(modèle calibré) +
   (1−w)·référence empirique, avec w = min(1, apprentissages/500) → pas de fausse
   confiance au démarrage.

### 4.3 Caractéristiques (20, `features.py`)

log(cible), cible, cible/moyenne50, cible/p75, moyenne50, std50, moyenne10, cv10
(10 dernières), dernier, p25, p50, p75, p90, part ≥1.5 (10), part ≥2.0 (10),
série sous 1.5 (plafond 20), log1p(manches depuis ≥2.0, plafond 40), part de
cibles ≥ T dans les 20 dernières, ratio EMA5/EMA20, log(moyenne50).
Normalisation : moyenne/variance glissantes (Welford), figées par échantillon.

### 4.4 Formules

```
P(3 manches) = p                       # modèle calibré (ou blend shrinkage)
q = 1 − (1 − p)^(1/3)                  # P(manche simple ≥ cible)
EV/mise = (T − 1)·q − (1 − q)          # espérance par unité misée
référence empirique : q̂ = fréquence(des manches ≥ T dans les 200 dernières)
                      p̂_emp = 1 − (1 − q̂)³
confiance = 100·(0.60·p + 0.25·min(1, manches/200) + 0.15·max(0, 1 − 4·ECE))
borne basse Wilson 95 % sur le taux de validation (formule standard).
```

Sélection : cible maximisant l'EV (avec veto/pénalité mémoire d'erreurs). Option
`--abstain` : ne recommander que si EV ≥ 0.

### 4.5 Base SQLite (`data/predictor.db`, gitignoré)

`rounds` (manches dédupliquées par round_id), `predictions` (cible, probabilités,
EV, statut, rounds observés, caractéristiques JSON), `error_memory` (échecs +
caractéristiques), `learning_log` (journal FR horodaté), `meta` (τ, dérivées).
Reprise à froid : les manches et prédictions terminées sont **réapprises** dans le
model au démarrage (apprentissage séquentiel), la mémoire d'erreurs est restaurée.

### 4.6 API

| Route | Description |
|---|---|
| `GET /` | tableau de bord |
| `GET /api/state` | instantané complet (recommandation, stats, apprentissage, journal, historique, dérive, mémoire) |
| `POST /api/collector/start` / `stop` | contrôle de la collecte à chaud |
| `GET /api/health` | son de vie |

### 4.7 Tableau de bord (FR)

Recommandation IA (cible, P, référence empirique, EV, confiance, badge Round k/3,
alerte EV négative), compteurs (validées/échouées/taux + Wilson), carte
« Modèle vs référence empirique » (verdict honnête), carte « Apprentissage en
continu » (τ, mémoire d'erreurs, modèle, dérive + les 4 mécanismes expliqués),
journal d'apprentissage, suivi statistique (échantillon indépendant, du jour,
manches, erreur de calibration), validation par round (barres), table de
calibration par bins, derniers coefficients, historique, avertissement final.

## 5. Exécution locale — étapes pour l'agent

```bash
# 1. Récupérer le dépôt, branche arena/33ac452d-bot
git clone https://github.com/classepro/bot.git && cd bot
git checkout arena/33ac452d-bot
cd predictor

# 2. Environnement
python3 -m venv .venv && source .venv/bin/activate    # Windows : .venv\Scripts\activate
pip install -r requirements.txt

# 3. Clés (en dur, hors git) — valeurs fournies dans la conversation
cp credentials.example.py credentials.py
# → éditer credentials.py avec CRASH_STATE_URL / CRASH_CUSTOMER_ID / CRASH_SESSION_ID

# 4. Vérifier que tout fonctionne (backtest synthétique, ~15 s)
python backtest.py --rounds 5000 --seed 7

# 5. Démonstration sans connexion (données synthétiques)
python main.py --simulate        # → http://localhost:8000

# 6. Réel (collecte depuis la passerelle)
python main.py --live            # mode live automatique si credentials.py renseigné
```

### Critères d'acceptation

- `GET /api/health` → `{"ok": true}` ; `/api/state` → `collector.state = "ok"`
  et `rounds.total` qui augmente (~toutes les quelques secondes en jeu actif).
- Une prédiction apparaît après `PREDICTOR_MIN_HISTORY` (30) manches ; elle se
  résout en ≤ 3 rounds ; le journal d'apprentissage enregistre chaque résultat.
- Après un échec : τ augmente, un élément « ❌ Erreur apprise immédiatement »
  apparaît au journal, la mémoire d'erreurs augmente.
- Redémarrage : reprise de l'historique (♻️ dans le journal), aucune Manche
  dupliquée.
- `python backtest.py` termine sans erreur et imprime le rapport.

## 6. Limites honnêtes (à transmettre telles quelles)

- Les manches proviennent d'un **RNG** : elles sont statistiquement **indépendantes**.
  Aucun modèle ne prédit leur suite. Le backtest le montre : écart modèle ↔
  référence empirique ≈ bruit (quelques points), ECE faible, EV ≈ −(marge maison).
- Un taux de validation de 85–95 % reflète des **cibles faciles** (≥ 1.3x en
  3 manches), pas une capacité de prédiction.
- L'espérance mathématique reste **négative** sur la durée (avantage maison).
  Option `--abstain` pour n'afficher que les cibles à EV positive (rare sur des
  données indépendantes — c'est le résultat honnête attendu).
- Jeton de session : le renouveler côté jeu quand il expire (401/403). Ne jamais
  committer `credentials.py`, ni le HTML V13 d'origine (jeton + clés Firebase en
  clair). Considérer les clés V13 comme compromises si le fichier a circulé.
- Usage : outil d'analyse/pédagogie sur les probabilités — pas une promesse de gain.
