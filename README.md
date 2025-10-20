**Fraud Detection Pipeline**

Real‑time fraud detection demo: a FastAPI service receives a transaction, returns a prediction immediately via a Scikit‑learn model, and stores the result in PostgreSQL. Everything runs in Docker.

**Highlights**
- Real‑time scoring API (`/predict`) with FastAPI
- Scikit‑learn pipeline saved as an artifact and loaded by the API
- Results stored in PostgreSQL (request payload + score + label)
- One‑command Docker setup
- Optional: figures + metrics for a quick visual overview

**What’s Inside**
- `app/` FastAPI app, DB models, model loader
- `model/` training scripts (synthetic + optional ULB dataset)
- `scripts/` helpers to generate figures and update README
- `docker-compose.yml` API + Postgres
- `Dockerfile` builds the image and trains the synthetic model

**Run in Docker**
- Start: `docker compose up --build`
- API docs: `http://localhost:8000/docs`
- Health: `http://localhost:8000/health`

**Architecture Diagram**
```mermaid
flowchart LR
  subgraph Build_Train
    T1[train.py synthetic]
    T2[train_ulb.py ULB]
    A[Model artifacts: model.joblib, ulb_model.joblib]
    T1 --> A
    T2 --> A
  end

  subgraph Runtime
    C[Client / Producers]
    S[Streamer scripts/stream_ulb.py]
    API[FastAPI app/main.py]
    M[ModelService joblib pipeline]
    DB[PostgreSQL]

    C -->|POST /predict| API
    S -->|/predict or /predict/ulb| API
    API -->|load on startup| M
    M -->|score| API
    API -->|persist| DB
    API -->|PredictionOut| C
  end

  A -.-> M
  Compose[Docker Compose]
  Compose --- API
  Compose --- DB
```

**Showcase**
- Generate figures and inject metrics (Windows PowerShell):
  - `python -m pip install -r requirements.txt -r requirements-dev.txt`
  - `python scripts/generate_figures.py --synth --n 50000`
  - `python scripts/update_readme_metrics.py --readme README.md`
  - Or run: `./scripts/showcase_synth.ps1` (and `./scripts/showcase_all.ps1` if you also have the ULB dataset)
- Synthetic results (from this repo’s run):
  - ROC‑AUC: 0.648 | PR‑AUC: 0.169
  - Figures:
    - ![ROC (Synthetic)](reports/figures/synth/roc.png)
    - ![PR (Synthetic)](reports/figures/synth/pr.png)
    - ![Distributions](reports/figures/synth/dists_amount_trust.png)
    - ![Correlations](reports/figures/synth/corr_heatmap.png)
  - Note: synthetic metrics reflect the artificial data generator, not real‑world performance.

**Use The API**
- Visit `http://localhost:8000/docs` and try `POST /predict` interactively.
- The service persists each prediction in the `predictions` table.

**Local Development (no Docker)**
- Install: `python -m pip install -r requirements.txt`
- Start Postgres (or use `docker compose up db -d`) and set `DATABASE_URL`
- Train synthetic model: `python model/train.py`
- Run API: `uvicorn app.main:app --reload`

**Optional: Real Dataset (ULB Credit Card)**
- Download `creditcard.csv` (Kaggle: https://www.kaggle.com/mlg-ulb/creditcardfraud) and place it in `data/creditcard.csv`
- Train ULB model: `python model/train_ulb.py`
- Generate ULB figures (optional): `python scripts/generate_figures.py --ulb --ulb-path data/creditcard.csv`
- ULB endpoint: `POST /predict/ulb` (available after training `ulb_model.joblib`)

**Configuration**
- Key env vars (with defaults):
  - `THRESHOLD` (0.5): decision threshold for fraud
  - `MODEL_VERSION` (v1): version stamped on predictions
  - `DATABASE_URL`: Postgres connection string

**Tech Stack**
- FastAPI, Pydantic, SQLAlchemy
- Scikit‑learn, Pandas, NumPy
- PostgreSQL, Docker

**Why This Project**
- Show a complete path from training a model to serving real‑time predictions and storing results.
- Keep it simple, portable, and easy to extend (better features, models, auth, metrics, migrations).
- Placement: mettre `creditcard.csv` dans `data/creditcard.csv`.
- Entraîner le modèle dédié ULB:
  - Local: `python model/train_ulb.py` (utilise `ULB_DATA_PATH=data/creditcard.csv` par défaut)
  - Docker: `docker compose run --rm streamer python model/train_ulb.py`
  - Produit `model/artifacts/ulb_model.joblib` et `ulb_metrics.json`
- Pour Docker: rebuild après entraînement pour embarquer l'artefact (`docker compose build`), ou montez `./model/artifacts` dans le conteneur API.
- Servir et prédire:
  - L’API expose `/predict/ulb` pour ces features.
  - Ex. streaming local: `python scripts/stream_ulb.py --path data/creditcard.csv --api http://localhost:8000 --rate 25 --limit 10000`
- Via Docker (avec CSV monté):
  - Placer `data/creditcard.csv`
  - Construire/lancer: `docker compose up --build`
  - (Optionnel) Lancer un streamer: `docker compose run --rm streamer`
  - Note: l’image ne télécharge pas le dataset; vous devez le fournir.
