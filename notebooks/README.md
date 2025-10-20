Notebook d'exploration et de statistiques

Prérequis
- Python 3.11 recommandé
- Installer les dépendances:
  - `pip install -r requirements.txt -r requirements-dev.txt`

Lancer le notebook
- `jupyter lab` (ou `jupyter notebook`)
- Ouvrir `notebooks/exploration.ipynb`

Optionnel: se connecter à PostgreSQL
- Exporter `DATABASE_URL` si nécessaire (par défaut `postgresql+psycopg2://app:app@localhost:5432/fraud`).
- Le notebook tentera de lire les dernières prédictions stockées (si la base est accessible).

