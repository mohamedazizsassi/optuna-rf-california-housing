
# optuna-rf-california-housing (MLflow + Optuna)

Projet MLOps avec :

- **MLflow + AWS S3** pour le tracking d'expériences et des artefacts
- **Scripts Python** pour :
  - un entraînement **baseline** Random Forest Regressor + cross-validation (`src/train_rf_cv.py`)
  - une petite **grille d’expériences** (`scripts/run_grid.*`)
  - une **optimisation d’hyperparamètres avec Optuna** (`src/optuna_rf.py`, `scripts/run_optuna.*`)

Le dataset utilisé est celui de scikit-learn : `fetch_california_housing()`.

---

## 1. Démarrer l'infrastructure (MLflow + AWS S3)

Puis lancer l’infrastructure Docker :

```bash
docker compose up -d
```

Services principaux :

* **MLflow UI** : [http://localhost:5000](http://localhost:5000)
* (Éventuellement) **ZenML Server** : [http://localhost:8080](http://localhost:8080) (non utilisé dans ce TP)

Les artefacts MLflow (modèles, fichiers, métriques, etc.) sont stockés dans un bucket **AWS S3**
(configuré dans `docker-compose.yml`).

---

## 2. Environnement Python local

Toutes les commandes d’entraînement (baseline, grille, Optuna) s’exécutent dans
votre **environnement Python local** (venv).

Création de l’environnement :

```bash
python3 -m venv .venv
source .venv/bin/activate          # Adapter sous Windows
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Le fichier `requirements.txt` inclut notamment :

* `mlflow`
* `dvc[s3]`
* `optuna`

---

## 3. Dataset (California Housing)

Le projet utilise le dataset intégré scikit-learn :

```python
from sklearn.datasets import fetch_california_housing
housing = fetch_california_housing()
print(housing.data.shape, housing.target.shape)
print(housing.feature_names[0:6])
```

Il est téléchargé automatiquement par scikit-learn au premier lancement.

## 4. Configuration MLflow

Avant de lancer les scripts, assurez-vous que `MLFLOW_TRACKING_URI`
pointe vers l’instance locale (dans Docker) :

### Linux / macOS / Git Bash

```bash
export MLFLOW_TRACKING_URI="http://localhost:5000"
```

### PowerShell

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
```

### CMD

```bat
set MLFLOW_TRACKING_URI=http://localhost:5000
```

Les runs seront visibles dans l’UI MLflow et les artefacts seront stockés sur **AWS S3**.

---

## 5. Entraînement baseline (`src/train_rf_cv.py`)

Script principal d'entraînement RandomForestRegressor avec validation croisée (KFold).

Exemple de commande :

```bash
python -m src.train_rf_cv --n-estimators 300 --max-depth 20 --exp-name rf_baseline
```

Ce script :

* charge `fetch_california_housing()`
* entraîne un `RandomForestRegressor`
* loggue dans MLflow :
  * les hyperparamètres (n_estimators, max_depth, ...)
  * les métriques par fold (`cv/rmse`, `cv/mae`, `cv/r2`) + moyennes
  * le modèle en artefact MLflow

---

## 6. Grille d’expériences (scripts `run_grid.*`)

Pour rappeler l’approche « grille » (TP4), le dépôt fournit des scripts :

* `scripts/run_grid.sh` (Linux / macOS / Git Bash)
* `scripts/run_grid.ps1` (PowerShell)
* `scripts/run_grid.cmd` (CMD)

Ils lancent plusieurs runs avec des variations d’hyperparamètres simples (par ex. `n_estimators`, `max_depth`).

Exemples de lancement :

```bash
# Linux / macOS
bash scripts/run_grid.sh

# PowerShell
.\scripts\run_grid.ps1

# CMD
scripts\run_grid.cmd
```

Dans l’UI MLflow, vous verrez plusieurs runs correspondant à la grille RF.

---

## 7. Optimisation des hyperparamètres avec Optuna

Le script :

* `src/optuna_rf.py`

Il définit une étude Optuna qui :

* choisit des hyperparamètres (par ex. `n_estimators`, `max_depth`, ...)
* lance une CV pour chaque **trial**
* loggue chaque trial dans MLflow (un run MLflow par trial)
* renvoie une métrique à **minimiser** : `cv/mean_rmse`

### Scripts de lancement

Suivant votre OS, utilisez :

```bash
# Linux / macOS
bash scripts/run_optuna.sh

# PowerShell
.\scripts\run_optuna.ps1

# CMD
scripts\run_optuna.cmd
```

Les paramètres par défaut (dans les scripts) :

* `--n-trials 5` (5 essais)
* `--exp-prefix optuna_rf` (préfixe dans les noms de runs)

En fin d’étude, le script affiche :

* la meilleure valeur de la métrique (RMSE minimal)
* les meilleurs hyperparamètres trouvés par Optuna

---

## 8. Analyse dans MLflow

Dans l’UI MLflow ([http://localhost:5000](http://localhost:5000)), vous pouvez :

1. **Filtrer** les runs :

  * par expérience (baseline / grille / Optuna selon vos `--exp-name`)
   * par tag (`optuna_study`, etc.)
2. **Comparer** :

   * les runs issus de la **grille** (`run_grid`)
   * les runs issus d’**Optuna** (`run_optuna`)
3. Observer :

  * l’impact de `n_estimators`, `max_depth`, etc. sur `cv/mean_rmse`
   * les compromis performance / temps d’entraînement

---

## 9. (Optionnel) ZenML / ZenML Server

Le dépôt contient encore :

* des fichiers de configuration ZenML (`src/zenml_steps/`, `src/zenml_pipelines/`, etc.)
* un conteneur **ZenML Server** dans `docker-compose.yml`

Ils proviennent du TP5 (pipelines ZenML + MLflow + S3).

> Pour ce TP6 (**Optuna**), vous n’avez pas besoin de :
>
> * vous connecter à ZenML Server
> * gérer les stacks ZenML
> * lancer des pipelines ZenML

Toute l’activité se fait via :

* `src/train_rf_cv.py`
* `run_grid.*`
* `src/optuna_rf.py`
* MLflow + S3

---

## 10. (Annexe) Configuration initiale côté ZenML Server

> Cette section est **réservée à l’admin**.

1. Créer 2 buckets AWS S3 :

* `mlflow-artifacts`
* `zenml-artifacts`

2. Entrer dans le conteneur ZenML Server :

```bash
docker exec -it zenml-server bash
```

3. Configurer MLflow comme tracker :

```bash
zenml experiment-tracker register mlflow_tracker \
    --flavor=mlflow \
    --tracking_uri=http://mlflow:5000 \
    --tracking_token="dummy-token"
```

4. Créer le secret AWS :

```bash
zenml secret create aws_s3_secret \
    --aws_access_key_id="$AWS_ACCESS_KEY_ID" \
    --aws_secret_access_key="$AWS_SECRET_ACCESS_KEY" \
    --aws_session_token="$AWS_SESSION_TOKEN"
```

5. Artifact store S3 :

```bash
zenml artifact-store register s3_artifacts \
    --flavor=s3 \
    --path='s3://VOTRE_BUCKET/zenml-artifacts' \
    --authentication_secret=aws_s3_secret
```

6. Orchestrateur local :

```bash
zenml orchestrator register local_orch --flavor=local
```

7. Stack complète :

```bash
zenml stack register mlflow_stack \
    -o local_orch -a s3_artifacts -e mlflow_tracker
```

8. Définir la stack par défaut :

```bash
zenml stack set mlflow_stack
```