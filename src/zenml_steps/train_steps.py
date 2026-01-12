import subprocess
from typing import Optional
from zenml import step



@step
def train_random_forest_regressor(
    exp_name: str = "zenml_rf_baseline",
    n_estimators: int = 300,
    max_depth: int = 20,
    n_splits: int = 5,
) -> Optional[str]:
    """Lance l'entraînement RandomForestRegressor en appelant src/train_rf_cv.py.

    Les métriques (CV RMSE/MAE/R2) et artefacts sont loggés dans MLflow.
    Ce step renvoie le nom du run (exp_name).
    """
    cmd = [
        "python",
        "-m",
        "src.train_rf_cv",
        "--exp-name",
        exp_name,
        "--n-estimators",
        str(n_estimators),
        "--max-depth",
        str(max_depth),
        "--n-splits",
        str(n_splits),
    ]

    print(f"[train_random_forest_regressor] Commande : {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        print("[train_random_forest_regressor] Entraînement RF terminé avec une ERREUR.")
    else:
        print("[train_random_forest_regressor] Entraînement RF terminé avec SUCCÈS.")

    return exp_name
