from typing import Optional
from zenml import step



@step
def summarize_rf_experiment(exp_name: Optional[str] = None) -> None:
    """Étape de résumé simple pour RandomForest regression.

    L'analyse détaillée (RMSE/MAE/R2 + artefacts) se fait dans MLflow.
    """
    print("[summarize_rf_experiment] Résumé du run RandomForestRegressor.")
    if exp_name:
        print(f"  - Nom du run MLflow : {exp_name}")
    print("  - Ouvrez l'UI MLflow (http://localhost:5000) pour comparer les runs.")
