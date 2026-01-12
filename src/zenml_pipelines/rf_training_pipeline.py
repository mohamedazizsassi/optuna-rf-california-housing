from zenml import pipeline

from src.zenml_steps.data_steps import prepare_california_housing_dataset
from src.zenml_steps.eval_steps import summarize_rf_experiment
from src.zenml_steps.train_steps import train_random_forest_regressor


@pipeline
def rf_training_pipeline(
    exp_name: str = "zenml_rf_baseline",
    n_estimators: int = 300,
    max_depth: int = 20,
    n_splits: int = 5,
):
    """Pipeline ZenML complet pour RandomForestRegressor (régression).

    Steps:
    1) Charger / vérifier le dataset California Housing.
    2) Entraîner RandomForestRegressor avec CV (logs MLflow).
    3) Afficher un résumé et pointer vers MLflow.
    """

    prepare_california_housing_dataset()
    exp = train_random_forest_regressor(
        exp_name=exp_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_splits=n_splits,
    )
    summarize_rf_experiment(exp)
