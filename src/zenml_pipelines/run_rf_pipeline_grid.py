from .rf_training_pipeline import rf_training_pipeline


def main() -> None:
    """Lance plusieurs runs du pipeline RF via ZenML."""

    configs = [
        {"n_estimators": 300, "max_depth": 15, "n_splits": 5, "exp_name": "zenml_rf_ne300_md15"},
        {"n_estimators": 300, "max_depth": 25, "n_splits": 5, "exp_name": "zenml_rf_ne300_md25"},
        {"n_estimators": 800, "max_depth": 15, "n_splits": 5, "exp_name": "zenml_rf_ne800_md15"},
        {"n_estimators": 800, "max_depth": 25, "n_splits": 5, "exp_name": "zenml_rf_ne800_md25"},
    ]

    for cfg in configs:
        rf_training_pipeline(**cfg)


if __name__ == "__main__":
    main()
