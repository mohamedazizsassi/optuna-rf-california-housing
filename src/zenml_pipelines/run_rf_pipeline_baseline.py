from .rf_training_pipeline import rf_training_pipeline


def main() -> None:
    """Lance un run baseline du pipeline RF via ZenML."""
    rf_training_pipeline(
        exp_name="zenml_rf_baseline",
        n_estimators=300,
        max_depth=20,
        n_splits=5,
    )


if __name__ == "__main__":
    main()
