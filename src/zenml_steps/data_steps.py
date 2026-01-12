import subprocess
from pathlib import Path

from zenml import step


@step
def prepare_california_housing_dataset() -> None:
    """Prépare le dataset California Housing en local.

    - Si les splits CSV existent déjà sous data/california_housing, on ne fait rien.
    - Sinon, on lance tools/prepare_california_housing_splits.py pour les créer.
    """
    data_dir = Path("data/california_housing")
    train_path = data_dir / "splits" / "train.csv"

    if not train_path.exists():
        print("[prepare_california_housing_dataset] Splits locaux absents, génération...")
        cmd = ["python", "tools/prepare_california_housing_splits.py", "--out-dir", str(data_dir)]
        print(f"[prepare_california_housing_dataset] Commande : {' '.join(cmd)}")
        subprocess.run(cmd, check=False)

    # Affiche un mini résumé
    try:
        import pandas as pd

        train_df = pd.read_csv(train_path)
        print(f"[prepare_california_housing_dataset] train.csv shape: {train_df.shape}")
        print(f"[prepare_california_housing_dataset] columns[0:6]: {list(train_df.columns)[0:6]}")
    except Exception as e:
        print(f"[prepare_california_housing_dataset] Warning: couldn't read local splits ({e})")

