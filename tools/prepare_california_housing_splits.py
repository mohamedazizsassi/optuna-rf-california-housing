import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download California Housing (sklearn), split into train/val/test, and save locally as CSV."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/california_housing",
        help="Output directory for local dataset files.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.15,
        help="Fraction for test split (e.g., 0.15).",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.15,
        help="Fraction for validation split (e.g., 0.15).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for splitting.",
    )
    return parser.parse_args()


def _ensure_dirs(out_dir: Path) -> None:
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "splits").mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()

    if args.test_size <= 0 or args.val_size <= 0 or (args.test_size + args.val_size) >= 1.0:
        raise SystemExit("Invalid split sizes: require test_size>0, val_size>0 and test_size+val_size<1")

    out_dir = Path(args.out_dir)
    _ensure_dirs(out_dir)

    # Download/cached by scikit-learn; this ensures it's available locally.
    housing = fetch_california_housing()
    print(housing.data.shape, housing.target.shape)  # (20640, 8) (20640,)
    print(housing.feature_names[0:6])

    X = housing.data
    y = housing.target

    df = pd.DataFrame(X, columns=housing.feature_names)
    df["MedHouseVal"] = y

    raw_path = out_dir / "raw" / "california_housing.csv"
    df.to_csv(raw_path, index=False)

    # 1) split off test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X,
        y,
        test_size=float(args.test_size),
        random_state=int(args.random_state),
        shuffle=True,
    )

    # 2) split train vs val from remaining
    val_ratio_within_trainval = float(args.val_size) / (1.0 - float(args.test_size))
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_ratio_within_trainval,
        random_state=int(args.random_state),
        shuffle=True,
    )

    def to_df(features, target) -> pd.DataFrame:
        split_df = pd.DataFrame(features, columns=housing.feature_names)
        split_df["MedHouseVal"] = target
        return split_df

    train_path = out_dir / "splits" / "train.csv"
    val_path = out_dir / "splits" / "val.csv"
    test_path = out_dir / "splits" / "test.csv"

    to_df(X_train, y_train).to_csv(train_path, index=False)
    to_df(X_val, y_val).to_csv(val_path, index=False)
    to_df(X_test, y_test).to_csv(test_path, index=False)

    meta = {
        "dataset": "california_housing",
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "feature_names": list(housing.feature_names),
        "target_name": "MedHouseVal",
        "splits": {
            "train": int(X_train.shape[0]),
            "val": int(X_val.shape[0]),
            "test": int(X_test.shape[0]),
        },
        "split_params": {
            "test_size": float(args.test_size),
            "val_size": float(args.val_size),
            "random_state": int(args.random_state),
        },
    }
    with open(out_dir / "dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved raw dataset to: {raw_path}")
    print(f"Saved splits to: {out_dir / 'splits'}")
    print(f"Train/Val/Test sizes: {meta['splits']}")


if __name__ == "__main__":
    main()
