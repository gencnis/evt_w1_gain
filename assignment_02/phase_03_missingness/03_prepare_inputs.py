import argparse
from pathlib import Path

import numpy as np


DATA_DIR = Path(__file__).resolve().parent / "data"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with np.load(DATA_DIR / "spambase_split.npz") as data:
        X_train = data["X_train"]
        X_test = data["X_test"]

    for mechanism in ("mcar", "mar", "mnar"):
        with np.load(DATA_DIR / f"{mechanism}_seed{args.seed}.npz") as data:
            train_mask = data["train_mask"]
            test_mask = data["test_mask"]

        # Yalnızca gözlenen eğitim değerlerini kullan
        train_observed = np.where(train_mask, X_train, np.nan)

        col_min = np.nanmin(train_observed, axis=0)
        col_max = np.nanmax(train_observed, axis=0)

        scale = col_max - col_min
        scale[scale < 1e-8] = 1.0

        X_train_missing = (train_observed - col_min) / scale

        X_test_missing = (
            np.where(test_mask, X_test, np.nan) - col_min
        ) / scale

        assert np.isnan(X_train_missing[~train_mask]).all()
        assert np.isnan(X_test_missing[~test_mask]).all()
        assert np.isfinite(X_train_missing[train_mask]).all()
        assert np.isfinite(X_test_missing[test_mask]).all()

        outside = (
            ((X_test_missing < 0) | (X_test_missing > 1))
            & test_mask
        )

        output = DATA_DIR / f"{mechanism}_inputs_seed{args.seed}.npz"

        np.savez_compressed(
            output,
            X_train_missing=X_train_missing,
            X_test_missing=X_test_missing,
            col_min=col_min,
            scale=scale,
        )

        print(f"\n{mechanism.upper()}")
        print("Train:", X_train_missing.shape)
        print("Test :", X_test_missing.shape)
        print("Eksik eğitim hücresi:", np.isnan(X_train_missing).sum())
        print("Eksik test hücresi  :", np.isnan(X_test_missing).sum())
        print("Aralık dışı test değeri:", outside.sum())
        print("Kaydedildi:", output.name)


if __name__ == "__main__":
    main()
