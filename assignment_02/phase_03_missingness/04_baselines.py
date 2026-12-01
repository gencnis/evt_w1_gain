import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with np.load(DATA_DIR / "spambase_split.npz") as data:
        X_test = data["X_test"]

    results = []

    methods = {
        "Median": SimpleImputer(strategy="median"),
        "KNN": KNNImputer(n_neighbors=5),
    }

    for mechanism in ("mcar", "mar", "mnar"):
        with np.load(DATA_DIR / f"{mechanism}_seed{args.seed}.npz") as data:
            test_mask = data["test_mask"]

        with np.load(DATA_DIR / f"{mechanism}_inputs_seed{args.seed}.npz") as data:
            X_train_missing = data["X_train_missing"]
            X_test_missing = data["X_test_missing"]
            col_min = data["col_min"]
            scale = data["scale"]

        # Testte gizlenen gerçek değerler yalnızca değerlendirmede kullanılır
        X_test_true = (X_test - col_min) / scale
        hidden = ~test_mask

        for name, imputer in methods.items():
            start = perf_counter()

            imputer.fit(X_train_missing)
            X_imputed = imputer.transform(X_test_missing)

            runtime = perf_counter() - start

            if X_imputed.shape != X_test_missing.shape:
                raise ValueError("Unexpected output shape.")

            if not np.isfinite(X_imputed).all():
                raise ValueError("Non-finite imputed values.")

            rmse = np.sqrt(
                np.mean(
                    (X_imputed[hidden] - X_test_true[hidden]) ** 2
                )
            )

            results.append({
                "mechanism": mechanism.upper(),
                "method": name,
                "seed": args.seed,
                "test_rmse": float(rmse),
                "runtime_seconds": round(runtime, 3),
                "hidden_test_cells": int(hidden.sum()),
            })

            print(
                f"{mechanism.upper():4s} | {name:6s} | "
                f"RMSE: {rmse:.6f} | Time: {runtime:.2f}s"
            )

    RESULTS_DIR.mkdir(exist_ok=True)

    output = RESULTS_DIR / f"baseline_seed{args.seed}.csv"
    pd.DataFrame(results).to_csv(output, index=False)

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
