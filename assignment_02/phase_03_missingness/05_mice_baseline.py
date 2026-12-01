import argparse
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import IterativeImputer


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mechanism",
        choices=["mcar", "mar", "mnar"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    mechanism = args.mechanism

    with np.load(DATA_DIR / "spambase_split.npz") as data:
        X_test = data["X_test"]

    with np.load(DATA_DIR / f"{mechanism}_seed{args.seed}.npz") as data:
        test_mask = data["test_mask"]

    with np.load(DATA_DIR / f"{mechanism}_inputs_seed{args.seed}.npz") as data:
        X_train_missing = data["X_train_missing"]
        X_test_missing = data["X_test_missing"]
        col_min = data["col_min"]
        scale = data["scale"]

    imputer = IterativeImputer(
        max_iter=10,
        random_state=args.seed,
        initial_strategy="mean",
        skip_complete=True,
    )

    start = perf_counter()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)

        imputer.fit(X_train_missing)
        X_imputed = imputer.transform(X_test_missing)

    runtime = perf_counter() - start

    if X_imputed.shape != X_test_missing.shape:
        raise ValueError("Unexpected output shape.")

    if not np.isfinite(X_imputed).all():
        raise ValueError("Non-finite imputed values.")

    hidden = ~test_mask
    X_test_true = (X_test - col_min) / scale

    rmse = np.sqrt(
        np.mean((X_imputed[hidden] - X_test_true[hidden]) ** 2)
    )

    convergence_warnings = sum(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    )

    result = {
        "mechanism": mechanism.upper(),
        "method": "MICE-style",
        "seed": args.seed,
        "test_rmse": float(rmse),
        "runtime_seconds": round(runtime, 3),
        "hidden_test_cells": int(hidden.sum()),
        "iterations": int(imputer.n_iter_),
        "convergence_warnings": convergence_warnings,
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    output = RESULTS_DIR / f"mice_{mechanism}_seed{args.seed}.csv"

    pd.DataFrame([result]).to_csv(output, index=False)

    print(f"Mechanism: {mechanism.upper()}")
    print(f"RMSE: {rmse:.6f}")
    print(f"Runtime: {runtime:.2f}s")
    print(f"Iterations: {imputer.n_iter_}")
    print(f"Convergence warnings: {convergence_warnings}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
