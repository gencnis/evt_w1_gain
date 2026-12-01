from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parent / "results"
MECHANISMS = ("mcar", "mar", "mnar")
SEEDS = range(5)


def main():
    frames = []

    for seed in SEEDS:
        files = [RESULTS / f"baseline_seed{seed}.csv"]

        for mechanism in MECHANISMS:
            files.append(
                RESULTS / f"mice_{mechanism}_seed{seed}.csv"
            )
            files.append(
                RESULTS / f"gain_{mechanism}_seed{seed}_10000.csv"
            )

        for path in files:
            if not path.exists():
                raise FileNotFoundError(path)

            frames.append(pd.read_csv(path))

    df = pd.concat(frames, ignore_index=True)

    keys = ["mechanism", "method", "seed"]

    if len(df) != 60:
        raise ValueError(f"Expected 60 results, found {len(df)}")

    if df.duplicated(keys).any():
        raise ValueError("Duplicate experiment results found.")

    if not np.isfinite(df["test_rmse"]).all():
        raise ValueError("Non-finite RMSE values found.")

    if not df.groupby(["mechanism", "method"]).size().eq(5).all():
        raise ValueError("Incomplete seed coverage.")

    df["convergence_warnings"] = pd.to_numeric(
        df.get("convergence_warnings"),
        errors="coerce",
    ).fillna(0)

    summary = (
        df.groupby(["mechanism", "method"])
        .agg(
            runs=("test_rmse", "size"),
            mean_rmse=("test_rmse", "mean"),
            std_rmse=("test_rmse", "std"),
            mean_runtime_s=("runtime_seconds", "mean"),
            warnings=("convergence_warnings", "sum"),
        )
        .reset_index()
    )

    df.to_csv(RESULTS / "multiseed_results.csv", index=False)
    summary.to_csv(RESULTS / "multiseed_summary.csv", index=False)

    print("\nFive-seed comparison\n")
    print(summary.round(6).to_string(index=False))

    print("\nSaved:")
    print("multiseed_results.csv")
    print("multiseed_summary.csv")


if __name__ == "__main__":
    main()
