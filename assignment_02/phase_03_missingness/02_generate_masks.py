import argparse
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


DATA_DIR = Path(__file__).resolve().parent / "data"
MISSING_RATE = 0.20
MAR_FEATURE = "capital_run_length_average"


def create_mask(X, feature_names, mechanism, seed):
    n, d = X.shape
    missing_count = round(n * d * MISSING_RATE)

    col = list(feature_names).index(MAR_FEATURE)

    weights = np.ones((n, d), dtype=float)
    eligible = np.ones((n, d), dtype=bool)

    # Referans sütun bütün mekanizmalarda gözleniyor
    eligible[:, col] = False

    if mechanism == "MAR":
        ranks = rankdata(X[:, col], method="average") / n
        weights[:] = (0.5 + ranks)[:, None]

    elif mechanism == "MNAR":
        ranks = rankdata(X, axis=0, method="average") / n
        weights = 0.5 + ranks

    elif mechanism != "MCAR":
        raise ValueError(f"Unknown mechanism: {mechanism}")

    candidates = np.flatnonzero(eligible)

    if missing_count > len(candidates):
        raise ValueError("Too many missing cells requested.")

    rng = np.random.default_rng(seed)

    # Ağırlıklı, tekrarsız örnekleme
    scores = rng.exponential(size=len(candidates))
    scores /= weights.ravel()[candidates]

    selected = candidates[
        np.argpartition(scores, missing_count - 1)[:missing_count]
    ]

    mask = np.ones(X.size, dtype=bool)
    mask[selected] = False

    return mask.reshape(X.shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with np.load(DATA_DIR / "spambase_split.npz") as data:
        X_train = data["X_train"]
        X_test = data["X_test"]
        feature_names = data["feature_names"]

    col = list(feature_names).index(MAR_FEATURE)

    for mechanism in ("MCAR", "MAR", "MNAR"):
        train_mask = create_mask(
            X_train, feature_names, mechanism, seed=args.seed
        )

        test_mask = create_mask(
            X_test, feature_names, mechanism, seed=args.seed + 10000
        )

        assert train_mask[:, col].all()
        assert test_mask[:, col].all()

        assert train_mask.any(axis=0).all()
        assert test_mask.any(axis=0).all()

        assert (~train_mask).sum() == round(X_train.size * MISSING_RATE)
        assert (~test_mask).sum() == round(X_test.size * MISSING_RATE)

        output = DATA_DIR / f"{mechanism.lower()}_seed{args.seed}.npz"

        np.savez_compressed(
            output,
            train_mask=train_mask,
            test_mask=test_mask,
        )

        print(f"\n{mechanism}")
        print(f"Train missing: {(~train_mask).mean():.4%}")
        print(f"Test missing : {(~test_mask).mean():.4%}")
        print(f"Reference observed: {train_mask[:, col].all()}")
        print(f"Saved: {output.name}")


if __name__ == "__main__":
    main()
