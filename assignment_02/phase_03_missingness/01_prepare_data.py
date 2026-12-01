from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo


DATA_PATH = Path(__file__).resolve().parent / "data" / "spambase_split.npz"


def main():
    dataset = fetch_ucirepo(id=94)

    X = dataset.data.features.to_numpy(dtype=np.float64)
    y = dataset.data.targets.to_numpy().ravel()

    if np.isnan(X).any():
        raise ValueError("Veri setinde eksik değer var.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        DATA_PATH,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
	feature_names=dataset.data.features.columns.to_numpy(dtype=str),
    )

    print("Eğitim:", X_train.shape)
    print("Test:", X_test.shape)
    print("Eğitim sınıfları:", np.bincount(y_train.astype(int)))
    print("Test sınıfları:", np.bincount(y_test.astype(int)))
    print("Kaydedildi:", DATA_PATH)


if __name__ == "__main__":
    main()
