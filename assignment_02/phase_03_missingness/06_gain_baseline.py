import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

BATCH_SIZE = 128
HINT_RATE = 0.9
ALPHA = 100
LEARNING_RATE = 0.001


class Generator(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, x, mask):
        return self.net(torch.cat([x, mask], dim=1))


class Discriminator(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, x, hint):
        return self.net(torch.cat([x, hint], dim=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mechanism",
        choices=["mcar", "mar", "mnar"],
        required=True,
    )
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.iterations < 1:
        raise ValueError("Iterations must be positive.")

    mechanism = args.mechanism
    seed = args.seed

    with np.load(DATA_DIR / "spambase_split.npz") as data:
        X_test = data["X_test"]

    with np.load(DATA_DIR / f"{mechanism}_seed{seed}.npz") as data:
        train_mask = data["train_mask"]
        test_mask = data["test_mask"]

    with np.load(DATA_DIR / f"{mechanism}_inputs_seed{seed}.npz") as data:
        X_train = data["X_train_missing"]
        X_test_missing = data["X_test_missing"]
        col_min = data["col_min"]
        scale = data["scale"]

    assert np.array_equal(np.isnan(X_train), ~train_mask)
    assert np.array_equal(np.isnan(X_test_missing), ~test_mask)

    np_rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dim = X_train.shape[1]

    generator = Generator(dim).to(device)
    discriminator = Discriminator(dim).to(device)

    optimizer_g = torch.optim.Adam(
        generator.parameters(), lr=LEARNING_RATE
    )
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(), lr=LEARNING_RATE
    )

    X_filled = np.nan_to_num(X_train, nan=0.0).astype(np.float32)

    start = perf_counter()

    for step in range(args.iterations):
        indices = np_rng.choice(
            len(X_train), size=BATCH_SIZE, replace=False
        )

        x = torch.tensor(
            X_filled[indices], dtype=torch.float32, device=device
        )
        m = torch.tensor(
            train_mask[indices].astype(np.float32),
            device=device,
        )

        z = torch.rand_like(x) * 0.01
        x_tilde = m * x + (1 - m) * z

        hint = m * (
            torch.rand_like(m) < HINT_RATE
        ).float()

        # Discriminator
        optimizer_d.zero_grad()

        with torch.no_grad():
            g_sample = generator(x_tilde, m)

        x_hat = m * x + (1 - m) * g_sample
        d_prob = discriminator(x_hat, hint)

        eps = 1e-8
        d_loss = -(
            m * torch.log(d_prob + eps)
            + (1 - m) * torch.log(1 - d_prob + eps)
        ).mean()

        if not torch.isfinite(d_loss):
            raise RuntimeError(f"Non-finite D loss at step {step + 1}")

        d_loss.backward()
        optimizer_d.step()

        # Generator
        optimizer_g.zero_grad()

        g_sample = generator(x_tilde, m)
        x_hat = m * x + (1 - m) * g_sample
        d_prob = discriminator(x_hat, hint)

        adversarial_loss = -(
            (1 - m) * torch.log(d_prob + eps)
        ).mean()

        reconstruction_loss = (
            m * (x - g_sample).square()
        ).sum() / m.sum().clamp_min(1.0)

        g_loss = adversarial_loss + ALPHA * reconstruction_loss

        if not torch.isfinite(g_loss):
            raise RuntimeError(f"Non-finite G loss at step {step + 1}")

        g_loss.backward()
        optimizer_g.step()

    # Test verisini tamamla
    generator.eval()

    with torch.no_grad():
        x = torch.tensor(
            np.nan_to_num(X_test_missing, nan=0.0),
            dtype=torch.float32,
            device=device,
        )
        m = torch.tensor(
            test_mask.astype(np.float32),
            device=device,
        )

        eval_rng = torch.Generator(device=device.type)
        eval_rng.manual_seed(2026 + seed)

        z = torch.rand(
            x.shape,
            generator=eval_rng,
            device=device,
        ) * 0.01

        x_tilde = m * x + (1 - m) * z
        g_sample = generator(x_tilde, m)

        X_imputed = (
            m * x + (1 - m) * g_sample
        ).cpu().numpy()

    runtime = perf_counter() - start

    hidden = ~test_mask
    X_test_true = (X_test - col_min) / scale

    if not np.isfinite(X_imputed).all():
        raise RuntimeError("Non-finite imputed values.")

    rmse = np.sqrt(
        np.mean(
            (X_imputed[hidden] - X_test_true[hidden]) ** 2
        )
    )

    RESULTS_DIR.mkdir(exist_ok=True)

    output = (
        RESULTS_DIR
        / f"gain_{mechanism}_seed{seed}_{args.iterations}.csv"
    )

    pd.DataFrame([{
        "mechanism": mechanism.upper(),
        "method": "GAIN",
        "seed": seed,
        "iterations": args.iterations,
        "test_rmse": float(rmse),
        "runtime_seconds": round(runtime, 3),
        "hidden_test_cells": int(hidden.sum()),
        "device": str(device),
    }]).to_csv(output, index=False)

    print(f"Mechanism: {mechanism.upper()}")
    print(f"Device: {device}")
    print(f"Iterations: {args.iterations}")
    print(f"RMSE: {rmse:.6f}")
    print(f"Runtime: {runtime:.2f}s")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
