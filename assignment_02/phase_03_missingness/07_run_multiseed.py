import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MECHANISMS = ("mcar", "mar", "mnar")


def run(script, *args):
    command = [sys.executable, str(ROOT / script), *map(str, args)]
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--iterations", type=int, default=10000)
    args = parser.parse_args()

    for seed in args.seeds:
        print(f"\n========== SEED {seed} ==========", flush=True)

        run("02_generate_masks.py", "--seed", seed)
        run("03_prepare_inputs.py", "--seed", seed)
        run("04_baselines.py", "--seed", seed)

        for mechanism in MECHANISMS:
            print(f"\nMICE: {mechanism}, seed={seed}", flush=True)
            run(
                "05_mice_baseline.py",
                "--mechanism", mechanism,
                "--seed", seed,
            )

        for mechanism in MECHANISMS:
            print(f"\nGAIN: {mechanism}, seed={seed}", flush=True)
            run(
                "06_gain_baseline.py",
                "--mechanism", mechanism,
                "--seed", seed,
                "--iterations", args.iterations,
            )

        print(f"\nSeed {seed} completed.", flush=True)

    print("\nAll requested experiments completed.")


if __name__ == "__main__":
    main()
