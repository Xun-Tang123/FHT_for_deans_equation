#!/usr/bin/env python3
"""
Generate simulation data for Dean-Kawasaki experiments.

This script generates sample data using the Dean-Kawasaki SDE simulation.

Usage:
    python scripts/generate_data.py --model 1d --samples 6000
    python scripts/generate_data.py --model 2d --samples 6000
    python scripts/generate_data.py --all
"""

import argparse
import os
import numpy as np

from fht_deans.simulation import (
    simulate_dean_kawasaki_1d,
    simulate_dean_kawasaki_2d,
    samples_to_log_coordinates,
)


def generate_1d_data(
    d=64,
    beta=0.05,
    dt=0.001,
    T=1.0,
    n_samples=6000,
    batch_size=100,
    output_dir="Data_deposit_script/Saved_Data",
    seed=None,
):
    """Generate 1D Dean-Kawasaki samples."""
    print(f"Generating 1D data: d={d}, beta={beta}, T={T}, n_samples={n_samples}")

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"1D_DK_data_d_{d}.npz")

    # Load existing data or initialize
    if os.path.exists(output_path):
        with np.load(output_path) as data:
            all_samples = data['samples']
            print(f"Loaded {all_samples.shape[0]} existing samples")
    else:
        all_samples = np.empty((0, d))

    # Generate samples in batches
    n_iterations = (n_samples - all_samples.shape[0]) // batch_size
    if n_iterations <= 0:
        print(f"Already have {all_samples.shape[0]} >= {n_samples} samples")
        return output_path

    for iteration in range(n_iterations):
        if seed is not None:
            np.random.seed(seed + iteration)

        # Simulate
        P = simulate_dean_kawasaki_1d(
            d=d, beta=beta, dt=dt, T=T, batch_size=batch_size
        )

        # Transform to log coordinates
        s = samples_to_log_coordinates(P)

        all_samples = np.concatenate((all_samples, s), axis=0)
        print(f"Iteration {iteration + 1}/{n_iterations}: {all_samples.shape[0]} samples")

        # Save incrementally
        hyperparameters = {
            "d": d,
            "h": 1.0 / d,
            "beta": beta,
            "T": T,
            "dt": dt,
            "batch_size": batch_size,
        }
        np.savez(output_path, samples=all_samples, hyperparameters=hyperparameters)

    print(f"Saved {all_samples.shape[0]} samples to {output_path}")
    return output_path


def generate_2d_data(
    n=8,
    beta=0.05,
    dt=0.01,
    T=50.0,
    n_samples=6000,
    batch_size=100,
    output_dir="Data_deposit_script/Saved_Data",
    seed=None,
):
    """Generate 2D Dean-Kawasaki samples."""
    d = n * n
    print(f"Generating 2D data: n={n} (d={d}), beta={beta}, T={T}, n_samples={n_samples}")

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"2D_DK_data_d_{d}.npz")

    # Load existing data or initialize
    if os.path.exists(output_path):
        with np.load(output_path) as data:
            all_samples = data['samples']
            print(f"Loaded {all_samples.shape[0]} existing samples")
    else:
        all_samples = np.empty((0, n, n))

    # Generate samples in batches
    n_iterations = (n_samples - all_samples.shape[0]) // batch_size
    if n_iterations <= 0:
        print(f"Already have {all_samples.shape[0]} >= {n_samples} samples")
        return output_path

    for iteration in range(n_iterations):
        if seed is not None:
            np.random.seed(seed + iteration)

        # Simulate
        P = simulate_dean_kawasaki_2d(
            n=n, beta=beta, dt=dt, T=T, batch_size=batch_size
        )

        # Transform to log coordinates
        s = samples_to_log_coordinates(P)

        all_samples = np.concatenate((all_samples, s), axis=0)
        print(f"Iteration {iteration + 1}/{n_iterations}: {all_samples.shape[0]} samples")

        # Save incrementally
        hyperparameters = {
            "n": n,
            "d": d,
            "h": 1.0 / n,
            "beta": beta,
            "T": T,
            "dt": dt,
            "batch_size": batch_size,
        }
        np.savez(output_path, samples=all_samples, hyperparameters=hyperparameters)

    print(f"Saved {all_samples.shape[0]} samples to {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate Dean-Kawasaki simulation data"
    )
    parser.add_argument(
        "--model",
        choices=["1d", "2d", "all"],
        default="1d",
        help="Which model to simulate",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=6000,
        help="Number of samples to generate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Batch size for simulation",
    )
    parser.add_argument(
        "--output-dir",
        default="Data_deposit_script/Saved_Data",
        help="Output directory",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument("--all", action="store_true", help="Generate all datasets")

    args = parser.parse_args()

    if args.all or args.model == "all":
        print("=" * 50)
        print("Generating 1D data...")
        print("=" * 50)
        generate_1d_data(
            n_samples=args.samples,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
            seed=args.seed,
        )

        print("\n" + "=" * 50)
        print("Generating 2D data...")
        print("=" * 50)
        generate_2d_data(
            n_samples=args.samples,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
            seed=args.seed,
        )
    elif args.model == "1d":
        generate_1d_data(
            n_samples=args.samples,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
            seed=args.seed,
        )
    elif args.model == "2d":
        generate_2d_data(
            n_samples=args.samples,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
