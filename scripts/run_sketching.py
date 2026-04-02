#!/usr/bin/env python3
"""
Run FHT sketching on Dean-Kawasaki data.

This script performs wavelet-FHT sketching to estimate the probability density.

Usage:
    python scripts/run_sketching.py --data data/1D_DK_data_d_64.npz --deg 25 --rank 15
    python scripts/run_sketching.py --all
"""

import argparse
import os
import numpy as np

from fht_deans.wavelets import normalized_DWT_transform_haar, custom_flatten


def run_sketching_1d(
    data_path,
    output_path=None,
    deg=25,
    rank=15,
    basis_type="Legendre",
    n_samples=6000,
):
    """Run wavelet-FHT sketching on 1D data."""
    print(f"Loading data from {data_path}")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")

    with np.load(data_path) as data:
        all_samples = data['samples']

    # Use specified number of samples
    y = all_samples[:n_samples, :]
    d = y.shape[1]
    L = int(np.log2(d)) - 1

    print(f"Data shape: {y.shape}, d={d}, L={L}")
    print(f"Parameters: deg={deg}, rank={rank}, basis={basis_type}")

    # Wavelet transform
    print("Computing wavelet transform...")
    y_DWT, weights = normalized_DWT_transform_haar(y, L)

    # Import sketching function
    try:
        from fht_deans.algorithms.wavelet_fht_sketch import wavelet_FHT_sketch
    except ImportError:
        print("Error: Could not import fht_deans.algorithms.wavelet_fht_sketch. Make sure the package is installed.")
        return None

    # Build rank/sketch dictionaries
    n = deg + 1 if basis_type == "Legendre" else 2 * deg + 1
    r = {}
    s = {}
    r_level = rank + np.zeros(L, dtype=int)
    s_level = -5 + np.zeros(L, dtype=int)

    for l in range(-1, L + 1):
        for k in range(1, 2**max(l, 0) + 1):
            for node_type in ['internal', 'physical']:
                node = (k, l, node_type)
                if node_type == 'physical':
                    if l == L:
                        r[node] = [n, r_level[L - 1]]
                        s[node] = [n, r_level[L - 1] + s_level[L - 1]]
                    elif l == -1:
                        r[node] = [n, r_level[-1]]
                        s[node] = [n, r_level[-1] + s_level[-1]]
                    else:
                        r[node] = [n, r_level[l - 1], r_level[l]]
                        s[node] = [n, r_level[l - 1] + s_level[l - 1], r_level[l] + s_level[l]]
                elif node_type == 'internal':
                    if l == L or l == -1:
                        continue
                    else:
                        r[node] = [r_level[l], r_level[l], r_level[l]]
                        s[node] = [r_level[l] + s_level[l]] * 3

    # Run sketching
    print("Running wavelet FHT sketching...")
    c, V_dict, G_dict, A_dict, B_dict, S_dict, T_dict = wavelet_FHT_sketch(
        y_DWT, d, L, deg,
        r=r, s=s,
        debug=True,
        basis_type=basis_type,
        use_extra_function=True,
        report_progress=True
    )

    # Save results
    if output_path is None:
        base = os.path.splitext(data_path)[0]
        output_path = f"{base}_solved_core.npz"

    print(f"Saving results to {output_path}")
    np.savez(
        output_path,
        c=c,
        A_dict=A_dict,
        B_dict=B_dict,
        weights=weights,
        deg=deg,
        L=L,
        d=d,
        basis_type=basis_type,
    )

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Run FHT sketching on Dean-Kawasaki data"
    )
    parser.add_argument(
        "--data",
        type=str,
        help="Path to input data file (.npz)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for solved tensor cores",
    )
    parser.add_argument(
        "--deg",
        type=int,
        default=25,
        help="Maximum polynomial degree",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=15,
        help="Tensor rank",
    )
    parser.add_argument(
        "--basis",
        choices=["Legendre", "Fourier", "Hermite"],
        default="Legendre",
        help="Basis function type",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=6000,
        help="Number of samples to use",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run on all standard datasets",
    )

    args = parser.parse_args()

    if args.all:
        # Run on standard datasets
        data_dir = "Data_deposit_script/Saved_Data"
        datasets = [
            f"{data_dir}/1D_DK_data_d_64.npz",
            f"{data_dir}/1D_DK_data_d_64_FVM.npz",
        ]
        for data_path in datasets:
            if os.path.exists(data_path):
                print(f"\n{'='*50}")
                print(f"Processing: {data_path}")
                print("=" * 50)
                try:
                    run_sketching_1d(
                        data_path,
                        deg=args.deg,
                        rank=args.rank,
                        basis_type=args.basis,
                        n_samples=args.samples,
                    )
                except Exception as e:
                    print(f"Error processing {data_path}: {e}")
            else:
                print(f"Skipping (not found): {data_path}")
    elif args.data:
        run_sketching_1d(
            args.data,
            output_path=args.output,
            deg=args.deg,
            rank=args.rank,
            basis_type=args.basis,
            n_samples=args.samples,
        )
    else:
        parser.print_help()
        print("\nError: Either --data or --all must be specified")


if __name__ == "__main__":
    main()
