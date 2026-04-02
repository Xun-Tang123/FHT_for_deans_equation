#!/usr/bin/env python3
"""
Generate figures for the Dean-Kawasaki paper.

This script generates the figures shown in the paper from computed tensor cores.

Usage:
    python scripts/generate_figures.py --figure 3
    python scripts/generate_figures.py --all
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt


def compute_two_point_correlation(samples, dim):
    """Compute two-point correlation between dim and all other dimensions."""
    from copy import deepcopy

    data_dim = deepcopy(samples[:, dim].reshape(-1, 1))
    data_all = deepcopy(samples)

    data_dim = data_dim - np.mean(data_dim, axis=0, keepdims=True)
    data_all = data_all - np.mean(data_all, axis=0, keepdims=True)

    std_all = np.sqrt(np.mean(np.power(data_all, 2), axis=0))
    std_dim = std_all[dim]

    correlation = (1 / data_all.shape[0]) * data_all.T @ data_dim / (
        np.outer(std_all, std_dim)
    )
    return correlation


def generate_figure_correlation_1d(
    data_path,
    output_dir="Saved_Figures",
    show=True,
):
    """Generate 1D two-point correlation figure."""
    print(f"Loading data from {data_path}")

    with np.load(data_path) as data:
        all_samples = data['samples']

    d = all_samples.shape[1]
    ref_dim = d // 2

    print(f"Computing two-point correlation (reference dim={ref_dim})...")
    correlation = compute_two_point_correlation(all_samples, dim=ref_dim)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "correlation_1d.pdf")

    plt.figure(figsize=(8, 5))
    plt.plot(correlation, 'b-', linewidth=2)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    plt.axvline(x=ref_dim, color='r', linestyle='--', alpha=0.5, label=f'Reference dim={ref_dim}')
    plt.xlabel('Dimension index', fontsize=12)
    plt.ylabel('Correlation', fontsize=12)
    plt.title('Two-Point Correlation Function (1D Dean-Kawasaki)', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved figure to {output_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return output_path


def generate_figure_marginal_density(
    core_path,
    output_dir="Saved_Figures",
    show=True,
):
    """Generate marginal density figure."""
    print(f"Loading tensor cores from {core_path}")

    with np.load(core_path, allow_pickle=True) as data:
        c = data['c'].item()
        deg = int(data['deg'])
        L = int(data['L'])
        d = int(data['d'])
        basis_type = str(data['basis_type'])

    print(f"Parameters: d={d}, L={L}, deg={deg}, basis={basis_type}")

    # Import WaveletFHT
    try:
        from fht_deans.tensors.wavelet_fht import WaveletFHT
    except ImportError:
        print("Error: Could not import fht_deans.tensors.wavelet_fht.WaveletFHT")
        return None

    wavelet_fht = WaveletFHT(d=d, L=L, c=c, deg=deg, basis_type=basis_type)

    # Create evaluation points
    n_points = 100
    target_k, target_l = 8, L  # Evaluate 8th leaf node

    # Build DWT input
    z_DWT = {}
    for l in range(L, -1, -1):
        size = 2 ** max(l, 0)
        z_DWT[l] = np.zeros((n_points, size))
    z_DWT[-1] = np.zeros((n_points, 1))

    # Vary the target dimension
    z_DWT[target_l][:, target_k - 1] = np.linspace(-1, 1, n_points)

    # Build mask (all nodes except target)
    mask = []
    for l in range(-1, L + 1):
        for k in range(1, 2 ** max(l, 0) + 1):
            if not (k == target_k and l == target_l):
                mask.append((k, l))

    print(f"Evaluating marginal density at node ({target_k}, {target_l})...")
    marginal = wavelet_fht.evaluate_marginal(z_DWT, mask=mask)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "marginal_density.pdf")

    plt.figure(figsize=(8, 5))
    x_vals = np.linspace(-1, 1, n_points)
    plt.plot(x_vals, marginal, 'b-', linewidth=2)
    plt.xlabel('Wavelet coefficient value', fontsize=12)
    plt.ylabel('Marginal density', fontsize=12)
    plt.title(f'Marginal Density at Node ({target_k}, {target_l})', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved figure to {output_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return output_path


def generate_figure_entropy_histogram(
    data_path,
    output_dir="Saved_Figures",
    show=True,
):
    """Generate entropy histogram figure."""
    print(f"Loading data from {data_path}")

    with np.load(data_path) as data:
        all_samples = data['samples']

    # Convert from log coordinates back to probabilities
    p = np.exp(all_samples)
    p = p / np.sum(p, axis=1, keepdims=True)

    # Compute entropy for each sample
    entropy = -np.sum(p * np.log(p), axis=1)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "entropy_histogram.pdf")

    plt.figure(figsize=(8, 5))
    plt.hist(entropy, bins=50, density=True, alpha=0.7, color='blue', edgecolor='black')
    plt.xlabel('Entropy', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.title('Distribution of Sample Entropy', fontsize=14)
    plt.axvline(x=np.mean(entropy), color='r', linestyle='--',
                label=f'Mean = {np.mean(entropy):.4f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved figure to {output_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate figures for Dean-Kawasaki paper"
    )
    parser.add_argument(
        "--figure",
        type=str,
        choices=["correlation", "marginal", "entropy", "all"],
        help="Which figure to generate",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="Data_deposit_script/Saved_Data/1D_DK_data_d_64.npz",
        help="Path to data file",
    )
    parser.add_argument(
        "--cores",
        type=str,
        default="Data_deposit_script/Saved_Data/1D_DK_data_d_64_solved_core.npz",
        help="Path to solved tensor cores",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="Saved_Figures",
        help="Output directory for figures",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Don't display figures (just save)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate all figures",
    )

    args = parser.parse_args()
    show = not args.no_show

    if args.all or args.figure == "all":
        if os.path.exists(args.data):
            generate_figure_correlation_1d(args.data, args.output_dir, show)
            generate_figure_entropy_histogram(args.data, args.output_dir, show)
        else:
            print(f"Data file not found: {args.data}")

        if os.path.exists(args.cores):
            generate_figure_marginal_density(args.cores, args.output_dir, show)
        else:
            print(f"Core file not found: {args.cores}")

    elif args.figure == "correlation":
        generate_figure_correlation_1d(args.data, args.output_dir, show)
    elif args.figure == "marginal":
        generate_figure_marginal_density(args.cores, args.output_dir, show)
    elif args.figure == "entropy":
        generate_figure_entropy_histogram(args.data, args.output_dir, show)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
