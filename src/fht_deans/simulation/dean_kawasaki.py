"""
Simulation of the discretized Dean-Kawasaki model.

Finite-volume discretization of the Dean-Kawasaki model:
    p_t = (1/β) Δp + div(sqrt(2p/(βN)) η + p∇V1 + p∇V2*p)

Uses the stochastic flux construction from Kim et al. (modified arithmetic
mean with smoothed Heaviside function), the Roe scheme for deterministic
flux terms, and an implicit scheme for the diffusion term.

References
----------
Paper: "Solving the Fokker-Planck equation of discretized Dean-Kawasaki models
        with functional hierarchical tensor"
"""

import numpy as np


def simulate_dean_kawasaki_1d(
    d=64,
    beta=0.05,
    dt=0.001,
    T=1.0,
    batch_size=100,
    N=1000,
    p0=None,
    seed=None,
    external_potential=None,
    interaction_matrix=None,
):
    """
    Simulate 1D Dean-Kawasaki equation using Finite Volume Method.

    Solves the SDE:
        p_t = (1/β) Δp + div(sqrt(2/(βN)) dB_t sqrt(p))

    on a periodic domain with d grid points. Uses interface-averaged
    stochastic flux and Roe upwind scheme for deterministic flux terms.
    Optionally includes external potential and pairwise interaction terms.

    Parameters
    ----------
    d : int, optional
        Number of spatial grid points. Default 64.
    beta : float, optional
        Inverse temperature parameter. Default 0.05.
    dt : float, optional
        Time step size. Default 0.001.
    T : float, optional
        Final simulation time. Default 1.0.
    batch_size : int, optional
        Number of independent samples to generate. Default 100.
    N : int, optional
        Number of interacting particles. Default 1000.
    p0 : ndarray, optional
        Initial condition, shape (batch_size, d). If None, uses uniform.
    seed : int, optional
        Random seed for reproducibility.
    external_potential : ndarray, optional
        Gradient of external potential at grid points, shape (d,).
        Adds a drift term p * external_potential to the flux.
    interaction_matrix : ndarray, optional
        Convolution matrix for pairwise interaction, shape (d, d).
        Adds a drift term (1/d) * p * (interaction_matrix @ p^T)^T to the flux.

    Returns
    -------
    P : ndarray
        Final density values, shape (batch_size, d).

    Notes
    -----
    The FVM scheme uses:
    - Interface-averaged density with limiter for the stochastic flux
    - Roe upwind scheme for deterministic (potential/interaction) flux
    - Implicit Euler for the diffusion term

    The interface-averaged stochastic flux at ``j+1/2`` uses ``F_{j+1/2} = sqrt(P_avg_{j+1/2}) * dW_j``, where ``P_avg_{j+1/2} = 0.5 * (P_j + P_{j+1}) * H(P_j) * H(P_{j+1})`` and ``H(x) = max(min(1, N*h*x), 0)`` is the limiter.

    For deterministic terms, the Roe numerical flux selects between neighboring flux values according to the sign test on the discrete velocity and density differences.
    """
    if seed is not None:
        np.random.seed(seed)

    h = 1.0 / d  # Spatial mesh size
    N_iter = int(T / dt)  # Number of time steps

    # Build 1D Laplacian with periodic boundary conditions
    laplacian = (1 / h**2) * (
        -2 * np.eye(d) + np.roll(np.eye(d), -1, axis=0) + np.roll(np.eye(d), 1, axis=0)
    )

    # LHS matrix for implicit diffusion: (I - dt/β * Δ)
    lhs = np.eye(d) - (1 / beta) * dt * laplacian
    lhs_inv = np.linalg.inv(lhs)

    # Limiter function
    def H(x):
        return np.maximum(np.minimum(1, N * h * x), 0)

    # Initialize density
    if p0 is None:
        P = np.ones((batch_size, d))
    else:
        P = p0.copy()

    # Time stepping
    for _ in range(N_iter):
        # Interface-averaged stochastic flux
        dW = np.sqrt(2 / (h * beta * dt * N)) * np.random.randn(batch_size, d)
        P_shifted = np.roll(P, -1, axis=1)
        P_avg = 0.5 * (P + P_shifted) * H(P) * H(P_shifted)
        F_stochastic = np.sqrt(np.maximum(P_avg, 0)) * dW

        if external_potential is not None or interaction_matrix is not None:
            # Deterministic flux (potential + interaction)
            F_V = np.zeros_like(P)
            if external_potential is not None:
                F_V = F_V + P * external_potential
            if interaction_matrix is not None:
                F_V = F_V + (1 / d) * P * (interaction_matrix @ P.T).T

            # Roe upwind for deterministic flux
            F_V_shifted = np.roll(F_V, -1, axis=1)
            A_plus_half_V = np.sign(
                (np.roll(F_V, -1, axis=1) - F_V) * (np.roll(P, -1, axis=1) - P)
            )
            F_plus_half_V = np.zeros_like(P)
            F_plus_half_V[A_plus_half_V < 0] = F_V[A_plus_half_V < 0]
            F_plus_half_V[A_plus_half_V >= 0] = F_V_shifted[A_plus_half_V >= 0]

            F_plus_half = F_plus_half_V + F_stochastic
        else:
            F_plus_half = F_stochastic

        # RHS: explicit divergence term
        rhs = P + (dt / h) * (F_plus_half - np.roll(F_plus_half, 1, axis=1))

        # Implicit solve for diffusion
        P = (lhs_inv @ rhs.T).T

    # Ensure positivity
    if np.any(P < 0):
        raise ValueError("Simulation produced negative density values")

    return P


def simulate_dean_kawasaki_2d(
    n=8,
    beta=0.05,
    dt=0.01,
    T=50.0,
    batch_size=100,
    N=1000,
    p0=None,
    seed=None,
    external_potential_x=None,
    external_potential_y=None,
    interaction_matrix=None,
):
    """
    Simulate 2D Dean-Kawasaki equation using Finite Volume Method.

    Parameters
    ----------
    n : int, optional
        Number of grid points per dimension (total d = n^2). Default 8.
    beta : float, optional
        Inverse temperature parameter. Default 0.05.
    dt : float, optional
        Time step size. Default 0.01.
    T : float, optional
        Final simulation time. Default 50.0.
    batch_size : int, optional
        Number of independent samples. Default 100.
    N : int, optional
        Number of interacting particles. Default 1000.
    p0 : ndarray, optional
        Initial condition, shape (batch_size, n, n). If None, uses uniform.
    seed : int, optional
        Random seed for reproducibility.
    external_potential_x : ndarray, optional
        Gradient of external potential along x-axis, shape (n,).
        Adds a drift term p * external_potential_x to the x-direction flux.
    external_potential_y : ndarray, optional
        Gradient of external potential along y-axis, shape (n,).
        Adds a drift term p * external_potential_y to the y-direction flux.
    interaction_matrix : ndarray, optional
        Convolution matrix for pairwise interaction, shape (n, n).
        Applied separably along each axis with a (1/d) scaling factor.

    Returns
    -------
    P : ndarray
        Final density values, shape (batch_size, n, n).

    Notes
    -----
    The 2D FVM scheme applies interface-averaged stochastic flux
    independently in each spatial direction. Deterministic flux terms
    (potential/interaction) are Roe-upwinded per direction.
    """
    if seed is not None:
        np.random.seed(seed)

    d = n * n
    h = 1.0 / n
    N_iter = int(T / dt)

    # Build 2D Laplacian
    laplacian_1d = (1 / h**2) * (
        -2 * np.eye(n) + np.roll(np.eye(n), -1, axis=0) + np.roll(np.eye(n), 1, axis=0)
    )
    eye = np.eye(n)
    laplacian = np.kron(laplacian_1d, eye) + np.kron(eye, laplacian_1d)

    lhs = np.eye(d) - (1 / beta) * dt * laplacian
    lhs_inv = np.linalg.inv(lhs)

    # Limiter function
    def H(x):
        return np.maximum(np.minimum(1, N * h * x), 0)

    has_potential = (
        external_potential_x is not None
        or external_potential_y is not None
        or interaction_matrix is not None
    )

    # Reshape external potentials for broadcasting
    if external_potential_x is not None:
        g_flow_x = external_potential_x.reshape(1, n, 1)
    if external_potential_y is not None:
        g_flow_y = external_potential_y.reshape(1, 1, n)

    # Initialize
    if p0 is None:
        P = np.ones((batch_size, n, n))
    else:
        P = p0.copy()

    # Time stepping
    for _ in range(N_iter):
        # Stochastic flux in x-direction (axis 1)
        dW_1 = np.sqrt(2 / (h * h * beta * dt * N)) * np.random.randn(batch_size, n, n)
        P_shifted_1 = np.roll(P, -1, axis=1)
        P_avg_1 = 0.5 * (P + P_shifted_1) * H(P) * H(P_shifted_1)
        F_1 = np.sqrt(np.maximum(P_avg_1, 0)) * dW_1

        if has_potential:
            # Deterministic flux in x-direction
            F_V_1 = np.zeros_like(P)
            if external_potential_x is not None:
                F_V_1 = F_V_1 + P * g_flow_x
            if interaction_matrix is not None:
                F_V_1 = F_V_1 + (1 / d) * P * np.einsum('ab, nbc -> nac', interaction_matrix, P)

            # Roe upwind for x-direction deterministic flux
            F_V_shifted_1 = np.roll(F_V_1, -1, axis=1)
            A_V_plus_half_1 = np.sign(
                (np.roll(F_V_1, -1, axis=1) - F_V_1) * (np.roll(P, -1, axis=1) - P)
            )
            F_V_plus_half_1 = np.zeros_like(P)
            F_V_plus_half_1[A_V_plus_half_1 < 0] = F_V_1[A_V_plus_half_1 < 0]
            F_V_plus_half_1[A_V_plus_half_1 >= 0] = F_V_shifted_1[A_V_plus_half_1 >= 0]

            F_plus_half_1 = F_1 + F_V_plus_half_1
        else:
            F_plus_half_1 = F_1

        # Stochastic flux in y-direction (axis 2)
        dW_2 = np.sqrt(2 / (h * h * beta * dt * N)) * np.random.randn(batch_size, n, n)
        P_shifted_2 = np.roll(P, -1, axis=2)
        P_avg_2 = 0.5 * (P + P_shifted_2) * H(P) * H(P_shifted_2)
        F_2 = np.sqrt(np.maximum(P_avg_2, 0)) * dW_2

        if has_potential:
            # Deterministic flux in y-direction
            F_V_2 = np.zeros_like(P)
            if external_potential_y is not None:
                F_V_2 = F_V_2 + P * g_flow_y
            if interaction_matrix is not None:
                F_V_2 = F_V_2 + (1 / d) * P * np.einsum('ab, ncb -> nca', interaction_matrix, P)

            # Roe upwind for y-direction deterministic flux
            F_V_shifted_2 = np.roll(F_V_2, -1, axis=2)
            A_V_plus_half_2 = np.sign(
                (np.roll(F_V_2, -1, axis=2) - F_V_2) * (np.roll(P, -1, axis=2) - P)
            )
            F_V_plus_half_2 = np.zeros_like(P)
            F_V_plus_half_2[A_V_plus_half_2 < 0] = F_V_2[A_V_plus_half_2 < 0]
            F_V_plus_half_2[A_V_plus_half_2 >= 0] = F_V_shifted_2[A_V_plus_half_2 >= 0]

            F_plus_half_2 = F_2 + F_V_plus_half_2
        else:
            F_plus_half_2 = F_2

        # RHS: explicit divergence
        rhs = P + (dt / h) * (
            F_plus_half_1 - np.roll(F_plus_half_1, 1, axis=1)
            + F_plus_half_2 - np.roll(F_plus_half_2, 1, axis=2)
        )

        # Implicit solve
        P = (lhs_inv @ rhs.reshape(-1, d).T).T.reshape(batch_size, n, n)

    if np.any(P < 0):
        raise ValueError("Simulation produced negative density values")

    return P


def samples_to_log_coordinates(P):
    """
    Transform density samples to centered log coordinates.

    Parameters
    ----------
    P : ndarray
        Density samples, shape (batch_size, d) or (batch_size, n, n)

    Returns
    -------
    s : ndarray
        Log-transformed centered coordinates, same shape as P.
        For each sample, s sums to zero (lies in hyperplane).

    Notes
    -----
    The transformation is: s = log(P) - mean(log(P))

    This maps the probability simplex to a linear subspace,
    which is more suitable for tensor-based density estimation.
    """
    s = np.log(P)
    if P.ndim == 2:
        s = s - np.mean(s, axis=1, keepdims=True)
    elif P.ndim == 3:
        s = s - np.mean(s, axis=(1, 2), keepdims=True)
    else:
        raise ValueError(f"Expected 2D or 3D array, got {P.ndim}D")
    return s


def two_point_correlation(samples, dim):
    """
    Calculate two-point correlation between one dimension and all others.

    Parameters
    ----------
    samples : ndarray
        Sample data, shape (N, d)
    dim : int
        Reference dimension index

    Returns
    -------
    correlation : ndarray
        Correlation coefficients, shape (d, 1)
    """
    from copy import deepcopy

    data_dim = deepcopy(samples[:, dim].reshape(-1, 1))
    data_all = deepcopy(samples)

    # Center the data
    data_dim = data_dim - np.mean(data_dim, axis=0, keepdims=True)
    data_all = data_all - np.mean(data_all, axis=0, keepdims=True)

    # Compute standard deviations
    std_all = np.sqrt(np.mean(np.power(data_all, 2), axis=0))
    std_dim = std_all[dim]

    # Correlation
    correlation = (
        (1 / data_all.shape[0]) * data_all.T @ data_dim / (np.outer(std_all, std_dim))
    )

    return correlation
