"""
Simulation module for the discretized Dean-Kawasaki model.

This module provides numerical simulation of the discretized Dean-Kawasaki model
using finite-volume discretization with an implicit scheme for diffusion.
"""

from .dean_kawasaki import (
    simulate_dean_kawasaki_1d,
    simulate_dean_kawasaki_2d,
    samples_to_log_coordinates,
)

__all__ = [
    "simulate_dean_kawasaki_1d",
    "simulate_dean_kawasaki_2d",
    "samples_to_log_coordinates",
]
