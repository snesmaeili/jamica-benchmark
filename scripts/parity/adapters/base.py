"""Abstract base class for AMICA implementation adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class AmicaAdapter(ABC):
    """Uniform interface for any AMICA implementation.

    All shapes are normalized to:
      - data: (n_channels, n_samples) — channels first
      - W, A: (n_components, n_components) or (n_models, n_components, n_components)
      - alpha, mu, beta, rho: (n_mix, n_components) or (n_models, n_mix, n_components)
      - sphere: (n_components, n_channels)
      - c: (n_components,) or (n_models, n_components)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def run(
        self,
        data: np.ndarray,
        params: dict,
        n_iters: int,
        shared_sphere: np.ndarray | None = None,
        shared_mean: np.ndarray | None = None,
    ) -> dict:
        """Run AMICA for n_iters iterations.

        Parameters
        ----------
        data : (n_channels, n_samples) float64 array
        params : aligned parameter dict
        n_iters : number of iterations
        shared_sphere : if provided, use this sphere instead of computing own
        shared_mean : if provided, use this mean

        Returns
        -------
        dict with keys:
            W : unmixing matrix in whitened space
            A : mixing matrix in whitened space
            alpha : mixture weights
            mu : mixture means
            beta : inverse scales
            rho : shape parameters
            c : model center(s)
            ll_history : (n_iter,) log-likelihood per iteration
            sphere : (n_components, n_channels) sphering matrix used
            mean : (n_channels,) data mean used
            elapsed : float, seconds
            ms_per_iter : float, milliseconds per iteration
            n_iter : int
        """
        ...
