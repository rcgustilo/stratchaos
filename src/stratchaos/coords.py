"""Coordinate charts that turn constrained strategy spaces into unconstrained ones.

Every learning dynamic in stratchaos declares its state as a list of *blocks*:

* ``"simplex"``  - a probability vector (mixed strategy); chart = centred log-ratio (clr)
* ``"positive"`` - a vector of positive reals (quantities, powers); chart = elementwise log
* ``"real"``     - an unconstrained real vector; chart = identity

Analysis (Lyapunov exponents, Jacobians) and control (ANIS) operate in the
chart coordinates, so perturbations and controlled updates never leave the
feasible set. Eigenvalues of Jacobians at fixed points are invariant under
these smooth changes of coordinates (on the tangent space of the simplex).
"""
from __future__ import annotations

import numpy as np

SIMPLEX, POSITIVE, REAL = "simplex", "positive", "real"


class Chart:
    def __init__(self, blocks):
        self.blocks = [(int(n), str(k)) for n, k in blocks]
        for _, k in self.blocks:
            if k not in (SIMPLEX, POSITIVE, REAL):
                raise ValueError(f"unknown block kind {k!r}")
        self.dim = sum(n for n, _ in self.blocks)

    def _split(self, v):
        out, i = [], 0
        for n, k in self.blocks:
            out.append((v[i:i + n], k))
            i += n
        return out

    def to_chart(self, x):
        parts = []
        for v, k in self._split(np.asarray(x, float)):
            if k == SIMPLEX:
                lv = np.log(np.maximum(v, 1e-300))
                parts.append(lv - lv.mean())
            elif k == POSITIVE:
                parts.append(np.log(np.maximum(v, 1e-300)))
            else:
                parts.append(v.copy())
        return np.concatenate(parts)

    def from_chart(self, z):
        parts = []
        for v, k in self._split(np.asarray(z, float)):
            if k == SIMPLEX:
                e = np.exp(v - v.max())
                parts.append(e / e.sum())
            elif k == POSITIVE:
                parts.append(np.exp(np.clip(v, -700, 700)))
            else:
                parts.append(v.copy())
        return np.concatenate(parts)

    def tangent_project(self, dz):
        """Remove the irrelevant direction (constant shift) of each clr block."""
        parts = []
        for v, k in self._split(np.asarray(dz, float)):
            parts.append(v - v.mean() if k == SIMPLEX else v.copy())
        return np.concatenate(parts)

    def tangent_dim(self):
        return sum(n - 1 if k == SIMPLEX else n for n, k in self.blocks)

    def tangent_basis(self):
        """Orthonormal basis (columns) of the chart tangent space."""
        cols, i = [], 0
        for n, k in self.blocks:
            if k == SIMPLEX:
                M = np.eye(n) - 1.0 / n
                q, _ = np.linalg.qr(M[:, : n - 1])
                for j in range(n - 1):
                    c = np.zeros(self.dim)
                    c[i:i + n] = q[:, j]
                    cols.append(c)
            else:
                for j in range(n):
                    c = np.zeros(self.dim)
                    c[i + j] = 1.0
                    cols.append(c)
            i += n
        return np.array(cols).T
