"""Control of learning dynamics.

All controllers are *non-invasive*: every fixed point of the learning rule is a
fixed point of the controlled system, so equilibria are kept and only their
stability changes. Controllers act in chart coordinates (see ``coords``), so the
controlled state always stays feasible (inside the simplex / positive orthant).

The family implemented here is the three-parameter spectral controller

    z(t+1) = z + a * g(z + b * g(z)) + K * (z - z(t-1)),     g(z) = F(z) - z,

which contains
    inertia / relaxation       (b = 0, K = 0, a = 1 - kappa)
    extragradient look-ahead   (b = 1)
    momentum / delayed feedback (K != 0; K < 0 is "negative momentum")
and ANIS, which tunes (a, b, K) online from data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .coords import Chart, REAL


# ------------------------------------------------------------------ design
def closed_loop_radius(mu, a, b, K):
    """Spectral radius contributed by one open-loop eigenvalue mu of D = J - I.

    For the linearised controller each mode obeys
        lambda^2 - (1 + a*mu*(1 + b*mu) + K) * lambda + K = 0.
    Vectorised over arrays a, b, K (broadcast).
    """
    p = 1 + a * mu * (1 + b * mu) + K
    disc = np.sqrt(p * p - 4 * K + 0j)
    return np.maximum(np.abs((p + disc) / 2), np.abs((p - disc) / 2))


@dataclass
class Design:
    a: float
    b: float
    K: float
    rho: float

    def __repr__(self):
        return f"Design(a={self.a:.4g}, b={self.b:.4g}, K={self.K:.4g}, predicted rho={self.rho:.4g})"


def spectral_design(mus, a_max=None, b_max=1.5, K_range=(-0.6, 0.6), use_lookahead=True,
                    use_momentum=True, refine=400, seed=0):
    """Choose (a, b, K) minimising the closed-loop spectral radius for the given
    open-loop eigenvalues mu of D = J - I (mu = lambda - 1).

    Coarse vectorised grid search followed by random local refinement.
    """
    mus = np.atleast_1d(np.asarray(mus, complex))
    mus = mus[np.abs(mus) > 1e-14]
    if mus.size == 0:
        return Design(1.0, 0.0, 0.0, 1.0)
    scale = np.max(np.abs(mus))
    if a_max is None:
        a_max = max(1.0, 3.0 / scale)
    A = np.geomspace(1e-3 * a_max, a_max, 48)
    Bv = np.linspace(0, b_max / max(scale, 1e-12) if scale < 1 else b_max, 21) if use_lookahead else np.array([0.0])
    Kv = np.linspace(K_range[0], K_range[1], 25) if use_momentum else np.array([0.0])
    a, b, K = np.meshgrid(A, Bv, Kv, indexing="ij")
    R = np.zeros_like(a)
    for m in mus:
        R = np.maximum(R, closed_loop_radius(m, a, b, K))
    i = np.unravel_index(np.argmin(R), R.shape)
    best = np.array([a[i], b[i], K[i]]); bestr = R[i]
    rng = np.random.default_rng(seed)
    step = np.array([0.25 * best[0] + 1e-3, 0.1 * (Bv[-1] + 1e-3), 0.1])
    for _ in range(refine):
        cand = best + step * rng.standard_normal(3)
        cand[0] = np.clip(cand[0], 1e-4, a_max)
        cand[1] = np.clip(cand[1], 0, Bv[-1]) if use_lookahead else 0.0
        cand[2] = np.clip(cand[2], K_range[0], K_range[1]) if use_momentum else 0.0
        r = max(float(closed_loop_radius(m, *cand)) for m in mus)
        if r < bestr:
            best, bestr = cand, r
        else:
            step *= 0.995
    return Design(float(best[0]), float(best[1]), float(best[2]), float(bestr))


def optimal_relaxation(mus):
    """Best pure inertia gain: x <- (1-kappa)F(x) + kappa x. Returns (kappa, rho)."""
    d = spectral_design(mus, a_max=1.0, use_lookahead=False, use_momentum=False)
    return 1.0 - d.a, d.rho


# ------------------------------------------------------------------ controllers
class _Controlled:
    """Wraps a Dynamics; the controlled state is (z, z_prev) in chart coordinates."""

    smooth = True

    def __init__(self, dyn):
        self.dyn = dyn
        self.base_chart = dyn.chart
        n = dyn.chart.dim
        self.chart = Chart([(2 * n, REAL)])
        self._n = n
        self.smooth = dyn.smooth

    def g(self, z):
        ch = self.base_chart
        return ch.tangent_project(ch.to_chart(self.dyn.step(ch.from_chart(z))) - z)

    def initial(self):
        z = self.base_chart.to_chart(self.dyn.initial())
        return np.concatenate([z, z])

    def wrap(self, x):
        """Controlled state from a natural-coordinate state of the base dynamics."""
        z = self.base_chart.to_chart(np.asarray(x, float))
        return np.concatenate([z, z])

    def observe(self, s):
        return self.dyn.observe(self.base_chart.from_chart(s[: self._n]))

    def __call__(self, s):
        return self.step(s)


class SpectralController(_Controlled):
    """Fixed-gain controller z+ = z + a g(z + b g(z)) + K (z - z_prev)."""

    def __init__(self, dyn, a=1.0, b=0.0, K=0.0):
        super().__init__(dyn)
        self.a, self.b, self.K = float(a), float(b), float(K)
        self.name = f"Spectral(a={a:.3g}, b={b:.3g}, K={K:.3g}) on {dyn.name}"

    def step(self, s):
        z, zp = s[: self._n], s[self._n:]
        g0 = self.g(z)
        g1 = self.g(z + self.b * g0) if self.b != 0 else g0
        zn = z + self.a * g1 + self.K * (z - zp)
        return np.concatenate([zn, z])


def Relaxation(dyn, kappa):
    """Inertia control x <- (1 - kappa) F(x) + kappa x (in chart coordinates)."""
    c = SpectralController(dyn, a=1 - kappa)
    c.name = f"Relaxation(kappa={kappa}) on {dyn.name}"
    return c


def DelayedFeedback(dyn, K):
    """Pyragas-type delayed feedback x <- F(x) + K (x - x_prev)."""
    c = SpectralController(dyn, a=1.0, K=K)
    c.name = f"DelayedFeedback(K={K}) on {dyn.name}"
    return c


def Extragradient(dyn, a=1.0):
    """Look-ahead update z <- z + a g(z + a g(z))."""
    c = SpectralController(dyn, a=a, b=a)
    c.name = f"Extragradient(a={a}) on {dyn.name}"
    return c


class ANIS(_Controlled):
    """Adaptive Non-Invasive Stabilizer.

    ANIS treats the learning rule F as a black box. Every step it evaluates the
    learning increment g(z) = F(z) - z (and the look-ahead increment), stores
    the pairs (z, g), and every ``update_every`` steps it

      1. estimates the open-loop linearisation D = dF/dz - I by ridge least
         squares on increments:  g_i - g_j  ~  D (z_i - z_j)   (the unknown
         equilibrium cancels, so no knowledge of x* is needed);
      2. computes the eigenvalues mu of the estimate;
      3. re-designs (a, b, K) with ``spectral_design`` to minimise the
         predicted closed-loop spectral radius;

    and applies z+ = z + a g(z + b g(z)) + K (z - z_prev). Because both control
    terms vanish at any fixed point, equilibria are never moved.

    Attributes after running: ``log`` holds (t, a, b, K, predicted_rho).
    """

    def __init__(self, dyn, window=40, update_every=10, ridge=1e-8, a0=0.3,
                 use_lookahead=True, use_momentum=True, max_step=0.05, rank_tol=1e-6, freeze_tol=1e-10):
        super().__init__(dyn)
        self.rank_tol = float(rank_tol)
        self.freeze_tol = float(freeze_tol)
        self.window, self.update_every, self.ridge = int(window), int(update_every), float(ridge)
        self.a, self.b, self.K = float(a0), 0.0, 0.0
        self.use_lookahead, self.use_momentum = use_lookahead, use_momentum
        self.max_step = max_step
        self.Z, self.G = [], []
        self.t = 0
        self.log = []
        self.name = f"ANIS on {dyn.name}"

    def reset(self):
        self.Z, self.G, self.t, self.log = [], [], 0, []
        self.a, self.b, self.K = 0.3, 0.0, 0.0

    def _estimate(self):
        """Truncated least squares for D on the excited subspace.

        Directions the trajectory has not explored cannot be identified; they
        are excluded (their eigenvalues are returned as neither stabilising
        nor destabilising information). Returns the eigenvalues of D restricted
        to the excited subspace.
        """
        Z = np.array(self.Z[-self.window:]); G = np.array(self.G[-self.window:])
        Bm = self.base_chart.tangent_basis()
        X = (Z - Z.mean(0)) @ Bm
        Y = (G - G.mean(0)) @ Bm
        scale = np.max(np.abs(X)) if X.size else 0.0
        if not np.isfinite(scale) or scale < 1e-150:
            return np.array([])          # already at rest: nothing to identify
        X, Y = X / scale, Y / scale      # D is scale invariant; avoids underflow
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        if S.size == 0 or S[0] == 0:
            return np.array([])
        keep = S > self.rank_tol * S[0]
        Ur, Sr, Vr = U[:, keep], S[keep], Vt[keep].T
        Sinv = Sr / (Sr ** 2 + self.ridge * Sr[0] ** 2)
        Dt = Vr @ (Sinv[:, None] * (Ur.T @ Y))      # D^T (m x m), minimal norm
        D = Dt.T
        Dsub = Vr.T @ D @ Vr
        return np.linalg.eigvals(Dsub)

    def step(self, s):
        z, zp = s[: self._n], s[self._n:]
        g0 = self.g(z)
        self.Z.append(z.copy()); self.G.append(g0.copy())
        if self.b != 0:
            zl = z + self.b * g0
            g1 = self.g(zl)
            self.Z.append(zl.copy()); self.G.append(g1.copy())
        else:
            g1 = g0
        self.t += 1
        if np.linalg.norm(g0) > self.freeze_tol and self.t % self.update_every == 0 and len(self.Z) >= max(6, self.base_chart.tangent_dim() + 2):
            mus = self._estimate()
            if mus.size:
                mus = mus[np.abs(mus) > 1e-4 * np.max(np.abs(mus))]
            if mus.size:
                d = spectral_design(mus, use_lookahead=self.use_lookahead, use_momentum=self.use_momentum,
                                    refine=150, seed=self.t)
                if d.rho < 0.9999:          # only adopt designs predicted to contract
                    self.a, self.b, self.K = d.a, d.b, d.K
                self.log.append((self.t, d.a, d.b, d.K, d.rho))
        dz = self.a * g1 + self.K * (z - zp)
        if self.max_step is not None:
            nrm = np.linalg.norm(dz)
            if nrm > self.max_step:
                dz *= self.max_step / nrm
        return np.concatenate([z + dz, z])
