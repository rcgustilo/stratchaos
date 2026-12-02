"""Simulation and analysis: trajectories, Lyapunov exponents, bifurcation diagrams,
fixed points and their stability, period detection and the 0-1 test for chaos."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ----------------------------------------------------------------- simulation
def simulate(dyn, steps=1000, x0=None, burn=0, observe=True):
    """Iterate ``dyn``; returns an array (steps, dim). Rows after divergence are NaN."""
    with np.errstate(all="ignore"):
        return _simulate(dyn, steps, x0, burn, observe)


def _simulate(dyn, steps, x0, burn, observe):
    """Iterate ``dyn`` and return an array of shape (steps, dim).

    Rows after a divergence (non-finite state) are NaN.
    """
    x = dyn.initial() if x0 is None else np.asarray(x0, float)
    for _ in range(burn):
        x = dyn.step(x)
    first = dyn.observe(x) if observe else x
    out = np.full((steps, np.size(first)), np.nan)
    for t in range(steps):
        out[t] = dyn.observe(x) if observe else x
        x = dyn.step(x)
        if not np.all(np.isfinite(x)):
            break
    return out


# ----------------------------------------------------------------- Lyapunov
@dataclass
class LyapunovResult:
    value: float
    history: np.ndarray
    diverged: bool = False

    def __float__(self):
        return float(self.value)

    def __repr__(self):
        return f"LyapunovResult(value={self.value:.4g}, diverged={self.diverged})"


def lyapunov(dyn, x0=None, steps=4000, burn=1000, d0=1e-8, seed=0, bound=1e6):
    """Largest Lyapunov exponent per step (Benettin two-trajectory method).

    Runs in chart coordinates so perturbations stay feasible. Returns a
    ``LyapunovResult``; inspect ``history`` to check that the estimate settled.
    """
    with np.errstate(all="ignore"):
        return _lyapunov(dyn, x0, steps, burn, d0, seed, bound)


def _lyapunov(dyn, x0, steps, burn, d0, seed, bound):
    """Largest Lyapunov exponent per step (Benettin two-trajectory method).

    The computation runs in the dynamics' chart coordinates, so perturbations
    stay inside the simplex / positive orthant. Returns a ``LyapunovResult``
    with the running estimate in ``history`` (check that it has settled).
    """
    ch = dyn.chart
    x = dyn.initial() if x0 is None else np.asarray(x0, float)
    for _ in range(burn):
        x = dyn.step(x)
        if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > bound:
            return LyapunovResult(np.nan, np.array([]), True)
    rng = np.random.default_rng(seed)
    z = ch.to_chart(x)
    v = ch.tangent_project(rng.standard_normal(z.size))
    v /= np.linalg.norm(v)
    w = z + d0 * v
    total, hist = 0.0, np.empty(steps)
    for t in range(steps):
        xz = dyn.step(ch.from_chart(z))
        xw = dyn.step(ch.from_chart(w))
        if not (np.all(np.isfinite(xz)) and np.all(np.isfinite(xw))) or np.max(np.abs(xz)) > bound:
            return LyapunovResult(np.nan, hist[:t], True)
        z = ch.to_chart(xz)
        dz = ch.tangent_project(ch.to_chart(xw) - z)
        dist = np.linalg.norm(dz)
        if dist == 0:
            dz = ch.tangent_project(rng.standard_normal(z.size)); dist_eff = 1e-300
            dz /= np.linalg.norm(dz)
            w = z + d0 * dz
            total += np.log(dist_eff / d0)
        else:
            total += np.log(dist / d0)
            w = z + dz * (d0 / dist)
        hist[t] = total / (t + 1)
    return LyapunovResult(hist[-1], hist, False)


# ----------------------------------------------------------------- Jacobians
def jacobian(dyn, x, h=1e-6):
    """Jacobian of the map in chart coordinates, restricted to the tangent space.

    Returns an (m x m) matrix where m is the tangent dimension (simplex blocks
    lose one dimension). Eigenvalues are coordinate-independent at fixed points.
    """
    ch = dyn.chart
    B = ch.tangent_basis()
    z = ch.to_chart(np.asarray(x, float))
    cols = []
    for j in range(B.shape[1]):
        zp = ch.to_chart(dyn.step(ch.from_chart(z + h * B[:, j])))
        zm = ch.to_chart(dyn.step(ch.from_chart(z - h * B[:, j])))
        cols.append(B.T @ ch.tangent_project(zp - zm) / (2 * h))
    return np.array(cols).T


def find_fixed_point(dyn, x0=None, tol=1e-12, max_iter=100):
    """Newton's method on F(x) - x in chart coordinates. Returns (x*, converged)."""
    ch = dyn.chart
    B = ch.tangent_basis()
    x = dyn.initial() if x0 is None else np.asarray(x0, float)
    z = ch.to_chart(x)
    for _ in range(max_iter):
        r = B.T @ ch.tangent_project(ch.to_chart(dyn.step(ch.from_chart(z))) - z)
        if np.linalg.norm(r) < tol:
            return ch.from_chart(z), True
        J = jacobian(dyn, ch.from_chart(z)) - np.eye(B.shape[1])
        try:
            dc = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            dc = np.linalg.lstsq(J, -r, rcond=None)[0]
        z = z + B @ dc
    return ch.from_chart(z), False


@dataclass
class Stability:
    eigenvalues: np.ndarray
    spectral_radius: float
    stable: bool
    bifurcation_type: str


def stability(dyn, x):
    """Eigenvalues of the Jacobian at x and the type of the nearest instability."""
    ev = np.linalg.eigvals(jacobian(dyn, x))
    rho = float(np.max(np.abs(ev))) if ev.size else 0.0
    k = int(np.argmax(np.abs(ev))) if ev.size else 0
    lead = ev[k] if ev.size else 0
    if abs(np.imag(lead)) > 1e-9:
        kind = "Neimark-Sacker (complex pair)"
    elif np.real(lead) < 0:
        kind = "flip / period-doubling (lambda = -1)"
    else:
        kind = "fold / transcritical / pitchfork (lambda = +1)"
    return Stability(ev, rho, rho < 1, kind)


# ----------------------------------------------------------------- periodicity
def detect_period(series, max_period=64, tol=1e-6):
    """Smallest p with x(t+p) = x(t) over the tail of the series (None if none)."""
    s = np.asarray(series, float)
    s = s.reshape(len(s), -1)
    if not np.all(np.isfinite(s)):
        return None
    tail = s[-(2 * max_period + 2):]
    for p in range(1, max_period + 1):
        if np.max(np.abs(tail[p:] - tail[:-p])) < tol * (1 + np.max(np.abs(tail))):
            return p
    return None


def classify(dyn, x0=None, burn=2000, steps=3000):
    """Label the long-run behaviour: fixed point, period-p, chaotic, quasi-periodic or diverged."""
    traj = simulate(dyn, steps=600, x0=x0, burn=burn, observe=False)
    if not np.all(np.isfinite(traj)) or np.max(np.abs(traj)) > 1e6:
        return "diverged"
    # learning that drifts to the edge of the simplex (heteroclinic cycles)
    i = 0
    for n, kind in dyn.chart.blocks:
        if kind == "simplex" and np.min(traj[-200:, i:i + n]) < 1e-6:
            return "drifts to the simplex boundary"
        i += n
    p = detect_period(traj)
    if p == 1:
        return "fixed point"
    if p is not None:
        return f"period-{p}"
    if not dyn.smooth:
        return "non-periodic (non-smooth rule)"
    le = lyapunov(dyn, x0=traj[-1], steps=steps, burn=0)
    if le.diverged:
        return "diverged"
    return "chaotic" if le.value > 1e-3 else "quasi-periodic / neutral"


# ----------------------------------------------------------------- bifurcations
@dataclass
class BifurcationResult:
    params: np.ndarray
    points: list = field(default_factory=list)
    lyapunov: np.ndarray | None = None
    label: str = "parameter"


def bifurcation(build, params, observable=None, burn=500, keep=200, x0=None,
                lyap=True, lyap_steps=1500, follow=False):
    """Sweep a parameter and record the attractor (and largest Lyapunov exponent).

    build      : function param -> Dynamics
    observable : function state -> float (default: first observed coordinate)
    follow     : start each run from the previous attractor (numerical continuation)
    """
    obs = observable or (lambda s: float(np.ravel(s)[0]))
    params = np.asarray(params, float)
    pts, les = [], np.full(params.size, np.nan)
    state = x0
    for i, p in enumerate(params):
        dyn = build(p)
        start = state if (follow and state is not None) else x0
        traj = simulate(dyn, steps=keep, x0=start, burn=burn, observe=False)
        ok = np.all(np.isfinite(traj))
        if ok:
            pts.append(np.array([obs(dyn.observe(s)) for s in traj]))
            state = traj[-1]
            if lyap and dyn.smooth:
                r = lyapunov(dyn, x0=traj[-1], steps=lyap_steps, burn=0)
                les[i] = r.value
        else:
            pts.append(np.array([]))
            state = None
    return BifurcationResult(params, pts, les if lyap else None)


# ----------------------------------------------------------------- 0-1 test
def zero_one_test(series, n_c=100, seed=0):
    """Gottwald-Melbourne 0-1 test (correlation method). Returns K in [0, 1]:
    near 0 for regular dynamics, near 1 for chaotic dynamics."""
    phi = np.asarray(series, float).ravel()
    phi = phi[np.isfinite(phi)]
    N = phi.size
    ncut = N // 10
    rng = np.random.default_rng(seed)
    cs = rng.uniform(np.pi / 5, 4 * np.pi / 5, n_c)
    j = np.arange(1, N + 1)
    Ks = []
    for c in cs:
        p = np.cumsum(phi * np.cos(j * c))
        q = np.cumsum(phi * np.sin(j * c))
        n = np.arange(1, ncut + 1)
        M = np.array([np.mean((p[k:] - p[:-k]) ** 2 + (q[k:] - q[:-k]) ** 2) for k in n])
        D = M - (phi.mean() ** 2) * (1 - np.cos(n * c)) / (1 - np.cos(c))
        Ks.append(np.corrcoef(n, D)[0, 1])
    return float(np.median(Ks))
