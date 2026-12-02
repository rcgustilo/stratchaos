"""Matplotlib helpers (matplotlib is an optional dependency)."""
from __future__ import annotations

import numpy as np


def _plt():
    import matplotlib.pyplot as plt
    return plt


def plot_bifurcation(res, ax=None, lyap_ax=None, xlabel=None, ylabel="long-run state",
                     max_points=200, markersize=0.4, color="k"):
    """Bifurcation diagram and, if available, the Lyapunov exponent below it."""
    plt = _plt()
    if ax is None:
        if res.lyapunov is not None:
            fig, (ax, lyap_ax) = plt.subplots(2, 1, sharex=True, figsize=(6, 5))
        else:
            fig, ax = plt.subplots(figsize=(6, 3.5))
    for p, pts in zip(res.params, res.points):
        if len(pts):
            pts = pts[-max_points:]
            ax.plot(np.full(len(pts), p), pts, ",", color=color, ms=markersize, alpha=0.6)
    ax.set_ylabel(ylabel)
    if lyap_ax is not None and res.lyapunov is not None:
        lyap_ax.plot(res.params, res.lyapunov, lw=0.9)
        lyap_ax.axhline(0, color="r", lw=0.7, ls="--")
        lyap_ax.set_ylabel(r"$\lambda_1$")
        lyap_ax.set_xlabel(xlabel or res.label)
    else:
        ax.set_xlabel(xlabel or res.label)
    return ax, lyap_ax


def plot_series(traj, ax=None, labels=None, xlabel="t", ylabel="state"):
    plt = _plt()
    ax = ax or plt.subplots(figsize=(6, 3))[1]
    traj = np.asarray(traj)
    for k in range(traj.shape[1]):
        ax.plot(traj[:, k], lw=0.9, label=None if labels is None else labels[k])
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if labels is not None:
        ax.legend(frameon=False, fontsize=8)
    return ax


def plot_simplex(traj, ax=None, labels=("1", "2", "3"), color="C0", lw=0.8):
    """Trajectory of a 3-action mixed strategy on the triangle."""
    plt = _plt()
    ax = ax or plt.subplots(figsize=(4.2, 3.8))[1]
    traj = np.asarray(traj)[:, :3]
    V = np.array([[0.5, np.sqrt(3) / 2], [0, 0], [1, 0]])
    P = traj @ V
    tri = np.vstack([V, V[:1]])
    ax.plot(tri[:, 0], tri[:, 1], "k-", lw=0.8)
    ax.plot(P[:, 0], P[:, 1], color=color, lw=lw)
    ax.plot(*P[0], "o", color="C1", ms=4)
    ax.plot(*(np.full(3, 1 / 3) @ V), "o", color="C2", ms=4)
    for v, lab, off in zip(V, labels, [(0, 0.04), (-0.05, -0.05), (0.02, -0.05)]):
        ax.text(v[0] + off[0], v[1] + off[1], lab, ha="center")
    ax.set_aspect("equal"); ax.axis("off")
    return ax


def plot_return_map(series, ax=None, lag=1, **kw):
    plt = _plt()
    ax = ax or plt.subplots(figsize=(3.6, 3.4))[1]
    s = np.ravel(series)
    ax.plot(s[:-lag], s[lag:], ".", ms=kw.pop("ms", 2), **kw)
    ax.set_xlabel("x(t)"); ax.set_ylabel(f"x(t+{lag})")
    return ax
