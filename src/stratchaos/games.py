"""Games: finite (matrix) games and continuous games, with ready-made presets."""
from __future__ import annotations

import numpy as np


class MatrixGame:
    """A finite game in normal form.

    * ``MatrixGame(A)`` with ``symmetric=True``: one population playing itself;
      the payoff of pure action ``i`` against mixed strategy ``x`` is ``(A x)_i``.
    * ``MatrixGame(A, B)``: two players. ``A[i, j]`` / ``B[i, j]`` are the row /
      column player's payoffs when row plays ``i`` and column plays ``j``.
    """

    def __init__(self, A, B=None, symmetric=False, name="game"):
        self.A = np.asarray(A, float)
        self.symmetric = bool(symmetric)
        if self.symmetric:
            if self.A.shape[0] != self.A.shape[1]:
                raise ValueError("a symmetric game needs a square matrix")
            self.B = None
        else:
            self.B = np.asarray(-self.A if B is None else B, float)
            if self.B.shape != self.A.shape:
                raise ValueError("A and B must have the same shape")
        self.name = name

    @property
    def sizes(self):
        return [self.A.shape[0]] if self.symmetric else [self.A.shape[0], self.A.shape[1]]

    def split(self, x):
        if self.symmetric:
            return [x]
        n = self.A.shape[0]
        return [x[:n], x[n:]]

    def action_payoffs(self, x):
        """Payoff of every pure action of every player, given the mixed profile x."""
        if self.symmetric:
            return [self.A @ x]
        px, py = self.split(x)
        return [self.A @ py, self.B.T @ px]

    def uniform(self):
        return np.concatenate([np.full(n, 1.0 / n) for n in self.sizes])


class ContinuousGame:
    """A game with real-valued actions, described by its pseudo-gradient.

    ``omega(x)`` returns the stacked vector of each player's payoff derivative
    with respect to its own action(s): the game vector field.
    """

    def __init__(self, omega, dim, x0, positive=False, name="continuous game"):
        self.omega = omega
        self.dim = int(dim)
        self.x0 = np.asarray(x0, float)
        self.positive = bool(positive)
        self.name = name


# ----------------------------------------------------------------- presets
def rps(eps=0.0):
    """Single-population Rock-Paper-Scissors: win +1, lose -1, tie eps."""
    A = np.array([[eps, -1, 1], [1, eps, -1], [-1, 1, eps]], float)
    return MatrixGame(A, symmetric=True, name=f"RPS(eps={eps})")


def sato_rps(eps_x=0.5, eps_y=-0.5):
    """Two-player RPS of Sato, Akiyama & Farmer (PNAS 2002).

    Each player's matrix is written from its own point of view; the column
    player's matrix is transposed into the standard bimatrix convention.
    """
    Ax = np.array([[eps_x, -1, 1], [1, eps_x, -1], [-1, 1, eps_x]], float)
    By = np.array([[eps_y, -1, 1], [1, eps_y, -1], [-1, 1, eps_y]], float)
    return MatrixGame(Ax, By.T, name=f"Sato RPS({eps_x}, {eps_y})")


def matching_pennies():
    A = np.array([[1, -1], [-1, 1]], float)
    return MatrixGame(A, -A, name="Matching pennies")


def shapley_game():
    """Shapley's (1964) 3x3 game, where fictitious play cycles forever."""
    A = np.eye(3)
    B = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
    return MatrixGame(A, B, name="Shapley 1964")


def random_game(n=10, gamma=-0.7, seed=None):
    """Random two-player n x n game with payoff correlation gamma (Galla & Farmer 2013).

    gamma = -1 is zero-sum, gamma = 0 uncorrelated, gamma = +1 common interest.
    """
    rng = np.random.default_rng(seed)
    g = float(np.clip(gamma, -1, 1))
    z1 = rng.standard_normal((n, n))
    z2 = rng.standard_normal((n, n))
    a = z1
    b = g * z1 + np.sqrt(max(0.0, 1 - g * g)) * z2
    # B[i, j] is the column player's payoff when row plays i and column plays j
    return MatrixGame(a, b, name=f"random({n}, gamma={gamma})")


def cournot(a=1.0, b=1.0, c=0.0, n_firms=2):
    """Cournot oligopoly with linear demand p = a - b * sum(q) and unit cost c."""
    def omega(q):
        Q = q.sum()
        return a - c - b * Q - b * q
    qstar = (a - c) / (b * (n_firms + 1))
    x0 = np.full(n_firms, qstar) * np.linspace(0.9, 1.08, n_firms)
    g = ContinuousGame(omega, n_firms, x0, positive=True, name=f"Cournot(n={n_firms})")
    g.nash = np.full(n_firms, qstar)
    return g


def bilinear():
    """Zero-sum game f(x, y) = x*y: player 1 minimizes over x, player 2 maximizes over y."""
    def omega(z):
        x, y = z
        return np.array([-y, x])
    g = ContinuousGame(omega, 2, [1.0, 1.0], positive=False, name="Bilinear x*y")
    g.nash = np.zeros(2)
    return g
