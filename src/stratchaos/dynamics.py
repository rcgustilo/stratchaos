"""Learning rules written as discrete-time dynamical systems x(t+1) = F(x(t)).

Every class exposes
    step(x)          -> next state (natural coordinates)
    initial()        -> a default starting state
    chart            -> coordinate chart used by analysis and control
    observe(x)       -> strategies (for rules whose internal state is not a strategy)
"""
from __future__ import annotations

import numpy as np

from .coords import Chart, SIMPLEX, POSITIVE, REAL
from .games import MatrixGame, ContinuousGame


class Dynamics:
    chart: Chart
    name = "dynamics"
    smooth = True  # False for rules with discontinuous best responses

    def step(self, x):
        raise NotImplementedError

    def initial(self):
        raise NotImplementedError

    def observe(self, x):
        return x

    def __call__(self, x):
        return self.step(x)

    def __repr__(self):
        return f"<{self.name}>"


def _softmax(v):
    e = np.exp(v - v.max())
    return e / e.sum()


# --------------------------------------------------------------- toy maps
class LogisticMap(Dynamics):
    """x(t+1) = r x (1 - x): the teaching example for period doubling."""

    def __init__(self, r=3.9):
        self.r = float(r)
        self.chart = Chart([(1, REAL)])
        self.name = f"LogisticMap(r={r})"

    def step(self, x):
        return self.r * x * (1 - x)

    def initial(self):
        return np.array([0.3])


# --------------------------------------------------------------- finite games
class _FiniteGameDynamics(Dynamics):
    def __init__(self, game: MatrixGame):
        self.game = game
        self.chart = Chart([(n, SIMPLEX) for n in game.sizes])

    def initial(self):
        rng = np.random.default_rng(0)
        parts = []
        for n in self.game.sizes:
            w = 1.0 + 0.6 * rng.random(n)
            parts.append(w / w.sum())
        return np.concatenate(parts)


class Replicator(_FiniteGameDynamics):
    """Replicator dynamics dx_i/dt = x_i[(payoff)_i - average], integrated with RK4.

    Integration runs in log coordinates, which is exact on the simplex and
    stable near its boundary. One call to ``step`` advances time by ``dt``.
    """

    def __init__(self, game, dt=0.05, substeps=1):
        super().__init__(game)
        self.dt, self.substeps = float(dt), int(substeps)
        self.name = f"Replicator(dt={dt}) on {game.name}"

    def _field(self, u):
        xs = [_softmax(b) for b in self.game.split(u)]
        x = np.concatenate(xs)
        out = []
        for xb, p in zip(xs, self.game.action_payoffs(x)):
            out.append(p - xb @ p)
        return np.concatenate(out)

    def step(self, x):
        u = np.log(np.maximum(x, 1e-300))
        h = self.dt / self.substeps
        for _ in range(self.substeps):
            k1 = self._field(u)
            k2 = self._field(u + h / 2 * k1)
            k3 = self._field(u + h / 2 * k2)
            k4 = self._field(u + h * k3)
            u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return np.concatenate([_softmax(b) for b in self.game.split(u)])


class MultiplicativeWeights(_FiniteGameDynamics):
    """Multiplicative weights / Hedge: x_i <- x_i exp(eta u_i) / Z (simultaneous updates)."""

    def __init__(self, game, eta=0.1):
        super().__init__(game)
        self.eta = float(eta)
        self.name = f"MWU(eta={eta}) on {game.name}"

    def step(self, x):
        xs = self.game.split(x)
        pay = self.game.action_payoffs(x)
        out = []
        for xb, p in zip(xs, pay):
            w = np.log(np.maximum(xb, 1e-300)) + self.eta * p
            out.append(_softmax(w))
        return np.concatenate(out)


class BoltzmannQ(_FiniteGameDynamics):
    """Expected (mean-field) Q-learning with Boltzmann exploration.

    Q <- (1 - alpha) Q + alpha * payoff,   x = softmax(beta * Q).
    alpha is the learning rate / memory loss, beta the intensity of choice.
    This is the deterministic limit of experience-weighted attraction learning
    studied by Sato & Crutchfield (2003) and Galla & Farmer (2013).
    The state is the vector of Q-values; ``observe`` returns the strategies.
    """

    def __init__(self, game, alpha=0.1, beta=5.0):
        self.game = game
        self.alpha, self.beta = float(alpha), float(beta)
        self.chart = Chart([(sum(game.sizes), REAL)])
        self.name = f"BoltzmannQ(alpha={alpha}, beta={beta}) on {game.name}"

    def observe(self, Q):
        return np.concatenate([_softmax(self.beta * b) for b in self.game.split(Q)])

    def step(self, Q):
        x = self.observe(Q)
        pay = np.concatenate(self.game.action_payoffs(x))
        return (1 - self.alpha) * Q + self.alpha * pay

    def initial(self):
        rng = np.random.default_rng(0)
        return 0.1 * rng.standard_normal(sum(self.game.sizes))


class FictitiousPlay(Dynamics):
    """Classical fictitious play. State = (empirical frequencies, round counter).

    Non-smooth (best responses jump), so Lyapunov exponents are not meaningful;
    use it for simulation and cycle analysis only.
    """

    smooth = False

    def __init__(self, game: MatrixGame):
        if game.symmetric:
            raise ValueError("fictitious play needs a two-player game")
        self.game = game
        n = sum(game.sizes)
        self.chart = Chart([(game.sizes[0], SIMPLEX), (game.sizes[1], SIMPLEX), (1, POSITIVE)])
        self.name = f"FictitiousPlay on {game.name}"
        self._n = n

    def initial(self):
        m, k = self.game.sizes
        x = np.zeros(m); x[0] = 1
        y = np.zeros(k); y[min(1, k - 1)] = 1
        return np.concatenate([x * 0.999 + 0.001 / m, y * 0.999 + 0.001 / k, [1.0]])

    def observe(self, s):
        return s[: self._n]

    def step(self, s):
        m = self.game.sizes[0]
        x, y, t = s[:m], s[m:self._n], s[self._n]
        a = np.argmax(self.game.A @ y)
        b = np.argmax(self.game.B.T @ x)
        ex = np.zeros_like(x); ex[a] = 1
        ey = np.zeros_like(y); ey[b] = 1
        x = (t * x + ex) / (t + 1)
        y = (t * y + ey) / (t + 1)
        return np.concatenate([x, y, [t + 1]])


# --------------------------------------------------------------- continuous games
class GradientPlay(Dynamics):
    """Simultaneous gradient play x <- x + eta * omega(x).

    With ``proportional=True`` the step is scaled by the current action,
    x <- x + eta * x * omega(x): the 'bounded rationality' rule of nonlinear
    oligopoly theory, which keeps positive actions positive.
    """

    def __init__(self, game: ContinuousGame, eta=0.1, proportional=False):
        self.game = game
        self.eta = float(eta)
        self.proportional = bool(proportional)
        kind = POSITIVE if (game.positive and proportional) else REAL
        self.chart = Chart([(game.dim, kind)])
        self.name = f"GradientPlay(eta={eta}{', proportional' if proportional else ''}) on {game.name}"

    def step(self, x):
        g = self.game.omega(x)
        return x + self.eta * (x * g if self.proportional else g)

    def initial(self):
        return self.game.x0.copy()
