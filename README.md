# stratchaos

**Simulate, analyse and control learning dynamics in games.**

When several agents learn at the same time (pricing algorithms, radios, GAN
players, reinforcement-learning agents), the learning process is a nonlinear
dynamical system. It may converge to an equilibrium, cycle forever, or become
chaotic. `stratchaos` is a small, dependency-light Python toolbox that lets you:

* write learning rules as maps: replicator, multiplicative weights (Hedge),
  Boltzmann Q-learning / EWA, fictitious play, gradient play;
* compute **Lyapunov exponents**, **bifurcation diagrams**, fixed points,
  Jacobian eigenvalues and bifurcation types, periods, and the **0–1 test for chaos**;
* **control** learning with non-invasive controllers (inertia, delayed
  feedback, extragradient), including **ANIS**, a new adaptive stabilizer.

It is the research companion of the review paper *Chaos, Cycles, and Stability
in Multi-Agent Learning Dynamics: A Control-Theoretic Survey* and of the
[Strategic Chaos Steps](https://github.com/rcgustilo/strategic-chaos-steps)
teaching app for Android.

## Install

```bash
pip install "git+https://github.com/rcgustilo/stratchaos.git#egg=stratchaos[plot]"
```

Only `numpy` is required; `matplotlib` is needed for plotting.

## Quick start

```python
import numpy as np
import stratchaos as sc

# Two Cournot firms that learn by gradient steps (Nash output q* = 1/3)
game = sc.cournot(a=1, b=1, c=0)
learn = lambda alpha: sc.GradientPlay(game, eta=alpha, proportional=True)

x, _ = sc.find_fixed_point(learn(2.1), [0.3, 0.35])
print(sc.stability(learn(2.1), x))          # eigenvalue -1.1: flip bifurcation at alpha = 2
print(sc.classify(learn(2.7)))              # 'chaotic'
print(sc.lyapunov(learn(2.7)).value)        # about +0.35 per round

res = sc.bifurcation(learn, np.linspace(1.5, 2.85, 500), x0=[0.30, 0.36])
sc.plotting.plot_bifurcation(res)           # diagram + Lyapunov exponent
```

![Cournot route to chaos](docs/figures/cournot_bifurcation.png)

## Stabilise it with ANIS

```python
ctrl = sc.ANIS(learn(2.7))                  # wrap any learning rule
s = ctrl.initial()
for t in range(200):
    s = ctrl.step(s)
print(ctrl.observe(s))                      # -> [0.3333..., 0.3333...]  (the Nash equilibrium)
```

**ANIS (Adaptive Non-Invasive Stabilizer)** identifies the local linearisation
of the learning process online from the learners' own increments (the unknown
equilibrium cancels out), and re-tunes a three-gain controller combining
relaxation, look-ahead and momentum to minimise the predicted closed-loop
spectral radius. Its control terms vanish at every equilibrium, so it changes
stability without changing the equilibrium. See [docs/ANIS.md](docs/ANIS.md)
for the method, pseudo-code, benchmark and limitations.

![ANIS stabilisation](docs/figures/anis_stabilisation.png)

In the benchmark it brought all twelve test systems to equilibrium within 4000
rounds, including chaotic Cournot learning, diverging gradient descent–ascent,
Hamiltonian chaos in two-player RPS, and chaotic Q-learning in random 8×8 games.

## What is inside

| Module | Contents |
|---|---|
| `games` | `MatrixGame`, `ContinuousGame`; presets `rps`, `sato_rps`, `matching_pennies`, `shapley_game`, `random_game` (payoff correlation Γ), `cournot`, `bilinear` |
| `dynamics` | `Replicator` (RK4 in log coordinates), `MultiplicativeWeights`, `BoltzmannQ`, `FictitiousPlay`, `GradientPlay`, `LogisticMap` |
| `analysis` | `simulate`, `lyapunov`, `jacobian`, `find_fixed_point`, `stability`, `detect_period`, `classify`, `bifurcation`, `zero_one_test` |
| `control` | `Relaxation`, `DelayedFeedback`, `Extragradient`, `SpectralController`, `ANIS`, `spectral_design`, `optimal_relaxation` |
| `plotting` | bifurcation diagrams, time series, simplex trajectories, return maps |

All analysis and control runs in *chart coordinates* (centred log-ratio on the
simplex, log for positive actions), so perturbations and controlled steps never
leave the feasible set.

## Examples

```bash
python examples/01_quickstart_logistic.py
python examples/02_cournot_route_to_chaos.py
python examples/03_rps_replicator_vs_mwu.py
python examples/04_anis_stabilisation.py
python benchmarks/run_benchmark.py
```

![Replicator vs MWU](docs/figures/rps_replicator_vs_mwu.png)

## Tests

```bash
pip install -e ".[dev]" && pytest
```

The tests check known results: λ₁ = ln 2 for the logistic map at r = 4, the
Cournot flip at α(a−c) = 2, chaos at α(a−c) = 2.7, divergence of
gradient descent–ascent and convergence of extragradient on `xy`, the optimal
inertia gain κ* = 1 − 1.5/(α(a−c)), and ANIS stabilisation and non-invasiveness.

## Citing

If you use `stratchaos` or ANIS in your research, please cite it (see
`CITATION.cff`):

> R. C. Gustilo, *stratchaos: simulating, analysing and controlling chaos in
> multi-agent learning dynamics*, version 0.1.0, 2026.
> https://github.com/rcgustilo/stratchaos

## License

MIT.
