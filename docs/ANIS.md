# ANIS: Adaptive Non-Invasive Stabilizer

ANIS is a model-free controller that makes non-convergent multi-agent learning
converge to its equilibrium (Nash or quantal-response) **without moving the
equilibrium**. It treats the learning rule as a black box `F` and needs only the
ability to evaluate a learning step from a given state.

## 1. Setting

Let `z` be the joint learning state in chart coordinates (centred log-ratio for
mixed strategies, log for positive actions, identity otherwise) and let

    g(z) = F(z) - z

be the learning increment. Equilibria of the learning process are exactly the
zeros of `g`. Near an equilibrium `z*`, `g(z) ≈ D (z - z*)` with
`D = ∂F/∂z - I`. Learning is locally stable iff every eigenvalue `μ` of `D`
satisfies `|1 + μ| < 1`. Overshooting (flip bifurcations, chaos) corresponds to
real `μ < -2`; rotation (zero-sum and Hamiltonian games) to `μ` near the
imaginary axis, where no step size can satisfy the condition.

## 2. The controlled update

ANIS applies the three-parameter *spectral controller*

    z(t+1) = z(t) + a · g( z(t) + b · g(z(t)) ) + K · ( z(t) - z(t-1) )

| gain | role | special cases |
|---|---|---|
| `a` | relaxation (step scale) | inertia control: `a = 1 - κ` |
| `b` | look-ahead (extrapolation) | extragradient: `b = a` |
| `K` | momentum / delayed feedback | Pyragas control (`K > 0`), negative momentum (`K < 0`) |

Both control terms vanish at every fixed point (`g(z*) = 0`, `z(t) = z(t-1)`),
so the controller is **non-invasive**: the set of equilibria is unchanged.

Linearising, each eigen-mode `μ` of `D` evolves with characteristic polynomial

    λ² − (1 + a μ (1 + b μ) + K) λ + K = 0 .

The look-ahead term maps `μ` to `μ(1 + bμ)`, which rotates purely imaginary
eigenvalues into the left half-plane: this is what lets ANIS cancel rotation,
which relaxation or momentum alone cannot do.

## 3. The algorithm

```
input : black-box learning step F, window W, update period P, trust radius r
state : z, z_prev, gains (a, b, K) = (a0, 0, 0), data buffer
for t = 0, 1, 2, ...
    g0 ← F(z) − z                         # one learning step
    if b ≠ 0: z_l ← z + b·g0 ; g1 ← F(z_l) − z_l   # look-ahead step
    else:     g1 ← g0
    store (z, g0) and (z_l, g1)
    every P steps:
        # identify the local linearisation from increments; z* cancels
        X ← centred states, Y ← centred increments (last W samples)
        D̂ ← truncated-SVD least squares  Y ≈ X D̂ᵀ  on the excited subspace
        μ ← eigenvalues of D̂ restricted to that subspace
        (a, b, K) ← argmin max_μ ρ( λ² − (1 + aμ(1 + bμ) + K)λ + K )
        adopt the new gains only if the predicted radius is < 1
    Δ ← a·g1 + K·(z − z_prev);  clip ‖Δ‖ ≤ r          # trust region
    z_prev ← z ;  z ← z + Δ
```

Design notes:

* **Equilibrium-free identification.** Regressing centred increments on
  centred states removes the unknown `z*`, so ANIS never needs the equilibrium.
* **Excited-subspace estimation.** Directions the trajectory has not explored
  cannot be identified; truncated SVD excludes them rather than inventing
  eigenvalues near zero.
* **Trust region.** Chaotic learning is far from linear; bounding the step
  keeps the system in the region where the local model is valid. This was
  essential for high-dimensional chaotic Q-learning.
* **Safe adoption.** Gains are updated only when the design predicts
  contraction.

## 4. Benchmark (stratchaos 0.1.0, 4000 rounds, default settings)

Residual `‖F(x) − x‖` at the end of the run; "steps" is the first round at
which ANIS brought the residual below 1e-8.

| System | Open-loop behaviour | Open-loop residual | ANIS residual | Steps to 1e-8 |
|---|---|---|---|---|
| Cournot gradient learning, α(a−c) = 2.7 | chaotic | 1.1e+00 | 3.1e-16 | 37 |
| Cournot, 3 firms, α = 1.9 | fixed point | 6.9e-15 | 0 | 18 |
| Bilinear zero-sum `xy`, GDA η = 0.1 | diverges | 6.2e+07 | 0 | 56 |
| RPS (ε = 0), MWU η = 0.1 | drifts to boundary | 1.3e-01 | 1.9e-16 | 27 |
| RPS (ε = 0.3), MWU η = 0.1 | drifts to boundary | 1.4e-01 | 5.1e-16 | 36 |
| Matching pennies, MWU η = 0.3 | drifts to boundary | 4.2e-01 | 1.6e-16 | 25 |
| Sato RPS (0.5, −0.5), replicator | Hamiltonian chaos | 2.3e-02 | 5.6e-16 | 41 |
| Random 8×8 game, Q-learning (seed 0, β = 20) | chaotic | 1.2e+00 | 2.8e-05 | 2981 |
| Random 8×8 game, Q-learning (seed 1, β = 20) | chaotic | 5.9e-01 | 3.9e-16 | 940 |
| Random 8×8 game, Q-learning (seed 5, β = 50) | chaotic | 5.5e-01 | 3.0e-16 | 325 |
| Already stable: RPS (ε = −0.3), MWU | converges | 4.5e-04 at 400 rounds | 1.8e-16 | 21 |
| Already stable: Cournot α = 1.5 | converges | 3.1e-16 | 3.1e-16 | 37 |

Reproduce with `python benchmarks/run_benchmark.py`.

## 5. Limitations and open questions

* ANIS is a *designer-side* algorithm: it must be able to evaluate the learning
  step at a look-ahead point. Where agents are owned by competing parties, a
  regulator can implement only the subset without look-ahead (`b = 0`), which
  handles overshooting but not rotation.
* Guarantees are local. Global convergence from chaotic initial conditions is
  observed empirically (benchmark above) but not proven; one chaotic
  Q-learning instance (seed 0) converges slowly with a late transient.
* Learning rules with discontinuous best responses (fictitious play) are
  outside the linearisation framework.
* Formal analysis of the closed loop (convergence of the identification,
  robustness to noisy payoff observations) is an open research problem.
