"""ANIS: adaptive non-invasive stabilisation of four non-convergent learning systems."""
import numpy as np
import matplotlib.pyplot as plt
import stratchaos as sc

cases = [
    ("Cournot learning, chaotic ($\\alpha(a-c)=2.7$)", sc.GradientPlay(sc.cournot(), 2.7, proportional=True)),
    ("Zero-sum $xy$, gradient descent-ascent", sc.GradientPlay(sc.bilinear(), 0.1)),
    ("Sato RPS, replicator (Hamiltonian chaos)", sc.Replicator(sc.sato_rps(0.5, -0.5), dt=0.1)),
    ("Random 8x8 game, Q-learning (chaotic)", sc.BoltzmannQ(sc.random_game(8, -0.8, seed=5), 0.3, 50)),
]

def residual(ctrl, steps=1500):
    s, r = ctrl.initial(), []
    for _ in range(steps):
        s = ctrl.step(s)
        r.append(np.linalg.norm(ctrl.g(s[: ctrl._n])))
    return np.array(r)

fig, axs = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
for ax, (title, dyn) in zip(axs.ravel(), cases):
    ax.semilogy(np.maximum(residual(sc.SpectralController(dyn)), 1e-17), lw=0.8, color="C3", label="uncontrolled learning")
    ax.semilogy(np.maximum(residual(sc.ANIS(dyn)), 1e-17), lw=1.2, color="C0", label="with ANIS")
    ax.set_title(title, fontsize=9); ax.set_ylim(1e-17, 1e4)
for ax in axs[1]:
    ax.set_xlabel("round t")
for ax in axs[:, 0]:
    ax.set_ylabel(r"learning residual $\|F(x)-x\|$")
axs[0, 0].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig("docs/figures/anis_stabilisation.png", dpi=200)
