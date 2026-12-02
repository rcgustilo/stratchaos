"""Quickstart: period doubling and chaos in the logistic map."""
import numpy as np
import matplotlib.pyplot as plt
import stratchaos as sc

res = sc.bifurcation(lambda r: sc.LogisticMap(r), np.linspace(2.5, 4.0, 600), burn=500, keep=150)
ax, lax = sc.plotting.plot_bifurcation(res, xlabel="r", ylabel="long-run x")
plt.tight_layout(); plt.savefig("docs/figures/logistic_bifurcation.png", dpi=200)
print("lambda_1 at r = 4:", sc.lyapunov(sc.LogisticMap(4.0)).value, "(exact: ln 2 = 0.693)")
