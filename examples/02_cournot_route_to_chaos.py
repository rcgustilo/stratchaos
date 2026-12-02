"""Gradient learning in a Cournot duopoly: flip at alpha(a-c) = 2, then chaos."""
import numpy as np
import matplotlib.pyplot as plt
import stratchaos as sc

game = sc.cournot(a=1, b=1, c=0)            # Nash output q* = 1/3
build = lambda alpha: sc.GradientPlay(game, eta=alpha, proportional=True)

# 1) analytical anchor: eigenvalues at the Nash point
for alpha in (1.9, 2.1):
    x, _ = sc.find_fixed_point(build(alpha), [0.3, 0.35])
    st = sc.stability(build(alpha), x)
    print(f"alpha={alpha}: eigenvalues {np.round(st.eigenvalues.real, 3)}, stable={st.stable}, {st.bifurcation_type}")

# 2) global picture
res = sc.bifurcation(build, np.linspace(1.5, 2.85, 500), burn=800, keep=200, x0=[0.30, 0.36])
ax, lax = sc.plotting.plot_bifurcation(res, xlabel=r"$\alpha(a-c)$", ylabel=r"long-run $q_1$")
for a_ in (ax, lax):
    a_.axvline(2, color="gray", ls=":", lw=0.8)
plt.tight_layout(); plt.savefig("docs/figures/cournot_bifurcation.png", dpi=200)
print("behaviour at alpha = 2.7:", sc.classify(build(2.7)))
