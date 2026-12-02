"""Zero-sum rotation: the replicator cycles, multiplicative weights spirals outward."""
import matplotlib.pyplot as plt
import stratchaos as sc

game = sc.rps(eps=0.0)
fig, axs = plt.subplots(1, 2, figsize=(8, 3.8))
rep = sc.simulate(sc.Replicator(game, dt=0.05), steps=3000)
mwu = sc.simulate(sc.MultiplicativeWeights(game, eta=0.1), steps=1500)
sc.plotting.plot_simplex(rep, ax=axs[0], labels=("Rock", "Paper", "Scissors")); axs[0].set_title("Replicator: closed orbit")
sc.plotting.plot_simplex(mwu, ax=axs[1], labels=("Rock", "Paper", "Scissors")); axs[1].set_title("MWU (eta = 0.1): outward spiral")
plt.tight_layout(); plt.savefig("docs/figures/rps_replicator_vs_mwu.png", dpi=200)
