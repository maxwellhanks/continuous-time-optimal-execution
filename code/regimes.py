"""Show the effect of regime persistence on inventory retention and excess cost."""
from evaluate import np, plt, blue, red, green, gray, save, OUT, evaluate, N, RHO, grid

fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.18, 2.73))
speeds = np.geomspace(.1, 16, 101)
first = np.array([1 - evaluate(s)[1][0] for s in speeds])
blind = 1 - grid(2, RHO.mean(), N)[1][1]
ax.semilogx(speeds, 100 * first[:, 1], color=red, label="High")
ax.semilogx(speeds, 100 * first[:, 0], color=blue, label="Low")
ax.axhline(100 * blind, color=gray, ls="--", label="Blind")
ax.set(title="A   Optimal first sale", xlabel=r"Switching intensity $\beta$",
       ylabel="Share of order (%)", ylim=(0, 13))
ax.legend(fontsize=8, loc="lower right", ncol=2, columnspacing=.7, handlelength=1.2)

data = np.genfromtxt(OUT / "switching.csv", delimiter=",", names=True, dtype=None, encoding="utf8")
for name, c, marker in [("nominal", blue, "o"), ("mixture", green, "s"), ("blind", gray, "^")]:
    f = data[data["policy"] == name]
    z = np.unique(f["intensity"])
    vals = f["grid_bp"].reshape(len(z), -1)
    bx.semilogx(z, np.median(vals, axis=1), marker=marker, color=c,
                markersize=4, label=name.title(), ls="--" if name == "blind" else "-")
bx.set(title="B   Loss from misspecification", xlabel=r"Switching intensity $\beta$",
       ylabel="Excess cost (bp)", ylim=(-30, 1250))
bx.legend(fontsize=8)
for a in (ax, bx):
    a.set_xticks([.1, .3, 1, 3, 8, 16], labels=["0.1", "0.3", "1", "3", "8", "16"])
save(fig, "regimes")
