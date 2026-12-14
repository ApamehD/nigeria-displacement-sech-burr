"""Figures (black and white, as JIRSS requires). Writes figures/fig1_shapes.png,
figures/fig2_fit.png and figures/fig3_tail.png at 5.5 in wide (the JIRSS text width), 400 dpi."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lcl                                           # noqa: E402

HELPERS = False
plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "pdf.fonttype": 42, "ps.fonttype": 42})

FIG = os.path.join(HERE, "..", "figures")
OUT = os.path.join(HERE, "..", "output")
os.makedirs(FIG, exist_ok=True)
A = json.load(open(os.path.join(OUT, "app_results.json")))
Z = np.load(os.path.join(OUT, "app_arrays.npz"))
x = np.sort(Z["x"])
n = len(x)
th = {m["model"]: list(m["theta"].values()) for m in A["models"]}
STY = [dict(color="black", ls="-"), dict(color="black", ls="--"), dict(color="0.45", ls="-"),
       dict(color="black", ls=":"), dict(color="0.45", ls="-.")]


def letter(ax, s):
    if HELPERS:
        panel_letter(ax, s)
    else:
        ax.text(-0.16, 1.03, s, transform=ax.transAxes, fontweight="bold")


def check(fig, path):
    if HELPERS:
        r = render_check(fig, final_width_in=6.3, min_pt=6.5)
        print(os.path.basename(path), {k: v for k, v in r.items() if v})


# ---------------------------------------------------------------- Figure 1: shapes
# Methods: fig1_shapes.png
# 1. Density and hazard of the sech-Burr (SB) distribution computed from its closed form.
# 2. Scale fixed at sigma = 1; alpha and beta varied to show the shapes in Proposition 3.
fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.4))
xs = np.linspace(1e-4, 4, 800)
pars = [(0.5, 2.0), (1.0, 1.0), (2.0, 3.0), (1.0, 0.45), (3.0, 0.8)]
for (a, b), st in zip(pars, STY):
    lab = rf"$\alpha$={a:g}, $\beta$={b:g}"
    axs[0].plot(xs, np.exp(lcl.sb_logpdf(xs, a, 1.0, b)), lw=1.2, label=lab, **st)
    axs[1].plot(xs, np.exp(lcl.sb_logpdf(xs, a, 1.0, b) - lcl.sb_logsf(xs, a, 1.0, b)), lw=1.2, label=lab, **st)
axs[0].set(xlabel="x", ylabel="Density f(x)", ylim=(0, 1.6), title="Density")
axs[1].set(xlabel="x", ylabel="Hazard h(x)", ylim=(0, 3.0), title="Hazard")
axs[0].legend(frameon=False, loc="upper right")
for ax, s in zip(axs, "ab"):
    ax.margins(x=0.02)
    letter(ax, s)
fig.tight_layout()
p = os.path.join(FIG, "fig1_shapes.png")
fig.savefig(p, dpi=400)
check(fig, p)
plt.close(fig)

# ---------------------------------------------------------------- Figure 2: fit to the data
# Methods: fig2_fit.png
# 1. 346 IDMC recommended displacement figures for Nigeria, March 2025 to December 2026.
# 2. Models fitted by maximum likelihood (sech-Burr, Burr XII, lognormal).
# 3. (a) histogram of log10 size with fitted densities on the log10 scale;
#    (b) empirical survival function (plotting positions i/(n+1)) and fitted survival, log-log axes.
fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.6))
lx = np.log10(x)
axs[0].hist(lx, bins=np.arange(0.2, 5.0, 0.25), density=True, color="0.85", edgecolor="0.4", lw=0.5)
g = np.linspace(0.2, 5.0, 400)
xv = 10 ** g
for (m, lab), st in zip([("SB", "sech-Burr"), ("Burr XII", "Burr XII"), ("Lognormal", "lognormal")], STY[:2] + STY[3:4]):
    logpdf = lcl.MODELS[m][1]
    axs[0].plot(g, np.exp(logpdf(xv, *th[m])) * xv * np.log(10), lw=1.2, label=lab, **st)
axs[0].set(xlabel=r"$\log_{10}$ (people displaced)", ylabel="Density", title="Body of the distribution")
axs[0].legend(frameon=False)
emp = 1 - np.arange(1, n + 1) / (n + 1)
axs[1].loglog(x, emp, ls="none", marker="o", ms=2.2, mfc="none", mec="0.35", mew=0.5, label="data")
xg = np.logspace(np.log10(2), np.log10(2e5), 400)
for (m, lab), st in zip([("SB", "sech-Burr"), ("Burr XII", "Burr XII"), ("Lognormal", "lognormal")], STY[:2] + STY[3:4]):
    cdf = lcl.MODELS[m][2]
    axs[1].loglog(xg, 1 - cdf(xg, *th[m]), lw=1.1, label=lab, **st)
axs[1].axvspan(1e4, 2e5, color="0.92", lw=0)
axs[1].set(xlabel="People displaced, x", ylabel=r"P(X > x)", ylim=(5e-4, 1.2), title="Upper tail")
axs[1].text(1.3e4, 0.5, "taper", fontsize=7, color="0.3")
axs[1].legend(frameon=False, loc="lower left")
for ax, s in zip(axs, "ab"):
    letter(ax, s)
fig.tight_layout()
p = os.path.join(FIG, "fig2_fit.png")
fig.savefig(p, dpi=400)
check(fig, p)
plt.close(fig)

# ---------------------------------------------------------------- Figure 3: tail index
# Methods: fig3_tail.png
# 1. (a) Hill estimates of the tail index from the k largest of the 346 sizes, k = 10..150;
#    horizontal line and band: sech-Burr estimate alpha*beta and its 95% profile-likelihood interval.
# 2. (b) Profile log-likelihood of the tail index alpha*beta under the sech-Burr, relative to its maximum;
#    dotted line at -chi2(0.95, 1)/2.
fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.4))
st = A["sb_tail"]
axs[0].axhspan(st["profile_lo"], st["profile_hi"], color="0.88", lw=0)
axs[0].axhline(st["est"], color="black", lw=1.0, ls="--")
axs[0].plot(Z["ks"], Z["hill_k"], color="black", lw=1.1)
axs[0].set(xlabel="Number of upper order statistics, k", ylabel="Tail index", ylim=(0.2, 2.6), title="Hill estimates")
axs[0].text(105, st["profile_hi"] + 0.08, "sech-Burr", fontsize=7)
rel = Z["prof"] - Z["prof"].max()
axs[1].plot(Z["grid"], rel, color="black", lw=1.2)
axs[1].axhline(-1.920729, color="black", lw=0.8, ls=":")
axs[1].set(xlabel=r"Tail index $\alpha\beta$", ylabel="Profile log-likelihood", ylim=(-6, 0.4), title="Profile likelihood")
for ax, s in zip(axs, "ab"):
    letter(ax, s)
fig.tight_layout()
p = os.path.join(FIG, "fig3_tail.png")
fig.savefig(p, dpi=400)
check(fig, p)
plt.close(fig)
print("figures written; helpers:", HELPERS)
