"""Application: IDMC displacement sizes in Nigeria (346 recommended figures).

Writes output/app_results.json and output/app_arrays.npz.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lcl                      # noqa: E402
import estimators as E          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "output")
os.makedirs(OUT, exist_ok=True)
d = pd.read_csv(os.path.join(HERE, "..", "data", "sizes.csv"))
x = d["figure"].to_numpy(float)
xc = d.loc[d["displacement_type"] == "Conflict", "figure"].to_numpy(float)
n = len(x)
res = {"n": n, "n_conflict": len(xc), "n_events": int(d["event_id"].nunique()),
       "date_min": d["date"].min(), "date_max": d["date"].max(),
       "n_disaster": int((d["displacement_type"] == "Disaster").sum())}

# ------------------------------------------------------------- descriptives
lx = np.log(x)
res["desc"] = {"min": x.min(), "q25": np.quantile(x, .25), "median": np.median(x), "q75": np.quantile(x, .75),
               "q90": np.quantile(x, .9), "q99": np.quantile(x, .99), "max": x.max(), "total": x.sum(),
               "mean_log": lx.mean(), "sd_log": lx.std(ddof=1), "skew_log": stats.skew(lx),
               "kurt_log": stats.kurtosis(lx, fisher=False), "n_distinct": int(len(np.unique(x))),
               "share_top10pct_total": float(np.sort(x)[-int(round(0.1 * n)):].sum() / x.sum())}
ks = np.arange(10, 151)
hill_k = np.array([E.hill(x, k) for k in ks])
res["hill"] = {str(k): float(h) for k, h in zip(ks, hill_k) if k in (20, 35, 50, 70, 100, 150)}

# ------------------------------------------------------------- model comparison
fits, rows = {}, []
for m in lcl.MODELS:
    r = lcl.fit(m, x)
    fits[m] = r
    g = lcl.gof(m, x, r["theta"])
    rows.append({"model": m, "k": r["k"], "loglik": r["loglik"], "AIC": r["aic"], "BIC": r["bic"],
                 "KS": g["KS"], "CvM": g["CvM"], "AD": g["AD"],
                 "theta": dict(zip(r["names"], map(float, r["theta"])))})
rows.sort(key=lambda z: z["AIC"])
res["models"] = rows


def se_block(name):
    se, cov, _ = lcl.mle_se(name, x, fits[name])
    return dict(zip(fits[name]["names"], map(float, se))), cov


res["se"] = {}
for m in ("SB", "LCB", "Burr XII", "RPLN"):
    res["se"][m], _ = se_block(m)

# tail index alpha*beta of the SB: delta method and profile likelihood
sb = fits["SB"]["theta"]
_, cov_sb = se_block("SB")
grad = np.array([sb[2], 0.0, sb[0]])
res["sb_tail"] = {"est": float(sb[0] * sb[2]), "se_delta": float(np.sqrt(grad @ cov_sb @ grad))}


def sb_profile(gamma):
    """Profile log-likelihood of the tail index gamma = alpha * beta."""
    f = lambda p: -np.sum(lcl.sb_logpdf(x, gamma / np.exp(p[1]), np.exp(p[0]), np.exp(p[1])))
    r = min((optimize.minimize(f, np.log([s0, b0]), method="Nelder-Mead",
                               options={"maxiter": 6000, "xatol": 1e-9, "fatol": 1e-11})
             for s0 in (sb[1], 3.0, 15.0) for b0 in (sb[2], 1.0, 2.5)), key=lambda r: r.fun)
    return -r.fun


llmax = fits["SB"]["loglik"]
crit = stats.chi2.ppf(0.95, 1) / 2
g_hat = sb[0] * sb[2]
lo = optimize.brentq(lambda g: sb_profile(g) - llmax + crit, g_hat * 0.3, g_hat)
hi = optimize.brentq(lambda g: sb_profile(g) - llmax + crit, g_hat, g_hat * 3.0)
res["sb_tail"].update({"profile_lo": lo, "profile_hi": hi})
grid = np.linspace(0.25, 0.85, 61)
prof = np.array([sb_profile(g) for g in grid])

# ------------------------------------------------------------- likelihood-ratio tests in the LCB family
lcb = fits["LCB"]


def lcb_fixed(fix):
    """LCB fit with xi = 0 (fix='xi0') or lambda = xi / tau^2 = 1 (fix='lam1')."""
    if fix == "xi0":
        f = lambda p: -np.sum(lcl.lcl_logpdf(x, 0.0, *np.exp(p)))
        p0s = [np.log([t, s, b]) for t in (1.0, 2.0, 3.0) for s in (3.0, 10.0, 40.0) for b in (0.7, 1.2, 2.0)]
    else:
        return fits["SB"]["loglik"]
    r = min((optimize.minimize(f, p0, method="Nelder-Mead", options={"maxiter": 8000, "xatol": 1e-9, "fatol": 1e-11})
             for p0 in p0s), key=lambda r: r.fun)
    return -r.fun, np.exp(r.x)


ll_xi0, th_xi0 = lcb_fixed("xi0")
lr_tail = 2 * (lcb["loglik"] - ll_xi0)
lr_lam1 = 2 * (lcb["loglik"] - fits["SB"]["loglik"])
lr_burr = 2 * (lcb["loglik"] - fits["Burr XII"]["loglik"])
res["tests"] = {
    "power_tail": {"H0": "xi = 0 (no power tail)", "loglik0": ll_xi0, "theta0": th_xi0.tolist(),
                   "LR": lr_tail, "p_chibar": 0.5 * stats.chi2.sf(lr_tail, 1)},
    "lambda1": {"H0": "lambda = 1 (sech-Burr)", "LR": lr_lam1, "p": stats.chi2.sf(lr_lam1, 1)},
    "burr": {"H0": "tau -> 0 (Burr XII)", "LR": lr_burr},
}

# ------------------------------------------------------------- tail quantities under the SB, parametric bootstrap
probs = [0.5, 0.9, 0.95]
thr = [1000.0, 5000.0]


def tail_q(th):
    a, s, b = th[:3]
    return np.concatenate([lcl.sb_ppf(probs, a, s, b), lcl.sb_sf(np.array(thr), a, s, b)])


est_q = tail_q(sb)
rng = np.random.default_rng(20261214)
B = 500
boot = []
for _ in range(B):
    xb = lcl.sb_rvs(*sb, size=n, rng=rng)
    tb = E.estimate("MLE", xb, start=sb)
    boot.append(np.concatenate([tb, tail_q(tb)]))
boot = np.array(boot)
res["tail_quantities"] = {
    "labels": [f"q{p}" for p in probs] + [f"P(X>{int(t)})" for t in thr],
    "estimate": est_q.tolist(),
    "boot_lo": np.quantile(boot[:, 4:], 0.025, axis=0).tolist(),
    "boot_hi": np.quantile(boot[:, 4:], 0.975, axis=0).tolist(),
    "empirical": [float(np.quantile(x, p)) for p in probs] + [float(np.mean(x > t)) for t in thr],
    "boot_tail_index_lo": float(np.quantile(boot[:, 3], 0.025)),
    "boot_tail_index_hi": float(np.quantile(boot[:, 3], 0.975)),
    "B": B,
}

# observed and fitted numbers of records above a threshold (where the power law holds and where it stops)
cut = [100.0, 300.0, 1000.0, 3000.0, 5000.0, 10000.0, 20000.0]
exc = {"thresholds": cut, "observed": [int((x > c).sum()) for c in cut]}
for m in ("SB", "Burr XII", "RPLN", "GB2", "Lognormal"):
    cdf = lcl.MODELS[m][2]
    e = n * (1.0 - cdf(np.array(cut), *fits[m]["theta"]))
    exc[m] = e.tolist()
    exc[m + "_p_le"] = [float(stats.poisson.cdf(o, ee)) for o, ee in zip(exc["observed"], e)]
    exc[m + "_P_max_le_obs"] = float(cdf(x.max(), *fits[m]["theta"]) ** n)
res["exceedances"] = exc

# ------------------------------------------------------------- sensitivity checks
sens = {}
fc = {m: lcl.fit(m, xc) for m in ("SB", "Burr XII", "RPLN", "GB2", "LCB")}
sens["conflict_only"] = {m: {"loglik": r["loglik"], "AIC": r["aic"], "BIC": r["bic"],
                             "theta": r["theta"].tolist()} for m, r in fc.items()}
sens["conflict_only"]["SB_tail_index"] = float(fc["SB"]["theta"][0] * fc["SB"]["theta"][2])


def sb_interval_nll(p):
    """Grouped likelihood: each reported count k as the interval (k - 0.5, k + 0.5]."""
    a, s, b = np.exp(p)
    lo_ = lcl.sb_logsf(x - 0.5, a, s, b)
    hi_ = lcl.sb_logsf(x + 0.5, a, s, b)
    return -np.sum(lo_ + np.log(-np.expm1(hi_ - lo_)))


r = min((optimize.minimize(sb_interval_nll, np.log(st), method="Nelder-Mead",
                           options={"maxiter": 8000, "xatol": 1e-9, "fatol": 1e-11})
         for st in [sb] + E.starts(x)), key=lambda r: r.fun)
ti = np.exp(r.x)
sens["interval_censored_SB"] = {"theta": ti.tolist(), "tail_index": float(ti[0] * ti[2])}
res["sensitivity"] = sens

with open(os.path.join(OUT, "app_results.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
np.savez(os.path.join(OUT, "app_arrays.npz"), x=x, ks=ks, hill_k=hill_k, grid=grid, prof=prof, boot=boot,
         **{f"theta_{m.replace(' ', '_')}": fits[m]["theta"] for m in fits})
print(json.dumps({k: res[k] for k in ("desc", "sb_tail", "tests", "tail_quantities", "exceedances")},
                 indent=1, default=float))
print(pd.DataFrame([{k: v for k, v in r_.items() if k != "theta"} for r_ in rows]).round(3).to_string(index=False))
