"""Estimators of the three-parameter sech-Burr (SB) distribution used in the simulation study.

MLE      maximum likelihood
MPS      maximum product of spacings (Cheng and Amin 1983; Ranneby 1984)
LS, WLS  ordinary and weighted least squares on the empirical CDF (Swain et al. 1988)
CvM      minimum Cramer-von Mises distance
AD       minimum Anderson-Darling distance
Hill     Hill (1975) estimator of the tail index alpha * beta, as a benchmark

All parameters (alpha, sigma, beta) are positive and are optimised on the log scale.
"""
import numpy as np
from scipy import optimize
import lcl

METHODS = ("MLE", "MPS", "LS", "WLS", "CvM", "AD")


def _objective(method, x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    i = np.arange(1, n + 1)
    th = np.exp
    if method == "MLE":
        return lambda p: -np.sum(lcl.sb_logpdf(x, *th(p)))
    if method == "MPS":
        def f(p):
            F = lcl.sb_cdf(x, *th(p))
            d = np.diff(np.concatenate(([0.0], F, [1.0])))
            return -np.mean(np.log(np.maximum(d, 1e-300)))
        return f
    if method == "LS":
        return lambda p: np.sum((lcl.sb_cdf(x, *th(p)) - i / (n + 1)) ** 2)
    if method == "WLS":
        w = (n + 1) ** 2 * (n + 2) / (i * (n - i + 1))
        return lambda p: np.sum(w * (lcl.sb_cdf(x, *th(p)) - i / (n + 1)) ** 2)
    if method == "CvM":
        return lambda p: np.sum((lcl.sb_cdf(x, *th(p)) - (2 * i - 1) / (2 * n)) ** 2)
    if method == "AD":
        def f(p):
            lF = np.log(np.maximum(lcl.sb_cdf(x, *th(p)), 1e-300))
            lS = lcl.sb_logsf(x, *th(p))
            return -n - np.mean((2 * i - 1) * (lF + lS[::-1]))
        return f
    raise ValueError(method)


def hill(x, k=None):
    """Hill estimator of the tail index (alpha * beta for the SB) from the k largest values."""
    x = np.sort(np.asarray(x, float))[::-1]
    n = len(x)
    if k is None:
        k = max(10, int(round(np.sqrt(n))))
    return 1.0 / np.mean(np.log(x[:k] / x[k]))


def starts(x):
    """A small grid of starting values built from the Hill estimate and the median."""
    a_beta = hill(x)
    med = np.median(x)
    return [np.array([a_beta / b, med * f, b]) for b in (0.7, 1.2, 2.0) for f in (0.3, 1.0)]


def _minimise(f, p0s):
    best = None
    for p0 in p0s:
        for m in ("Nelder-Mead", "BFGS"):
            try:
                with np.errstate(all="ignore"):
                    r = optimize.minimize(f, p0, method=m,
                                          options={"maxiter": 6000, "xatol": 1e-8, "fatol": 1e-11}
                                          if m == "Nelder-Mead" else {"maxiter": 3000})
            except Exception:
                continue
            if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
            if np.all(np.isfinite(r.x)):
                p0 = r.x
    return best


def estimate(method, x, start=None):
    """Estimate (alpha, sigma, beta); `start` (natural scale) is tried before the grid."""
    if method == "Hill":
        return np.array([np.nan, np.nan, np.nan, hill(x)])
    f = _objective(method, x)
    p0s = ([np.log(start)] if start is not None else []) + [np.log(s) for s in starts(x)]
    r = _minimise(f, p0s)
    a, s, b = np.exp(r.x)
    return np.array([a, s, b, a * b])         # last entry: tail index alpha * beta
