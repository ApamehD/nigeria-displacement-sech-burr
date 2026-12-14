"""Log-cosh Lomax (LCL) distribution and the competing size distributions.

The LCL distribution has survival function

    S(x) = cosh(xi u / tau^2)^(-tau^2 / xi^2),   u = log(1 + (x / sigma)^beta),   x > 0,

with extreme-value index xi >= 0 (tail index 1/xi), body width tau > 0, scale sigma > 0
and, in the four-parameter extension, power beta > 0 (beta = 1 gives the LCL).
Its cumulative hazard is (tau^2/xi^2) log cosh(xi u / tau^2), so its hazard is the Lomax
hazard (1/xi) u'(x) multiplied by tanh(xi u / tau^2). At xi = 0, u is Rayleigh(tau).
"""
import numpy as np
from scipy import optimize, special, stats

LOG2 = np.log(2.0)


# ---------------------------------------------------------------- helpers
def logcosh(t):
    t = np.abs(t)
    return t + np.log1p(np.exp(-2.0 * t)) - LOG2


def logtanh(t):
    """log(tanh(t)) for t > 0, accurate for small and large t."""
    return np.log(-np.expm1(-2.0 * t)) - np.log1p(np.exp(-2.0 * t))


def _u(x, sigma, beta):
    return np.log1p((x / sigma) ** beta)


# ---------------------------------------------------------------- LCL
# Parametrisation: xi >= 0 (extreme-value index, tail index alpha = 1/xi),
# tau > 0 (width of the body on the log(1 + x/sigma) scale), sigma > 0 (scale),
# beta > 0 (power of the Burr-type extension; beta = 1 is the LCL itself).
#   S(x) = cosh(xi u / tau^2)^(-tau^2 / xi^2),  u = log(1 + (x/sigma)^beta)
# xi = 0 is the limit S = exp(-u^2 / (2 tau^2)): u is Rayleigh(tau).
# tau -> 0 with xi fixed gives the Lomax/Burr XII with tail index 1/xi.
def _g(t):
    """log(cosh t) / t^2, with its series near t = 0."""
    t = np.asarray(t, float)
    small = t < 1e-4
    ts = np.where(small, 1.0, t)
    return np.where(small, 0.5 - t * t / 12.0, logcosh(ts) / ts ** 2)


def _r(t):
    """log(tanh(t) / t), with its series near t = 0."""
    t = np.asarray(t, float)
    small = t < 1e-4
    ts = np.where(small, 1.0, t)
    return np.where(small, -t * t / 3.0, logtanh(ts) - np.log(ts))


def lcl_logsf(x, xi, tau, sigma, beta=1.0):
    u = _u(x, sigma, beta)
    return -(u * u / tau ** 2) * _g(np.abs(xi) * u / tau ** 2)


def lcl_sf(x, xi, tau, sigma, beta=1.0):
    return np.exp(lcl_logsf(x, xi, tau, sigma, beta))


def lcl_cdf(x, xi, tau, sigma, beta=1.0):
    return -np.expm1(lcl_logsf(x, xi, tau, sigma, beta))


def lcl_logpdf(x, xi, tau, sigma, beta=1.0):
    x = np.asarray(x, float)
    z = (x / sigma) ** beta
    u = np.log1p(z)
    t = np.abs(xi) * u / tau ** 2          # the density depends on xi only through |xi|
    logdu = np.log(beta) + (beta - 1.0) * np.log(x) - beta * np.log(sigma) - u
    return np.log(u) - 2.0 * np.log(tau) + _r(t) - (u * u / tau ** 2) * _g(t) + logdu


def lcl_pdf(x, xi, tau, sigma, beta=1.0):
    return np.exp(lcl_logpdf(x, xi, tau, sigma, beta))


def lcl_hazard(x, xi, tau, sigma, beta=1.0):
    return np.exp(lcl_logpdf(x, xi, tau, sigma, beta) - lcl_logsf(x, xi, tau, sigma, beta))


def lcl_ppf(p, xi, tau, sigma, beta=1.0):
    """Closed-form quantile: u_p = (tau^2/xi) arccosh((1-p)^(-xi^2/tau^2)); u_p = tau sqrt(-2 log(1-p)) at xi = 0."""
    p = np.asarray(p, float)
    L = -np.log1p(-p)
    xi = abs(xi)
    if xi == 0:
        u = tau * np.sqrt(2.0 * L)
    else:
        s = (xi / tau) ** 2 * L
        acosh = s + np.log1p(np.sqrt(-np.expm1(-2.0 * s)))   # arccosh(e^s)
        u = tau ** 2 / xi * acosh
    return sigma * np.expm1(u) ** (1.0 / beta)


def lcl_rvs(xi, tau, sigma, size, rng, beta=1.0):
    return lcl_ppf(rng.uniform(size=size), xi, tau, sigma, beta)


def lcl_mgf_u(t, xi, tau):
    """E[exp(t U)], U = log(1 + X/sigma), beta = 1, xi > 0; finite for t < 1/xi."""
    alpha, lam = 1.0 / xi, xi / tau ** 2
    a = (alpha - t) / (2.0 * lam)
    return 1.0 + t * 2.0 ** (alpha / lam) / (alpha - t) * special.hyp2f1(alpha / lam, a, a + 1.0, -1.0)


def lcl_mean_u(xi, tau):
    """E[U] = E[log(1 + X/sigma)] (beta = 1)."""
    if xi == 0:
        return tau * np.sqrt(np.pi / 2.0)
    alpha, lam = 1.0 / xi, xi / tau ** 2
    a = alpha / (2.0 * lam)
    return 2.0 ** (alpha / lam) / alpha * special.hyp2f1(alpha / lam, a, a + 1.0, -1.0)


def lcl_hazard_mode(xi, tau, sigma):
    """x at which the hazard peaks (beta = 1): u* = asinh(2 lam)/(2 lam), lam = xi/tau^2;
    at xi = 0 the hazard u/(tau^2 (sigma + x)) peaks at u* = 1."""
    if xi == 0:
        return sigma * np.expm1(1.0)
    lam = xi / tau ** 2
    return sigma * np.expm1(np.arcsinh(2.0 * lam) / (2.0 * lam))


# ---------------------------------------------------------------- sech-Burr (SB)
# The member of the LCB family with xi / tau^2 = 1, written with alpha = 1/xi:
#   S(x) = (2 w / (1 + w^2))^alpha = sech(log w)^alpha,  w = 1 + (x/sigma)^beta.
# Tail index alpha * beta; the density behaves like x^(2 beta - 1) at the origin.
def sb_logsf(x, alpha, sigma, beta):
    w = 1.0 + (np.asarray(x, float) / sigma) ** beta
    return alpha * (LOG2 + np.log(w) - np.log1p(w * w))


def sb_sf(x, alpha, sigma, beta):
    return np.exp(sb_logsf(x, alpha, sigma, beta))


def sb_cdf(x, alpha, sigma, beta):
    return -np.expm1(sb_logsf(x, alpha, sigma, beta))


def sb_logpdf(x, alpha, sigma, beta):
    x = np.asarray(x, float)
    z = (x / sigma) ** beta
    w = 1.0 + z
    # f = alpha * tanh(log w) * beta z / (x w) * S,  tanh(log w) = z (z + 2) / (1 + w^2)
    return (np.log(alpha) + np.log(beta) + 2.0 * np.log(z) + np.log(z + 2.0) - np.log1p(w * w)
            - np.log(x) - np.log(w) + sb_logsf(x, alpha, sigma, beta))


def sb_ppf(p, alpha, sigma, beta):
    """Closed form: q = (1-p)^(1/alpha), w = (1 + sqrt(1 - q^2)) / q, x = sigma (w - 1)^(1/beta)."""
    p = np.asarray(p, float)
    lq = np.log1p(-p) / alpha
    q = np.exp(lq)
    omq = -np.expm1(lq)                                  # 1 - q, accurate for small p
    wm1 = (omq + np.sqrt(omq * (1.0 + q))) / q           # w - 1
    return sigma * wm1 ** (1.0 / beta)


def sb_rvs(alpha, sigma, beta, size, rng):
    return sb_ppf(rng.uniform(size=size), alpha, sigma, beta)


# ---------------------------------------------------------------- competitors
# each entry: (names, logpdf(x, *theta), cdf(x, *theta), start(x)) with all
# parameters positive except where noted in `free` (index of real-valued ones)
def _lomax_logpdf(x, a, s):
    return np.log(a) - np.log(s) - (a + 1.0) * np.log1p(x / s)


def _lomax_cdf(x, a, s):
    return -np.expm1(-a * np.log1p(x / s))


def _burr_logpdf(x, c, k, s):    # Burr XII: S = (1 + (x/s)^c)^(-k)
    z = x / s
    return np.log(c) + np.log(k) - np.log(s) + (c - 1) * np.log(z) - (k + 1) * np.log1p(z ** c)


def _burr_cdf(x, c, k, s):
    return -np.expm1(-k * np.log1p((x / s) ** c))


def _llog_logpdf(x, b, s):       # log-logistic
    return _burr_logpdf(x, b, 1.0, s)


def _llog_cdf(x, b, s):
    return _burr_cdf(x, b, 1.0, s)


def _dagum_logpdf(x, a, p, b):   # Dagum: F = (1 + (x/b)^-a)^-p
    z = x / b
    return np.log(a) + np.log(p) - np.log(b) + (a * p - 1) * np.log(z) - (p + 1) * np.log1p(z ** a)


def _dagum_cdf(x, a, p, b):
    return np.exp(-p * np.log1p((x / b) ** (-a)))


def _gb2_logpdf(x, a, b, p, q):  # generalised beta of the second kind
    z = x / b
    return (np.log(a) + (a * p - 1) * np.log(z) - np.log(b) - special.betaln(p, q)
            - (p + q) * np.log1p(z ** a))


def _gb2_cdf(x, a, b, p, q):
    z = (x / b) ** a
    return special.betainc(p, q, z / (1.0 + z))


def _lnorm_logpdf(x, mu, s):     # mu real
    return stats.norm.logpdf(np.log(x), mu, s) - np.log(x)


def _lnorm_cdf(x, mu, s):
    return stats.norm.cdf((np.log(x) - mu) / s)


def _elomax_logpdf(x, a, s, th):  # exponentiated Lomax: F = (1 - (1+x/s)^-a)^th
    g = _lomax_cdf(x, a, s)
    return np.log(th) + (th - 1) * np.log(g) + _lomax_logpdf(x, a, s)


def _elomax_cdf(x, a, s, th):
    return _lomax_cdf(x, a, s) ** th


def _molomax_logpdf(x, a, s, g):  # Marshall-Olkin Lomax: S = g Sb / (1 - (1-g) Sb)
    sb = np.exp(-a * np.log1p(x / s))
    return np.log(g) + _lomax_logpdf(x, a, s) - 2.0 * np.log1p(-(1.0 - g) * sb)


def _molomax_cdf(x, a, s, g):
    sb = np.exp(-a * np.log1p(x / s))
    return 1.0 - g * sb / (1.0 - (1.0 - g) * sb)


def _glomax_logpdf(x, k, a, s):   # gamma-Lomax (Zografos-Balakrishnan gamma-G)
    v = a * np.log1p(x / s)
    return (k * np.log(a) + (k - 1) * np.log(np.log1p(x / s)) - special.gammaln(k)
            - np.log(s) - (a + 1) * np.log1p(x / s))


def _glomax_cdf(x, k, a, s):
    return special.gammainc(k, a * np.log1p(x / s))


def _rpln_logpdf(x, a, nu, tau):  # right Pareto lognormal (Reed 2003), nu real
    lx = np.log(x)
    return (np.log(a) - lx + a * nu + 0.5 * a * a * tau * tau - a * lx
            + stats.norm.logcdf((lx - nu - a * tau * tau) / tau))


def _rpln_cdf(x, a, nu, tau):
    lx = np.log(x)
    return (stats.norm.cdf((lx - nu) / tau)
            - np.exp(-a * lx + a * nu + 0.5 * a * a * tau * tau
                     + stats.norm.logcdf((lx - nu - a * tau * tau) / tau)))


def _lcl3_logpdf(x, xi, tau, s):
    return lcl_logpdf(x, xi, tau, s)


def _lcl3_cdf(x, xi, tau, s):
    return lcl_cdf(x, xi, tau, s)


def _lcl4_logpdf(x, xi, tau, s, b):
    return lcl_logpdf(x, xi, tau, s, b)


def _lcl4_cdf(x, xi, tau, s, b):
    return lcl_cdf(x, xi, tau, s, b)


MODELS = {
    # name: (parameter names, logpdf, cdf, indices of real-valued parameters)
    "LCB":       (("xi", "tau", "sigma", "beta"), _lcl4_logpdf, _lcl4_cdf, (0,)),
    "SB":        (("alpha", "sigma", "beta"), sb_logpdf, sb_cdf, ()),
    "LCL":       (("xi", "tau", "sigma"), _lcl3_logpdf, _lcl3_cdf, (0,)),
    "Lomax":     (("alpha", "sigma"), _lomax_logpdf, _lomax_cdf, ()),
    "Burr XII":  (("c", "k", "sigma"), _burr_logpdf, _burr_cdf, ()),
    "Log-logistic": (("beta", "sigma"), _llog_logpdf, _llog_cdf, ()),
    "Lognormal": (("mu", "s"), _lnorm_logpdf, _lnorm_cdf, (0,)),
    "Dagum":     (("a", "p", "b"), _dagum_logpdf, _dagum_cdf, ()),
    "GB2":       (("a", "b", "p", "q"), _gb2_logpdf, _gb2_cdf, ()),
    "Exp-Lomax": (("alpha", "sigma", "theta"), _elomax_logpdf, _elomax_cdf, ()),
    "MO-Lomax":  (("alpha", "sigma", "gamma"), _molomax_logpdf, _molomax_cdf, ()),
    "Gamma-Lomax": (("k", "alpha", "sigma"), _glomax_logpdf, _glomax_cdf, ()),
    "RPLN":      (("alpha", "nu", "tau"), _rpln_logpdf, _rpln_cdf, (1,)),
}


def _to_theta(par, free):
    return np.array([p if i in free else np.exp(p) for i, p in enumerate(par)])


def _from_theta(theta, free):
    return np.array([t if i in free else np.log(t) for i, t in enumerate(theta)])


def _starts(name, x):
    lx = np.log(x)
    m, s = lx.mean(), lx.std()
    med = np.median(x)
    hill = 1.0 / np.mean(np.log(np.sort(x)[-max(10, len(x) // 10):] / np.sort(x)[-max(10, len(x) // 10) - 1]))
    S = {
        "LCL": [[1.0 / hill, t, med * f] for t in (0.5, 1.5, 3.0) for f in (0.05, 0.3, 1.0)],
        "LCB": [[1.0 / hill * b, t, med * f, b] for t in (0.3, 1.0, 2.0) for f in (0.1, 1.0) for b in (0.7, 1.0, 1.5)],
        "SB": [[hill / b, med * f, b] for f in (0.1, 0.5, 1.0) for b in (0.7, 1.0, 1.5)],
        "Lomax": [[hill, med * f] for f in (0.1, 0.5, 1.0)],
        "Burr XII": [[c, hill / c, med] for c in (0.5, 1.0, 2.0)],
        "Log-logistic": [[1.0 / s, med]],
        "Lognormal": [[m, s]],
        "Dagum": [[a, 1.0, med] for a in (0.5, 1.0, 2.0)],
        "GB2": [[a, med, p, q] for a in (0.5, 1.0, 2.0) for p in (0.5, 1.0) for q in (0.5, 1.0)],
        "Exp-Lomax": [[hill, med * f, th] for f in (0.1, 1.0) for th in (0.5, 1.0, 2.0)],
        "MO-Lomax": [[hill, med * f, g] for f in (0.1, 1.0) for g in (0.2, 1.0, 5.0)],
        "Gamma-Lomax": [[k, hill * k, med * f] for k in (0.5, 1.0, 2.0) for f in (0.1, 1.0)],
        "RPLN": [[hill, m - 0.5, max(s * 0.7, 0.3)], [hill, m - 1.0, s]],
    }
    return S[name]


def fit(name, x, starts=None):
    """Maximum likelihood fit; returns dict with theta, loglik, aic, bic."""
    names, logpdf, cdf, free = MODELS[name]
    x = np.asarray(x, float)

    def nll(par):
        th = _to_theta(par, free)
        with np.errstate(all="ignore"):
            v = logpdf(x, *th)
        val = -np.sum(v)
        return val if np.isfinite(val) else 1e300

    best = None
    for st in (starts or _starts(name, x)):
        p0 = _from_theta(np.asarray(st, float), free)
        for method in ("Nelder-Mead", "BFGS"):
            try:
                r = optimize.minimize(nll, p0, method=method,
                                      options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-10}
                                      if method == "Nelder-Mead" else {"maxiter": 5000})
            except Exception:
                continue
            if best is None or r.fun < best.fun:
                best = r
            p0 = r.x
    th = _to_theta(best.x, free)
    if name in ("LCL", "LCB"):
        th[0] = abs(th[0])                  # the likelihood is even in xi
    k, n = len(th), len(x)
    ll = -best.fun
    return {"model": name, "names": names, "theta": th, "par": best.x, "loglik": ll,
            "aic": 2 * k - 2 * ll, "bic": k * np.log(n) - 2 * ll, "k": k, "n": n}


def hessian(f, p, h=1e-4):
    p = np.asarray(p, float)
    k = len(p)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ej = np.zeros(k)
            ei[i] = h * max(1.0, abs(p[i])); ej[j] = h * max(1.0, abs(p[j]))
            H[i, j] = H[j, i] = (f(p + ei + ej) - f(p + ei - ej) - f(p - ei + ej) + f(p - ei - ej)) / (4 * ei[i] * ej[j])
    return H


def mle_se(name, x, res):
    """Standard errors of the natural parameters by the delta method on the log scale."""
    names, logpdf, cdf, free = MODELS[name]
    x = np.asarray(x, float)
    nll = lambda par: -np.sum(logpdf(x, *_to_theta(par, free)))
    H = hessian(nll, res["par"])
    cov_par = np.linalg.inv(H)
    J = np.diag([1.0 if i in free else t for i, t in enumerate(res["theta"])])
    cov = J @ cov_par @ J
    return np.sqrt(np.diag(cov)), cov, cov_par


def gof(name, x, theta):
    """Kolmogorov-Smirnov, Cramer-von Mises and Anderson-Darling statistics."""
    cdf = MODELS[name][2]
    x = np.sort(np.asarray(x, float))
    n = len(x)
    F = np.clip(cdf(x, *theta), 1e-12, 1 - 1e-12)
    i = np.arange(1, n + 1)
    ks = max(np.max(i / n - F), np.max(F - (i - 1) / n))
    cvm = 1.0 / (12 * n) + np.sum((F - (2 * i - 1) / (2 * n)) ** 2)
    ad = -n - np.mean((2 * i - 1) * (np.log(F) + np.log1p(-F[::-1])))
    return {"KS": ks, "CvM": cvm, "AD": ad}
