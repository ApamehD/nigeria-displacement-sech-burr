"""Simulation study.

Part A  estimators of the sech-Burr (SB) distribution: bias and RMSE of MLE, MPS, LS, WLS,
        CvM and AD for (alpha, sigma, beta) and the tail index alpha*beta (Hill as benchmark).
Part B  size and power of the likelihood-ratio test of a power-law tail (H0: xi = 0) in the
        log-cosh Burr XII (LCB) family, with the 50:50 chi-bar-square reference distribution.

Resumable: results are appended to output/sim_A.jsonl and output/sim_B.jsonl.
Usage: python 03_simulation.py [A|B|AB] [workers]
"""
import json
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np                    # noqa: E402
from scipy import optimize            # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lcl                            # noqa: E402
import estimators as E                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "output")
APP = json.load(open(os.path.join(OUT, "app_results.json")))

SB_APP = APP["models"][[m["model"] for m in APP["models"]].index("SB")]["theta"]
SETTINGS_A = {
    "S1": (round(SB_APP["alpha"], 2), round(SB_APP["sigma"], 1), round(SB_APP["beta"], 2)),  # as in the data
    "S2": (1.5, 1.0, 1.0),                                                                    # lighter tail
}
NS_A = (50, 100, 200, 500)
R_A = 500
XI0 = APP["tests"]["power_tail"]["theta0"]            # (tau, sigma, beta) under xi = 0
NS_B = (100, 300)
R_B = {"size": 500, "power": 300}


def rep_A(args):
    setting, n, r = args
    a, s, b = SETTINGS_A[setting]
    rng = np.random.default_rng([20261214, list(SETTINGS_A).index(setting), n, r])
    x = lcl.sb_rvs(a, s, b, size=n, rng=rng)
    out = {"setting": setting, "n": n, "r": r}
    mle = E.estimate("MLE", x)
    out["MLE"] = mle.tolist()
    for m in E.METHODS[1:]:
        f = E._objective(m, x)
        rr = E._minimise(f, [np.log(mle[:3])])
        th = np.exp(rr.x)
        out[m] = [*th.tolist(), float(th[0] * th[2])]
    out["Hill"] = float(E.hill(x))
    return out


def _lcb_ll(x, fix_xi0):
    if fix_xi0:
        f = lambda p: -np.sum(lcl.lcl_logpdf(x, 0.0, *np.exp(p)))
        p0s = [np.log([t, s, b]) for t in (1.0, 2.5) for s in (3.0, 15.0) for b in (0.8, 1.6)]
    else:
        f = lambda p: -np.sum(lcl.lcl_logpdf(x, p[0], *np.exp(p[1:])))
        h = E.hill(x)
        p0s = [np.array([b / h, np.log(t), np.log(s), np.log(b)])
               for t in (0.5, 1.5) for s in (3.0, 15.0) for b in (0.8, 1.6)]
        p0s += [np.array([0.05, np.log(t), np.log(s), np.log(b)]) for t in (1.0, 2.5) for s in (5.0,) for b in (1.0,)]
    best = None
    for p0 in p0s:
        with np.errstate(all="ignore"):
            r = optimize.minimize(f, p0, method="Nelder-Mead",
                                  options={"maxiter": 8000, "xatol": 1e-8, "fatol": 1e-10})
        if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
            best = r
    return -best.fun


def rep_B(args):
    kind, n, r = args
    rng = np.random.default_rng([20261215, 0 if kind == "size" else 1, n, r])
    if kind == "size":
        t, s, b = XI0
        x = lcl.lcl_rvs(0.0, t, s, size=n, rng=rng, beta=b)
    else:
        a, s, b = SB_APP["alpha"], SB_APP["sigma"], SB_APP["beta"]
        x = lcl.sb_rvs(a, s, b, size=n, rng=rng)
    l1 = _lcb_ll(x, False)
    l0 = _lcb_ll(x, True)
    return {"kind": kind, "n": n, "r": r, "LR": float(max(2 * (l1 - l0), 0.0))}


def run(part, workers):
    path = os.path.join(OUT, f"sim_{part}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            z = json.loads(line)
            done.add((z.get("setting", z.get("kind")), z["n"], z["r"]))
    if part == "A":
        jobs = [(s, n, r) for s in SETTINGS_A for n in NS_A for r in range(R_A) if (s, n, r) not in done]
        fn = rep_A
    else:
        jobs = [(k, n, r) for k in R_B for n in NS_B for r in range(R_B[k]) if (k, n, r) not in done]
        fn = rep_B
    print(part, "jobs left", len(jobs), flush=True)
    with Pool(workers) as pool, open(path, "a") as fh:
        for i, z in enumerate(pool.imap_unordered(fn, jobs, chunksize=4)):
            fh.write(json.dumps(z) + "\n")
            if i % 200 == 0:
                fh.flush()
                print(part, i, flush=True)


if __name__ == "__main__":
    parts = sys.argv[1] if len(sys.argv) > 1 else "AB"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    for p in parts:
        run(p, workers)
