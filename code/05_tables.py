"""Tables and number macros for the manuscript (manuscript/numbers.tex and manuscript/tab_*.tex)."""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "output")
MS = os.path.join(HERE, "..", "manuscript")
os.makedirs(MS, exist_ok=True)
A = json.load(open(os.path.join(OUT, "app_results.json")))
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def f(v, d=2):
    s = f"{v:,.{d}f}"
    return s.replace("-", r"\ensuremath{-}")


def pct(v, d=1):
    return f"{100 * v:.{d}f}"


macros = {}


def M(name, val):
    macros[name] = val


# ---------------------------------------------------------------- data and fits
D = A["desc"]
M("nRec", str(A["n"])); M("nConf", str(A["n_conflict"])); M("nDis", str(A["n_disaster"])); M("nEvents", str(A["n_events"]))
M("dataMin", f(D["min"], 0)); M("dataMed", f(D["median"], 1)); M("dataQninety", f(D["q90"], 0))
M("dataMax", f(D["max"], 0)); M("dataTotal", f(D["total"], 0)); M("topTenShare", pct(D["share_top10pct_total"], 0))
M("sdLog", f(D["sd_log"], 2)); M("skewLog", f(D["skew_log"], 2)); M("nDistinct", str(D["n_distinct"]))
M("hillTwenty", f(A["hill"]["20"], 2)); M("hillFifty", f(A["hill"]["50"], 2)); M("hillHundredFifty", f(A["hill"]["150"], 2))

mods = {m["model"]: m for m in A["models"]}
sb = mods["SB"]["theta"]
M("sbAlpha", f(sb["alpha"], 3)); M("sbSigma", f(sb["sigma"], 2)); M("sbBeta", f(sb["beta"], 3))
se = A["se"]["SB"]
M("sbAlphaSE", f(se["alpha"], 3)); M("sbSigmaSE", f(se["sigma"], 2)); M("sbBetaSE", f(se["beta"], 3))
t = A["sb_tail"]
M("tailIdx", f(t["est"], 3)); M("tailSE", f(t["se_delta"], 3)); M("tailLo", f(t["profile_lo"], 3)); M("tailHi", f(t["profile_hi"], 3))
M("tailBootLo", f(A["tail_quantities"]["boot_tail_index_lo"], 3)); M("tailBootHi", f(A["tail_quantities"]["boot_tail_index_hi"], 3))
M("sbAIC", f(mods["SB"]["AIC"], 2)); M("burrAIC", f(mods["Burr XII"]["AIC"], 2)); M("rplnAIC", f(mods["RPLN"]["AIC"], 2))
M("lcbAIC", f(mods["LCB"]["AIC"], 2)); M("gbAIC", f(mods["GB2"]["AIC"], 2)); M("lnAIC", f(mods["Lognormal"]["AIC"], 2))
M("sbBIC", f(mods["SB"]["BIC"], 2)); M("burrBIC", f(mods["Burr XII"]["BIC"], 2))
M("dAICburr", f(mods["Burr XII"]["AIC"] - mods["SB"]["AIC"], 2)); M("dAICln", f(mods["Lognormal"]["AIC"] - mods["SB"]["AIC"], 1))
M("burrTail", f(mods["Burr XII"]["theta"]["c"] * mods["Burr XII"]["theta"]["k"], 3))
M("rplnTail", f(mods["RPLN"]["theta"]["alpha"], 3))
lcb = mods["LCB"]["theta"]
M("lcbXi", f(lcb["xi"], 3)); M("lcbTau", f(lcb["tau"], 3)); M("lcbSigma", f(lcb["sigma"], 2)); M("lcbBeta", f(lcb["beta"], 3))
M("lcbTail", f(lcb["beta"] / lcb["xi"], 3)); M("lcbLam", f(lcb["xi"] / lcb["tau"] ** 2, 2))
T = A["tests"]
M("lrTail", f(T["power_tail"]["LR"], 2)); M("pTail", f(T["power_tail"]["p_chibar"], 4))
M("lrLam", f(T["lambda1"]["LR"], 2)); M("pLam", f(T["lambda1"]["p"], 2)); M("lrBurr", f(T["burr"]["LR"], 2))
TQ = A["tail_quantities"]
for lab, key in zip(TQ["labels"], ["qMed", "qNinety", "qNinetyFive", "pThousand", "pFiveThousand"]):
    i = TQ["labels"].index(lab)
    dd = 3 if key.startswith("p") else 0
    M(key, f(TQ["estimate"][i], dd)); M(key + "Lo", f(TQ["boot_lo"][i], dd)); M(key + "Hi", f(TQ["boot_hi"][i], dd))
    M(key + "Emp", f(TQ["empirical"][i], dd))
M("Bboot", str(TQ["B"]))
E = A["exceedances"]
for c, o, e, p in zip(E["thresholds"], E["observed"], E["SB"], E["SB_p_le"]):
    key = {100: "Hundred", 300: "ThreeHundred", 1000: "Thousand", 3000: "ThreeThousand", 5000: "FiveThousand",
           10000: "TenThousand", 20000: "TwentyThousand"}[int(c)]
    M("obs" + key, str(o)); M("exp" + key, f(e, 1)); M("pexc" + key, f(p, 3))
M("pMaxSB", f(E["SB_P_max_le_obs"], 4)); M("pMaxLN", f(E["Lognormal_P_max_le_obs"], 2))
S = A["sensitivity"]
M("confTail", f(S["conflict_only"]["SB_tail_index"], 3)); M("icTail", f(S["interval_censored_SB"]["tail_index"], 3))
ic = S["interval_censored_SB"]["theta"]; M("icAlpha", f(ic[0], 3)); M("icSigma", f(ic[1], 2)); M("icBeta", f(ic[2], 3))
M("confSBAIC", f(S["conflict_only"]["SB"]["AIC"], 2)); M("confBurrAIC", f(S["conflict_only"]["Burr XII"]["AIC"], 2))
M("confRPLNAIC", f(S["conflict_only"]["RPLN"]["AIC"], 2))

# ---------------------------------------------------------------- Table: model comparison
names = {"SB": "sech-Burr (SB)", "LCB": "log-cosh Burr (LCB)", "LCL": "log-cosh Lomax", "Burr XII": "Burr XII",
         "RPLN": "right Pareto lognormal", "GB2": "GB2", "Exp-Lomax": "exponentiated Lomax", "Dagum": "Dagum",
         "Gamma-Lomax": "gamma-Lomax", "Lomax": "Lomax", "MO-Lomax": "Marshall--Olkin Lomax",
         "Lognormal": "lognormal", "Log-logistic": "log-logistic"}
lines = []
for m in A["models"]:
    lines.append(f"{names[m['model']]} & {m['k']} & {f(m['loglik'], 2)} & {f(m['AIC'], 2)} & {f(m['BIC'], 2)} & "
                 f"{f(m['KS'], 4)} & {f(m['CvM'], 4)} & {f(m['AD'], 3)} \\\\")
open(os.path.join(MS, "tab_models.tex"), "w").write("\n".join(lines) + "\n\\bottomrule\n")

# ---------------------------------------------------------------- Table: estimates
se_all = A["se"]
rows = [("SB", [("alpha", r"$\alpha$"), ("sigma", r"$\sigma$"), ("beta", r"$\beta$")]),
        ("LCB", [("xi", r"$\xi$"), ("tau", r"$\tau$"), ("sigma", r"$\sigma$"), ("beta", r"$\beta$")]),
        ("Burr XII", [("c", r"$c$"), ("k", r"$k$"), ("sigma", r"$\sigma$")]),
        ("RPLN", [("alpha", r"$\alpha$"), ("nu", r"$\nu$"), ("tau", r"$\tau$")])]
lines = []
for m, ps in rows:
    cells = [f"{lab} = {f(mods[m]['theta'][p], 3)} ({f(se_all[m][p], 3)})" for p, lab in ps]
    lines.append(f"{names[m]} & " + "; ".join(cells) + " \\\\")
open(os.path.join(MS, "tab_est.tex"), "w").write("\n".join(lines) + "\n\\bottomrule\n")

# ---------------------------------------------------------------- Table: exceedances
lines = []
for i, c in enumerate(E["thresholds"]):
    lines.append(f"{f(c, 0)} & {E['observed'][i]} & {f(E['SB'][i], 1)} & {f(E['SB_p_le'][i], 3)} & "
                 f"{f(E['Burr XII'][i], 1)} & {f(E['RPLN'][i], 1)} & {f(E['Lognormal'][i], 1)} \\\\")
open(os.path.join(MS, "tab_exc.tex"), "w").write("\n".join(lines) + "\n\\bottomrule\n")

# ---------------------------------------------------------------- simulation, part A
simA = os.path.join(OUT, "sim_A.jsonl")
if os.path.exists(simA):
    R = [json.loads(l) for l in open(simA)]
    sets = {"S1": None, "S2": None}
    import importlib.util, sys
    sys.path.insert(0, HERE)
    spec = importlib.util.spec_from_file_location("sim", os.path.join(HERE, "03_simulation.py"))
    sim = importlib.util.module_from_spec(spec); spec.loader.exec_module(sim)
    meths = ["MLE", "MPS", "LS", "WLS", "CvM", "AD"]
    RUN = {}
    CELL = {}
    lines_g, lines_p = [], []
    for st, (a, s, b) in sim.SETTINGS_A.items():
        g0 = a * b
        for n in sim.NS_A:
            rr = [z for z in R if z["setting"] == st and z["n"] == n]
            for mth in meths:
                g = np.array([z[mth][3] for z in rr])
                CELL[(st, mth, n)] = f"{f(np.median(g) - g0, 3)} & {f(np.median(np.abs(g - g0)), 3)}"
                RUN.setdefault((st, n), {})[mth] = float(np.mean(g > 5 * g0))
            h = np.array([z["Hill"] for z in rr])
            CELL[(st, "Hill", n)] = f"{f(np.median(h) - g0, 3)} & {f(np.median(np.abs(h - g0)), 3)}"
            lead = (r"\multirow{4}{*}{" + {"S1": "I", "S2": "II"}[st] + "}" if n == sim.NS_A[0] else "")
            est = np.array([z["MLE"][:3] for z in rr])
            tru = np.array([a, s, b])
            relb = np.median(est, axis=0) / tru - 1
            mae = np.median(np.abs(est / tru - 1), axis=0)
            cov = None
            lines_p.append(f"{lead} & {n} & " + " & ".join(f"{f(100 * relb[j], 1)} & {f(100 * mae[j], 1)}" for j in range(3)) + " \\\\")
        lines_g.append(r"\multicolumn{9}{l}{\textit{Setting " + {"S1": "I", "S2": "II"}[st] + r", true tail index " + f(g0, 3) + r"}} \\")
        for mth in meths + ["Hill"]:
            lines_g.append(f"{mth} & " + " & ".join(CELL[(st, mth, n)] for n in sim.NS_A) + " \\\\")
        lines_g.append(r"\midrule"); lines_p.append(r"\midrule")
        key = {"S1": "One", "S2": "Two"}[st]
        M("simTail" + key, f(g0, 3))
        M("simPar" + key, rf"$\alpha={a:g}$, $\sigma={s:g}$, $\beta={b:g}$")
    open(os.path.join(MS, "tab_simA.tex"), "w").write("\n".join(lines_g[:-1]) + "\n\\bottomrule\n")
    open(os.path.join(MS, "tab_simP.tex"), "w").write("\n".join(lines_p[:-1]) + "\n\\bottomrule\n")
    M("Rsim", str(sim.R_A))
    M("runTwoFiftyMLE", pct(RUN[("S2", 50)]["MLE"], 1)); M("runTwoFiftyMPS", pct(RUN[("S2", 50)]["MPS"], 1))
    M("runTwoFiftyLS", pct(RUN[("S2", 50)]["LS"], 1)); M("runTwoHundredMLE", pct(RUN[("S2", 100)]["MLE"], 1))
    M("runTwoHundredLS", pct(RUN[("S2", 100)]["LS"], 1)); M("runOneFiftyMLE", pct(RUN[("S1", 50)]["MLE"], 1))
    json.dump({f"{k[0]}-{k[1]}": v for k, v in RUN.items()}, open(os.path.join(OUT, "sim_runaway.json"), "w"), indent=1)
    # share of runaway (alpha, beta) pairs at n = 50 in S1
    rr = [z for z in R if z["setting"] == "S1" and z["n"] == 50]
    M("runawayFifty", pct(np.mean([z["MLE"][2] > 10 for z in rr]), 1))

# ---------------------------------------------------------------- simulation, part B
simB = os.path.join(OUT, "sim_B.jsonl")
if os.path.exists(simB):
    R = [json.loads(l) for l in open(simB)]
    lines = []
    for kind in ("size", "power"):
        for n in (100, 300):
            lr = np.array([z["LR"] for z in R if z["kind"] == kind and z["n"] == n])
            if len(lr) == 0:
                continue
            r5, r1, r10 = np.mean(lr > 2.7055), np.mean(lr > 5.4119), np.mean(lr > 1.6424)
            zero = np.mean(lr < 1e-3)
            lab = "Size ($\\xi=0$)" if kind == "size" else "Power (SB fit)"
            lines.append(f"{lab} & {n} & {len(lr)} & {f(zero, 3)} & {f(r10, 3)} & {f(r5, 3)} & {f(r1, 3)} \\\\")
            M(("size" if kind == "size" else "power") + ("Hundred" if n == 100 else "ThreeHundred"), f(r5, 3))
            M(("zero" if kind == "size" else "zeroPow") + ("Hundred" if n == 100 else "ThreeHundred"), f(zero, 3))
    open(os.path.join(MS, "tab_simB.tex"), "w").write("\n".join(lines) + "\n\\bottomrule\n")

# ---------------------------------------------------------------- incident-level bootstrap
cb = os.path.join(OUT, "cluster_boot.npy")
if os.path.exists(cb):
    bb = np.load(cb)
    q = np.nanpercentile(bb, [2.5, 25, 75, 97.5])
    M("clusterLo", f(q[0], 2)); M("clusterHi", f(q[3], 2))
    M("clusterQlo", f(q[1], 2)); M("clusterQhi", f(q[2], 2))
    M("clusterAboveOne", pct(np.nanmean(bb >= 1), 0)); M("clusterB", str(len(bb)))

with open(os.path.join(MS, "numbers.tex"), "w") as fh:
    for k, v in macros.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(len(macros), "macros")
