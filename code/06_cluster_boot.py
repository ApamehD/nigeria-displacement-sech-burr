"""Incident-level (cluster) bootstrap of the sech-Burr tail index.

Records from the same IDMC incident are not independent, so we resample whole
incidents (event_id) with replacement, refit the SB distribution by maximum
likelihood and keep the tail index alpha*beta.

Output: output/cluster_boot.json (summary) and output/cluster_boot.npy (draws).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import estimators as est  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "output")
B = 500
SEED = 20261214

d = pd.read_csv(os.path.join(ROOT, "data", "sizes.csv"))
ev = d.groupby("event_id")["figure"].apply(lambda s: s.to_numpy(float)).to_dict()
keys = list(ev)
rng = np.random.default_rng(SEED)

x0 = d["figure"].to_numpy(float)
th0 = est.estimate("MLE", x0)
draws = []
for _ in range(B):
    pick = rng.integers(0, len(keys), len(keys))
    xb = np.concatenate([ev[keys[i]] for i in pick])
    try:
        draws.append(est.estimate("MLE", xb, start=th0[:3])[3])
    except Exception:
        draws.append(np.nan)
draws = np.array(draws)

res = {"B": B, "n_events": len(keys), "tail_hat": float(th0[3]),
       "lo": float(np.nanpercentile(draws, 2.5)), "hi": float(np.nanpercentile(draws, 97.5)),
       "median": float(np.nanmedian(draws)), "n_fail": int(np.isnan(draws).sum()),
       "sd": float(np.nanstd(draws))}
json.dump(res, open(os.path.join(OUT, "cluster_boot.json"), "w"), indent=1)
np.save(os.path.join(OUT, "cluster_boot.npy"), draws)
print(res)
