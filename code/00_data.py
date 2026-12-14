"""Build the analysis file of displacement sizes from the IDMC IDU event data for Nigeria.

Input : data/raw/nga_idmc_idu_events.csv  (HDX dataset nga-idmc-idu-events, CC BY-IGO)
Output: data/sizes.csv  one row per IDMC recommended figure

Usage: python 00_data.py [raw.csv] [out.csv]
"""
import hashlib
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data", "raw", "nga_idmc_idu_events.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "data", "sizes.csv")

print("sha256", hashlib.sha256(open(RAW, "rb").read()).hexdigest())
d = pd.read_csv(RAW)
print("rows", len(d), "roles", d["role"].value_counts().to_dict())

# IDMC marks one figure per displacement record as the recommended figure; the other
# rows are triangulation figures from alternative sources for the same record.
r = d[d["role"] == "Recommended figure"].copy()
r = r[r["figure"] > 0]


def state(name):
    parts = [p.strip() for p in str(name).split(",")]
    s = parts[-2] if len(parts) >= 2 else parts[0]
    return s.replace(" State", "").strip()


out = pd.DataFrame({
    "id": r["id"],
    "event_id": r["event_id"],
    "displacement_type": r["displacement_type"],
    "type": r["type"],
    "subtype": r["subtype"],
    "qualifier": r["qualifier"],
    "figure": r["figure"].astype(int),
    "date": r["displacement_date"],
    "state": r["locations_name"].map(state),
}).sort_values(["date", "id"])
out.to_csv(OUT, index=False)
print("records", len(out), "events", out["event_id"].nunique(),
      "dates", out["date"].min(), out["date"].max())
print(out["displacement_type"].value_counts().to_dict())
