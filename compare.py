"""Prop 99 vs Bonds, method by method, on scale-free measures: t = ATT / placebo SE, |in-time placebo| / placebo SE."""
import pandas as pd
from analysis import ROOT

def scale_free(d):
    return pd.DataFrame({"att": d.att, "att_pct": d.att_pct, "t": d.att / d.se_placebo, "p_perm": d.p_perm, "pre_rmspe": d.pre_rmspe,
                         "intime_se": (d.intime / d.se_placebo).abs(), "rank_se": d.se_placebo.rank().astype(int)})

res = pd.concat({c: scale_free(pd.read_csv(ROOT / "results" / f"{c}.csv", index_col=0)) for c in ["prop99", "bonds"]}, axis=1)
print(res.round(2).to_string())
res.round(3).to_csv(ROOT / "results" / "comparison.csv")
