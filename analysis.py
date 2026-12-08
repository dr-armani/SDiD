"""The eight methods of evals (submodule) on one treated unit: placebo inference, table and figure."""
import warnings                                       # to silence known, harmless warnings
from pathlib import Path                              # file paths
import numpy as np                                    # arrays and math
import pandas as pd                                   # results table
import matplotlib.pyplot as plt                       # figures
from sklearn.exceptions import ConvergenceWarning     # Lasso's warning class
from evals.methods import METHODS, fit_counterfactuals  # method names and the eight estimators

warnings.filterwarnings("ignore", category=ConvergenceWarning)  # Lasso convergence notes on tiny pre periods
warnings.filterwarnings("ignore", message="SC: pilot")          # SC's "outside the controls' range" caveat
ROOT = Path(__file__).parent                                     # repo folder, for figures/
COLORS = dict(zip(METHODS, ['#e34948', '#6250d6', '#008300', '#1baf7a', '#eda100', '#2a78d6', '#eb6834', '#123c75']))  # one color per method

def att(Y, unit, pre, hp, end=None):
    """{method: (ATT, pre RMSE, post RMSE)}; RMSE of the gap, called RMSPE in Abadie et al. (2010)."""
    Y = Y.loc[:, :end]                                # keep periods up to `end` (None = all)
    t, yp, cfs = Y.columns, Y.loc[unit].to_numpy(), fit_counterfactuals(Y, pre, unit, log=False, ftol=1e-12, **hp)[0]  # periods, actual path, counterfactual per method (Y is already in logs if wanted)
    g = {m: yp - cfs[m] for m in METHODS}             # gap: actual − counterfactual, every period
    return {m: (g[m][t > pre].mean(), np.sqrt((g[m][t <= pre] ** 2).mean()), np.sqrt((g[m][t > pre] ** 2).mean())) for m in METHODS}  # mean post gap, pre RMSE, post RMSE

def analyse(Y, hp, treated, pre, intime_pre, log=False):
    """ATT, placebo SE and CI, permutation p-values, pre RMSE and in-time placebo per method (logs: in %)."""
    Y = np.log(Y) if log else Y                                          # fit on logs or levels
    tr = att(Y, treated, pre, hp)                                        # the treated unit's estimates
    pl = [att(Y.drop(index=treated), u, pre, hp) for u in Y.index if u != treated]  # placebo: each control as treated, the real one left out
    it = att(Y, treated, intime_pre, hp, end=pre)                        # in-time placebo: fake start, pre-period data only (truth 0)
    f = (lambda x: 100 * np.expm1(x)) if log else (lambda x: x)          # effect to exact %: 100(eˣ − 1); identity in levels
    s = 100 if log else 1                                                # spreads (SE, RMSE) to %: 1 log point ≈ 1%
    rows = {}                                                            # {method: row of the table}
    for m in METHODS:
        a, pre_rmse, post_rmse = tr[m]                                   # treated ATT, pre and post RMSE
        pe = np.array([p[m][0] for p in pl])                             # placebo ATTs
        se = pe.std(ddof=1)                                              # placebo SE (Arkhangelsky et al. 2021, Alg. 4)
        ratio = np.array([p[m][2] / max(p[m][1], 1e-12) for p in pl])   # placebo post/pre RMSE ratios (guard against 0)
        rows[m] = dict(att=f(a), se_placebo=s * se, ci_lo=f(a - 1.96 * se), ci_hi=f(a + 1.96 * se),  # ATT and 95% CI (asymmetric in %)
                       p_perm=(1 + (np.abs(pe) >= abs(a)).sum()) / (len(pe) + 1),                    # share of units with |ATT| ≥ treated's
                       p_rmse=(1 + (ratio >= post_rmse / pre_rmse).sum()) / (len(pe) + 1) if pre_rmse > 1e-8 else np.nan,  # same with RMSE ratios; NaN if the pre fit is exact
                       pre_rmse=s * pre_rmse, intime=f(it[m][0]), placebo_bias=s * pe.mean(),     # pre fit, in-time ATT, mean placebo ATT
                       placebo_rmse=s * np.sqrt((pe ** 2).mean()))     # out-of-sample error: placebo truth is 0, = √(SE² + bias²)
    return pd.DataFrame(rows).T.rename_axis("method")                    # one row per method


def plot(Y, hp, res, path, treated, pre, unit, ref):
    t, yp, cfs = Y.columns, Y.loc[treated].to_numpy(), fit_counterfactuals(Y, pre, treated, log=False, ftol=1e-12, **hp)[0]  # periods, actual, counterfactuals (levels)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1]))  # paths | gaps | ATTs
    ax[0].plot(t, yp, "k", lw=2.5, label=f"{treated} (actual)")     # actual path in black
    for m in METHODS:
        ax[0].plot(t, cfs[m], color=COLORS[m], lw=1.3, label=m)      # each counterfactual
        ax[1].plot(t, yp - cfs[m], color=COLORS[m], lw=1.3)          # each gap
    for a in ax[:2]:
        a.axvline(pre + 0.5, color="grey", ls="--", lw=1)            # treatment start
        a.grid(alpha=.3)
    ax[0].set(title=f"{treated} vs counterfactuals", ylabel=unit)
    ax[0].legend(fontsize=8, ncol=2)
    ax[1].axhline(0, color="k", lw=.8)                               # zero gap
    ax[1].set(title="Gap: actual − counterfactual", ylabel=unit)
    r = res.iloc[::-1]                                               # reversed, so the first method is on top
    y = np.arange(len(r))                                            # row positions
    ax[2].errorbar(r.att, y, xerr=[r.att - r.ci_lo, r.ci_hi - r.att], fmt="none", ecolor="grey", capsize=3)  # 95% placebo CIs
    ax[2].scatter(r.att, y, c=[COLORS[m] for m in r.index], s=60, zorder=3)  # ATTs
    for m, v in ref[1].items():
        ax[2].scatter(v, list(r.index).index(m), marker="x", c="k", s=50, zorder=4)  # reference values (truth or published)
    ax[2].axvline(0, color="k", lw=.8)                               # zero effect
    ax[2].set_yticks(y, r.index)                                     # method names
    ax[2].set(title=f"ATT {pre + 1}" + (f"–{t[-1]:.0f}" if t[-1] > pre + 1 else "") + ", 95% placebo CI"
              + (f"\n(x = {ref[0]})" if ref[1] else ""), xlabel=unit)  # post window and legend for x
    ax[2].grid(alpha=.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def report(Y, name, treated, pre, intime_pre, unit, hp, ref=("", {})):
    """Y: units x periods. pre: last untreated period. intime_pre: fake start for the in-time placebo (data up to pre).
    hp: (ridge α, lasso α, Ridge-λ half-life) for levels and for logs. ref: (label, {method: value}) marked with x.
    Prints the table, saves figures/{name}.png."""
    hp, hp_log = (dict(zip(["ridge_alpha", "lasso_alpha", "half_life"], h)) for h in hp)  # tuples to keyword args for fit_counterfactuals
    res = analyse(Y, hp, treated, pre, intime_pre)                   # everything in levels
    res[["att_pct", "ci_pct_lo", "ci_pct_hi"]] = analyse(Y, hp_log, treated, pre, intime_pre, log=True)[["att", "ci_lo", "ci_hi"]]  # ATT and CI in %, from logs
    res["t"], res["intime_se"] = res.att / res.se_placebo, (res.intime / res.se_placebo).abs()   # scale-free, to compare cases
    print(res.round(2).to_string())                                  # the table
    plot(Y, hp, res, ROOT / "figures" / f"{name}.png", treated, pre, unit, ref)  # the figure
