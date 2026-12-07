"""The eight methods of evals (submodule) on one treated unit: tuning, placebo inference, table and figure."""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.exceptions import ConvergenceWarning
from evals.methods import METHODS, fit_counterfactuals, penalized_coefs

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="SC: pilot")
ROOT = Path(__file__).parent
COLORS = dict(zip(METHODS, ['#e34948', '#6250d6', '#008300', '#1baf7a', '#eda100', '#2a78d6', '#eb6834', '#123c75']))


def fit(Y, unit, pre, hp, end=None):
    return fit_counterfactuals(Y, pre, unit, None if end is None else end - pre, log=False, ftol=1e-12, **hp)


def att(Y, unit, pre, hp, end=None):
    """{method: (ATT, pre RMSPE, post RMSPE)}."""
    t, yp, cfs, _ = fit(Y, unit, pre, hp, end)
    g = {m: yp - cfs[m] for m in METHODS}
    return {m: (g[m][t > pre].mean(), np.sqrt((g[m][t <= pre] ** 2).mean()), np.sqrt((g[m][t > pre] ** 2).mean())) for m in METHODS}


def tune(Y, fake_pre, end):
    """Penalties and Ridge-λ half-life with the lowest squared ATT over all units, fake start after fake_pre, data up to end."""
    Y = Y.loc[:, :end]
    t = Y.columns.to_numpy(float)
    pre = t <= fake_pre
    grid = dict(ridge_alpha=np.logspace(-2, 3, 21), lasso_alpha=Y.to_numpy().std() * np.logspace(-4, 0, 17),
                half_life=[0.5, 1, 2, 3, 4, 6, 8, 12, 1e9])
    err = {k: np.zeros(len(v)) for k, v in grid.items()}
    for u in Y.index:
        Yc, yp = Y.drop(index=u).to_numpy(), Y.loc[u].to_numpy()
        for j, k in enumerate(["ridge_alpha", "lasso_alpha"]):
            for i, a in enumerate(grid[k]):
                a0, B = penalized_coefs(Yc[:, pre].T, yp[pre], a, a)
                err[k][i] += (yp[~pre] - a0[j] - B[j] @ Yc[:, ~pre]).mean() ** 2
    hp = {k: grid[k][err[k].argmin()] for k in ["ridge_alpha", "lasso_alpha"]}
    for u in Y.index:
        Yc, yp = Y.drop(index=u).to_numpy(), Y.loc[u].to_numpy()
        g = yp - penalized_coefs(Yc[:, pre].T, yp[pre], hp["ridge_alpha"], hp["lasso_alpha"])[1][0] @ Yc
        for i, h in enumerate(grid["half_life"]):
            w = 0.5 ** ((fake_pre - t[pre]) / h)
            err["half_life"][i] += (g[~pre].mean() - w @ g[pre] / w.sum()) ** 2
    return {**hp, "half_life": grid["half_life"][err["half_life"].argmin()]}


def conventional_se(Y, treated, pre):
    """ITS: Newey-West (3 lags). DiD: TWFE clustered by unit."""
    t = Y.columns.to_numpy(float)
    its = sm.OLS(Y.loc[treated].to_numpy(), sm.add_constant(np.column_stack([t, t > pre]).astype(float))
                 ).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    d = Y.stack().reset_index().set_axis(["unit", "time", "y"], axis=1)
    X = pd.concat([((d.unit == treated) & (d.time > pre)).rename("D"),
                   pd.get_dummies(d[["unit", "time"]].astype(str), drop_first=True)], axis=1).astype(float)
    did = sm.OLS(d.y, sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.unit)[0]})
    return {"ITS": its.bse[2], "DiD": did.bse["D"]}


def analyse(Y, hp, treated, pre, intime_pre, log=False):
    """ATT, placebo SE and CI, permutation p-values, pre RMSPE and in-time placebo per method (logs: in %)."""
    Y = np.log(Y) if log else Y
    tr = att(Y, treated, pre, hp)
    pl = [att(Y.drop(index=treated), u, pre, hp) for u in Y.index if u != treated]
    it = att(Y, treated, intime_pre, hp, end=pre)
    f = (lambda x: 100 * np.expm1(x)) if log else (lambda x: x)
    s = 100 if log else 1
    rows = {}
    for m in METHODS:
        a, pre_rmspe, post_rmspe = tr[m]
        pe = np.array([p[m][0] for p in pl])
        se = pe.std(ddof=1)
        ratio = np.array([p[m][2] / max(p[m][1], 1e-12) for p in pl])
        rows[m] = dict(att=f(a), se_placebo=s * se, ci_lo=f(a - 1.96 * se), ci_hi=f(a + 1.96 * se),
                       p_perm=(1 + (np.abs(pe) >= abs(a)).sum()) / (len(pe) + 1),
                       p_rmspe=(1 + (ratio >= post_rmspe / pre_rmspe).sum()) / (len(pe) + 1) if pre_rmspe > 1e-8 else np.nan,
                       pre_rmspe=s * pre_rmspe, intime=f(it[m][0]), placebo_bias=s * pe.mean())
    return pd.DataFrame(rows).T.rename_axis("method")


def plot(Y, hp, res, path, treated, pre, unit, lit):
    t, yp, cfs, _ = fit(Y, treated, pre, hp)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1]))
    ax[0].plot(t, yp, "k", lw=2.5, label=f"{treated} (actual)")
    for m in METHODS:
        ax[0].plot(t, cfs[m], color=COLORS[m], lw=1.3, label=m)
        ax[1].plot(t, yp - cfs[m], color=COLORS[m], lw=1.3)
    for a in ax[:2]:
        a.axvline(pre + 0.5, color="grey", ls="--", lw=1)
        a.grid(alpha=.3)
    ax[0].set(title=f"{treated} vs counterfactuals", ylabel=unit)
    ax[0].legend(fontsize=8, ncol=2)
    ax[1].axhline(0, color="k", lw=.8)
    ax[1].set(title="Gap: actual − counterfactual", ylabel=unit)
    r = res.iloc[::-1]
    y = np.arange(len(r))
    ax[2].errorbar(r.att, y, xerr=[r.att - r.ci_lo, r.ci_hi - r.att], fmt="none", ecolor="grey", capsize=3)
    ax[2].scatter(r.att, y, c=[COLORS[m] for m in r.index], s=60, zorder=3)
    for m, v in lit.items():
        ax[2].scatter(v, list(r.index).index(m), marker="x", c="k", s=50, zorder=4)
    ax[2].axvline(0, color="k", lw=.8)
    ax[2].set_yticks(y, r.index)
    ax[2].set(title=f"ATT {pre + 1}" + (f"–{t[-1]:.0f}" if t[-1] > pre + 1 else "") + ", 95% placebo CI"
              + ("\n(x = Arkhangelsky et al. 2021)" if lit else ""), xlabel=unit)
    ax[2].grid(alpha=.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def report(Y, name, treated, pre, fake_pre, intime_pre, unit, lit={}):
    """Y: units x periods. pre: last untreated period. fake_pre: fake start for tuning; intime_pre: for the in-time
    placebo (both use data up to pre). Writes this case's rows of results.csv and figures/{name}.png."""
    hp, hp_log = tune(Y, fake_pre, pre), tune(np.log(Y), fake_pre, pre)
    res = analyse(Y, hp, treated, pre, intime_pre)
    res["se_conventional"] = pd.Series(conventional_se(Y, treated, pre))
    res[["att_pct", "ci_pct_lo", "ci_pct_hi"]] = analyse(Y, hp_log, treated, pre, intime_pre, log=True)[["att", "ci_lo", "ci_hi"]]
    res["t"], res["intime_se"] = res.att / res.se_placebo, (res.intime / res.se_placebo).abs()   # scale-free, to compare cases
    print(hp, res.round(2), sep="\n")
    out, tab = ROOT / "results.csv", pd.concat({name: res}, names=["case"]).round(3)
    if out.exists():
        old = pd.read_csv(out, index_col=[0, 1])
        tab = pd.concat([old.drop(index=name, level=0, errors="ignore"), tab])
    tab.to_csv(out)
    plot(Y, hp, res, ROOT / "figures" / f"{name}.png", treated, pre, unit, lit)
