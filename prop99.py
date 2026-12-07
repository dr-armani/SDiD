"""California Proposition 99 (1988 tobacco tax): the eight estimators of dr-armani/evals on the
Abadie-Diamond-Hainmueller (2010) panel of cigarette sales, 39 states x 1970-2000.

Treated unit: California, from 1989 (pre = 1970-1988, 19 years; post = 1989-2000, 12 years).
Controls: the other 38 states (ADH's donor pool, which already excludes states with large tobacco programs).
Outcome: packs per capita (levels, the classic scale); every method is also run on log packs (% effect).

Methods (ported from https://github.com/dr-armani/evals, evals.py):
ITS, DiD, SC, SDiD, OLS, Ridge, Lasso, Ridge-lambda.
Changes for this panel:
- OLS has 39 coefficients and only 19 pre years, so it is the minimum-norm least-squares fit (it interpolates the pre years).
- The Ridge / Lasso penalties and the Ridge-lambda half-life are tuned without the post period: every state in turn is a
  pseudo-treated unit with a fake start in 1983 (pre 1970-1982, post 1983-1988), and the value with the lowest RMSE wins.

Inference, the same for every method:
- Placebo SE (Arkhangelsky et al. 2021, Algorithm 4): sd of the estimates with each control state as the treated unit
  (California dropped). 95% CI = estimate +/- 1.96 SE.
- Permutation p-values among the 39 states: by |ATT|, and by ADH's post/pre RMSPE ratio.
- Conventional SE where a method has one: ITS (Newey-West, 3 lags) and DiD (TWFE, SE clustered by state).
Pre-trend fit: California's pre-period RMSPE, and an in-time placebo with a fake start in 1981 (data up to 1988 only).

Run: python prop99.py  -> prints the table, writes prop99_results.csv and figures/prop99.png
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.optimize import minimize
from sklearn.linear_model import Lasso
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # lasso on 13-19 rows; max_iter is high enough

URL = "https://raw.githubusercontent.com/synth-inference/synthdid/master/data/california_prop99.csv"
TREATED, PRE = "California", 1988                     # last untreated year
METHODS = ['ITS', 'DiD', 'SC', 'SDiD', 'OLS', 'Ridge', 'Lasso', 'Ridge-λ']
PALETTE = ['#e34948', '#6250d6', '#008300', '#1baf7a', '#eda100', '#2a78d6', '#eb6834', '#123c75']   # same as evals
COLORS = dict(zip(METHODS, PALETTE))


# ---------------------------------------------------------------- data
def load():
    """Wide table: one row per state, one column per year, packs per capita."""
    d = pd.read_csv(URL, sep=";")
    Y = d.pivot(index="State", columns="Year", values="PacksPerCapita").sort_index(axis=1)
    assert Y.shape == (39, 31) and not Y.isna().any().any()
    return Y


# ---------------------------------------------------------------- estimators (from evals.py)
def fit_weights(X, target, intercept=True, l2=0.0):
    """Weights in [0, 1] summing to 1 (plus a free intercept if `intercept`) minimising
    ||X w + b - target||^2 + l2 ||w||^2. Used for SC and both SDiD weight sets."""
    X, target = np.asarray(X, float), np.asarray(target, float)
    sc = np.abs(target).mean() or 1.0                  # rescale so SLSQP's tolerances suit levels and logs alike
    X, target, l2 = X / sc, target / sc, l2 / sc ** 2  # same minimiser w (the intercept is rescaled, and dropped)
    n = X.shape[1]
    if intercept:
        X = np.column_stack([X, np.ones(len(X))])
    k = X.shape[1] - n
    pen = np.r_[np.full(n, l2), np.zeros(k)]
    res = minimize(lambda z: np.sum((X @ z - target) ** 2) + pen @ z ** 2,
                   x0=np.r_[np.ones(n) / n, np.zeros(k)],
                   jac=lambda z: 2 * X.T @ (X @ z - target) + 2 * pen * z,
                   bounds=[(0, 1)] * n + [(None, None)] * k,
                   constraints={"type": "eq", "fun": lambda z: z[:n].sum() - 1,
                                "jac": lambda z: np.r_[np.ones(n), np.zeros(k)]},
                   method="SLSQP", options={"maxiter": 1000, "ftol": 1e-12})
    if not res.success and res.status != 8:           # 8: no descent direction, at the optimum within tolerance
        raise RuntimeError(res.message)
    return res.x[:n]


def penalized_coefs(X, y, ridge_alpha, lasso_alpha):
    """Ridge (closed form) and Lasso of y on standardised X; intercept unpenalised. Returns intercepts (2,), coefs (2, n)."""
    mu, sd = X.mean(0), X.std(0)
    Z, yc = (X - mu) / sd, y - y.mean()
    ridge = np.linalg.solve(Z.T @ Z + ridge_alpha * np.eye(Z.shape[1]), Z.T @ yc)
    lasso = Lasso(alpha=lasso_alpha, fit_intercept=False, max_iter=100000).fit(Z, yc).coef_
    B = np.vstack([ridge, lasso]) / sd
    return y.mean() - B @ mu, B


def fit_counterfactuals(Y, unit, pre, hp, end=None):
    """Counterfactuals of `unit` (every year up to `end`) from the other rows of Y, by the eight methods.
    Y: wide table (already logged if wanted). hp: dict(ridge, lasso, half_life). Returns years, actual, {method: cf}, {method: weights}."""
    if end is not None:
        Y = Y.loc[:, Y.columns <= end]
    t = Y.columns.to_numpy(float)
    is_pre = t <= pre
    n_pre, n_post = is_pre.sum(), (~is_pre).sum()
    Yc, yp = Y.drop(index=unit).to_numpy(), Y.loc[unit].to_numpy()
    Yc_pre, Yc_post = Yc[:, is_pre], Yc[:, ~is_pre].mean(1)
    yp_pre, n_ctrl = yp[is_pre], len(Yc)
    cfs, wts = {}, {}

    X = np.column_stack([np.ones_like(t), t, t > pre])                      # ITS: level, trend, jump
    b = np.linalg.lstsq(X, yp, rcond=None)[0]
    cfs["ITS"] = b[0] + b[1] * t

    cfs["DiD"] = Yc.mean(0) + yp_pre.mean() - Yc_pre.mean()                 # DiD
    wts["DiD"] = np.full(n_ctrl, 1 / n_ctrl)

    w = fit_weights(Yc_pre.T, yp_pre, intercept=False)                      # SC
    cfs["SC"], wts["SC"] = w @ Yc, w

    l2 = np.sqrt(n_post) * np.diff(Yc_pre, axis=1).var(ddof=1) * n_pre      # SDiD: zeta^2 * T_pre
    w = fit_weights(Yc_pre.T, yp_pre, l2=l2)
    lam = fit_weights(Yc_pre, Yc_post)
    cfs["SDiD"], wts["SDiD"] = w @ Yc + (yp_pre - w @ Yc_pre) @ lam, w

    beta = np.linalg.pinv(np.column_stack([np.ones(n_pre), Yc_pre.T])) @ yp_pre   # OLS, minimum norm (n_pre < n_ctrl + 1)
    cfs["OLS"], wts["OLS"] = beta[0] + beta[1:] @ Yc, beta[1:]

    a, B = penalized_coefs(Yc_pre.T, yp_pre, hp["ridge"], hp["lasso"])     # Ridge, Lasso
    cfs["Ridge"], wts["Ridge"] = a[0] + B[0] @ Yc, B[0]
    cfs["Lasso"], wts["Lasso"] = a[1] + B[1] @ Yc, B[1]

    lam_r = 0.5 ** ((pre - t[is_pre]) / hp["half_life"])                     # Ridge-λ: recency-weighted intercept
    lam_r /= lam_r.sum()
    cfs["Ridge-λ"], wts["Ridge-λ"] = B[0] @ Yc + lam_r @ (yp_pre - B[0] @ Yc_pre), B[0]
    return t, yp, cfs, wts


def att(Y, unit, pre, hp, end=None):
    """Mean post-period gap (actual - cf) per method, plus pre and post RMSPE."""
    t, yp, cfs, _ = fit_counterfactuals(Y, unit, pre, hp, end)
    post = t > pre
    out = {}
    for m in METHODS:
        g = yp - cfs[m]
        out[m] = (g[post].mean(), np.sqrt((g[~post] ** 2).mean()), np.sqrt((g[post] ** 2).mean()))
    return out


# ---------------------------------------------------------------- tuning (pre-1989 data only)
def tune(Y, fake_pre=1982, end=PRE):
    """Ridge alpha, Lasso alpha and Ridge-λ half-life with the lowest RMSE over all 39 states as pseudo-treated,
    fake start after `fake_pre`, data up to `end` (true effect 0). Ridge and Lasso are tuned separately."""
    Yt = Y.loc[:, Y.columns <= end]
    t = Yt.columns.to_numpy(float)
    is_pre = t <= fake_pre
    scale = Yt.to_numpy().std()
    grids = dict(ridge=np.logspace(-2, 3, 21), lasso=scale * np.logspace(-4, 0, 17), half_life=[0.5, 1, 2, 3, 4, 6, 8, 12, 1e9])
    err = {k: np.zeros(len(v)) for k, v in grids.items()}
    for u in Yt.index:
        Yc, yp = Yt.drop(index=u).to_numpy(), Yt.loc[u].to_numpy()
        X, y = Yc[:, is_pre].T, yp[is_pre]
        mu, sd = X.mean(0), X.std(0)
        Z, yc = (X - mu) / sd, y - y.mean()
        for i, a in enumerate(grids["ridge"]):
            b = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ yc) / sd
            err["ridge"][i] += (yp[~is_pre].mean() - (y.mean() - b @ mu + b @ Yc[:, ~is_pre]).mean()) ** 2
        for i, a in enumerate(grids["lasso"]):
            b = Lasso(alpha=a, fit_intercept=False, max_iter=100000).fit(Z, yc).coef_ / sd
            err["lasso"][i] += (yp[~is_pre].mean() - (y.mean() - b @ mu + b @ Yc[:, ~is_pre]).mean()) ** 2
    best = dict(ridge=grids["ridge"][err["ridge"].argmin()], lasso=grids["lasso"][err["lasso"].argmin()])
    for u in Yt.index:                                             # half-life given the tuned ridge alpha
        Yc, yp = Yt.drop(index=u).to_numpy(), Yt.loc[u].to_numpy()
        _, B = penalized_coefs(Yc[:, is_pre].T, yp[is_pre], best["ridge"], best["lasso"])
        gap = yp - B[0] @ Yc                                       # pilot minus fitted controls, every year
        for i, h in enumerate(grids["half_life"]):
            lam = 0.5 ** ((fake_pre - t[is_pre]) / h)
            err["half_life"][i] += (gap[~is_pre].mean() - lam @ gap[is_pre] / lam.sum()) ** 2
    best["half_life"] = grids["half_life"][err["half_life"].argmin()]
    return best


# ---------------------------------------------------------------- inference
def conventional_se(Y, treated=TREATED, pre=PRE):
    """ITS: Newey-West SE of the jump (3 lags). DiD: TWFE with SE clustered by unit."""
    yp, t = Y.loc[treated].to_numpy(), Y.columns.to_numpy(float)
    X = sm.add_constant(np.column_stack([t, (t > pre).astype(float)]))
    its = sm.OLS(yp, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    long = Y.stack().reset_index().set_axis(["unit", "time", "y"], axis=1)
    long["D"] = ((long.unit == treated) & (long.time > pre)).astype(float)
    Xd = pd.get_dummies(long[["unit", "time"]].astype(str), drop_first=True).astype(float)
    Xd = sm.add_constant(pd.concat([long[["D"]], Xd], axis=1))
    did = sm.OLS(long.y, Xd).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(long.unit)[0]})
    return {"ITS": its.bse[2], "DiD": did.bse["D"]}


def analyse(Y, hp, log=False, treated=TREATED, pre=PRE, intime_pre=1980):
    """Treated unit's ATT, placebo distribution and diagnostics for one scale."""
    Yw = np.log(Y) if log else Y
    ca = att(Yw, treated, pre, hp)
    plac = {u: att(Yw.drop(index=treated), u, pre, hp) for u in Y.index if u != treated}   # every control as placebo
    allu = {**plac, treated: ca}
    intime = att(Yw, treated, intime_pre, hp, end=pre)               # fake start after intime_pre, data up to pre
    rows = []
    for m in METHODS:
        est = ca[m][0]
        pe = np.array([plac[u][m][0] for u in plac])
        se = pe.std(ddof=1)
        ratio = {u: allu[u][m][2] / max(allu[u][m][1], 1e-12) for u in allu}
        conv = lambda x: 100 * np.expm1(x) if log else x
        rows.append(dict(method=m, att=conv(est), se_placebo=(100 * se if log else se),
                         ci_lo=conv(est - 1.96 * se), ci_hi=conv(est + 1.96 * se),
                         p_perm=np.mean([abs(allu[u][m][0]) >= abs(est) for u in allu]),
                         p_rmspe=np.mean([ratio[u] >= ratio[treated] for u in allu]),
                         pre_rmspe=(100 * ca[m][1] if log else ca[m][1]),
                         intime=conv(intime[m][0]), placebo_bias=(100 * pe.mean() if log else pe.mean())))
    return pd.DataFrame(rows).set_index("method")


# ---------------------------------------------------------------- figure
def plot(Y, hp, res, path, treated, pre, label, unit, lit):
    t, yp, cfs, _ = fit_counterfactuals(Y, treated, pre, hp)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1]))
    ax[0].plot(t, yp, "k", lw=2.5, label=f"{label} (actual)")
    for m in METHODS:
        ax[0].plot(t, cfs[m], color=COLORS[m], lw=1.3, label=m)
        ax[1].plot(t, yp - cfs[m], color=COLORS[m], lw=1.3, label=m)
    for a in ax[:2]:
        a.axvline(pre + 0.5, color="grey", ls="--", lw=1)
        a.grid(alpha=.3)
    ax[0].set(title=f"{label} vs counterfactuals", ylabel=unit)
    ax[1].axhline(0, color="k", lw=.8)
    ax[1].set(title="Gap: actual − counterfactual", ylabel=unit)
    ax[0].legend(fontsize=8, ncol=2)
    r = res.iloc[::-1]
    y = np.arange(len(r))
    ax[2].errorbar(r.att, y, xerr=[r.att - r.ci_lo, r.ci_hi - r.att], fmt="none", ecolor="grey", capsize=3)
    ax[2].scatter(r.att, y, c=[COLORS[m] for m in r.index], s=60, zorder=3)
    for m, v in lit.items():
        ax[2].scatter(v, list(r.index).index(m), marker="x", c="k", s=50, zorder=4)
    ax[2].axvline(0, color="k", lw=.8)
    ax[2].set_yticks(y, r.index)
    ax[2].set(title=f"ATT {pre + 1}" + (f"–{t[-1]:.0f}" if t[-1] > pre + 1 else "") + ", 95% placebo CI" + ("\n(x = Arkhangelsky et al. 2021)" if lit else ""), xlabel=unit)
    ax[2].grid(alpha=.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def report(Y, name, treated, pre, fake_pre, intime_pre, label, unit, lit={}):
    """Tune, estimate (levels and logs), print, write {name}_results.csv and figures/{name}.png."""
    hp, hp_log = tune(Y, fake_pre, pre), tune(np.log(Y), fake_pre, pre)
    print("Tuned (levels):", {k: round(v, 4) for k, v in hp.items()})
    print("Tuned (logs):  ", {k: round(v, 6) for k, v in hp_log.items()})
    kw = dict(treated=treated, pre=pre, intime_pre=intime_pre)
    res = analyse(Y, hp, **kw)
    res["se_conventional"] = pd.Series(conventional_se(Y, treated, pre))
    res_log = analyse(Y, hp_log, log=True, **kw)
    res["att_pct"], res["ci_pct_lo"], res["ci_pct_hi"] = res_log.att, res_log.ci_lo, res_log.ci_hi
    pd.set_option("display.width", 200)
    print(res.round(2))
    res.round(3).to_csv(f"{name}_results.csv")
    plot(Y, hp, res, f"figures/{name}.png", treated, pre, label, unit, lit)
    return res


if __name__ == "__main__":
    report(load(), "prop99", TREATED, PRE, 1982, 1980, "California", "Packs per capita",
           lit={"SDiD": -15.6, "SC": -19.6, "DiD": -27.3})          # Arkhangelsky et al. (2021), Table 1
