"""Simulated panels and placebo draws for testing causal-inference estimators.

All tables are "wide": one row per unit (region, store, ...), one column per week, holding a
positive KPI such as sales. Three building blocks:

- simulate_untreated(): a synthetic unit-by-week KPI with no treatment: a log-linear factor model
  with unit levels and trends, a common shock, unit loadings on a second factor, yearly
  seasonality and AR(1) noise.
- inject_effects(): multiplies chosen units' KPI by known effects from a start week on, either as
  a step or ramping up over several weeks. Returns the observed data and the truth separately,
  so an estimator only ever sees the observed data.
- placebo_draw(): one repetition of a placebo study on any untreated panel (simulated or real): a
  random start week and random (or deliberately chosen) pilot units, with a known effect.

Because the effect is known, an estimator's error is its estimate minus the truth.

Example:
    rng = np.random.default_rng(0)
    panel = simulate_untreated(seed=0)                                    # 23 regions x 54 weeks
    obs, truth = inject_effects(panel, {"R01": 0.10}, start=40, ramp=4)   # +10%, full from week 44
    obs, truth = placebo_draw(panel, rng, effect=0.05, n_treat=2)         # random start and pilots
"""
import numpy as np
import pandas as pd


def ar1(rng, shape, rho, sd, burn=100):
    """AR(1) noise along the last axis: e_t = rho * e_(t-1) + u_t, with u_t ~ N(0, sd^2).

    shape: output shape, e.g. (T,) for one series or (N, T) for N independent series.
    The first `burn` draws are discarded, so the series starts close to its stationary distribution.
    """
    if not -1 < rho < 1:
        raise ValueError(f"rho must lie in (-1, 1) for a stationary AR(1), got {rho}")
    shape = tuple(np.atleast_1d(shape))
    e = rng.normal(0, sd, shape[:-1] + (shape[-1] + burn,))       # innovations u_t
    for t in range(1, e.shape[-1]):
        e[..., t] += rho * e[..., t - 1]                          # in-place AR(1) recursion
    return e[..., burn:]


def simulate_untreated(seed=None, N=23, T=54, *, level=10.0, level_sd=0.18,
                       trend=(0.0012, 0.0007), common=(0.65, 0.018), factor=(0.75, 0.025),
                       loading=(0.8, 0.35), season=(0.025, 0.008), noise=(0.4, 0.025),
                       period=52, prefix="R"):
    """Wide N x T table of a positive KPI with no treatment effect (rows f"{prefix}01", ...; weeks 1..T).

    log y[i, t] = log(level) + a_i + b_i * t + c_t + lam_i * f_t + amp_i * sin(2 pi t / period + ph_i) + e[i, t]

    seed:     int, None, or a numpy Generator (passed to np.random.default_rng).
    level:    typical KPI level; a_i ~ N(0, level_sd^2) shifts each unit's level.
    trend:    (mean, sd) of each unit's weekly log growth b_i.
    common:   (rho, sd) of the AR(1) shock c_t shared by all units.
    factor:   (rho, sd) of the AR(1) factor f_t; loading = (mean, sd) of each unit's lam_i on it.
    season:   (mean, sd) of each unit's seasonal amplitude amp_i (phase ph_i uniform).
    noise:    (rho, sd) of each unit's own AR(1) noise e[i, t].
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    c = ar1(rng, (T,), *common)                                   # shock common to all units
    f = ar1(rng, (T,), *factor)                                   # factor, unit-specific loadings
    a = rng.normal(0, level_sd, (N, 1))                           # unit level
    b = rng.normal(*trend, (N, 1))                                # unit trend
    lam = rng.normal(*loading, (N, 1))                            # loading on the factor
    amp = rng.normal(*season, (N, 1))                             # seasonal amplitude
    ph = rng.uniform(0, 2 * np.pi, (N, 1))                        # seasonal phase
    logy = (np.log(level) + a + b * t + c + lam * f
            + amp * np.sin(2 * np.pi * t / period + ph) + ar1(rng, (N, T), *noise))
    width = len(str(N))                                           # R01..R23, R001..R100, ...
    return pd.DataFrame(np.exp(logy), index=[f"{prefix}{i + 1:0{width}d}" for i in range(N)],
                        columns=np.arange(1, T + 1))


def inject_effects(untreated, effects, start, ramp=0):
    """Add known multiplicative effects to an untreated wide table (simulated or real).

    untreated: wide unit x week table of a positive KPI, untreated everywhere; numeric week labels.
    effects:   {unit: effect}, e.g. {"R01": 0.10} for +10%. Each effect must be > -1.
    start:     label of the first treated week.
    ramp:      extra weeks until the full effect: the effect is effect * k / (ramp + 1) in the
               k-th treated week, so ramp=0 is a step and ramp=4 reaches the full effect in week 5.

    Returns (obs, truth), kept separate so the truth never leaks into the estimation:
    obs:   long table with columns region, week, y (observed KPI) and d (True for treated units
           from `start` on, including the ramp weeks).
    truth: one row per treated unit: pct = its average effect over the treated weeks in the table
           (0.10 = +10%), log = its average log effect.
    """
    wk = untreated.columns.to_numpy()
    unknown = [u for u in effects if u not in untreated.index]
    if unknown:                                                   # .loc would silently add NaN rows
        raise KeyError(f"units not in the table: {unknown}")
    if ramp < 0:
        raise ValueError(f"ramp must be >= 0, got {ramp}")
    if any(e <= -1 for e in effects.values()):
        raise ValueError("every effect must be > -1 (a -100% effect leaves nothing to log)")
    post = wk >= start                                            # treated weeks
    if effects and not post.any():
        raise ValueError(f"start {start} is after the last week {wk[-1]}")

    share = np.clip((wk - start + 1) / (ramp + 1), 0, 1)          # 0 before start, ramps up to 1
    units = list(effects)
    tau = pd.DataFrame(0.0, index=untreated.index, columns=untreated.columns)
    tau.loc[units] = np.outer(list(effects.values()), share)     # effect path of each treated unit
    y = untreated * (1 + tau)                                     # multiplicative effect
    d = pd.DataFrame(False, index=untreated.index, columns=untreated.columns)
    d.loc[units, post] = True

    n, T = untreated.shape
    obs = pd.DataFrame({"region": np.repeat(untreated.index.to_numpy(), T),  # unit by unit,
                        "week": np.tile(wk, n),                              # week by week
                        "y": y.to_numpy().ravel(),
                        "d": d.to_numpy().ravel()})
    treated = tau.loc[units, post]
    truth = pd.DataFrame({"pct": treated.mean(axis=1), "log": np.log1p(treated).mean(axis=1)})
    return obs, truth


def placebo_draw(untreated, rng, effect, n_treat=1, T_post=6, min_pre=24, rule="random", ramp=0):
    """One placebo repetition: a random start week, n_treat pilot units, and a known effect.

    The table is cut to the min_pre or more pre weeks before the start and the T_post weeks from it,
    so every draw has a full post period.
    rule: "random" picks the pilots at random; "fast_growth" picks the units with the steepest
          log-sales trend over the pre weeks, mimicking pilots placed where things already go well
          (a selection bias that estimators should be tested against).
    Returns (obs, truth) as in inject_effects().
    """
    N, T = untreated.shape
    if rule not in ("random", "fast_growth", None):               # None = "random", as before
        raise ValueError(f"unknown rule {rule!r}: use 'random' or 'fast_growth'")
    if T < min_pre + T_post:
        raise ValueError(f"{T} weeks < min_pre + T_post = {min_pre + T_post}")
    if not 1 <= n_treat <= N:
        raise ValueError(f"n_treat must be between 1 and {N}, got {n_treat}")

    n_pre = int(rng.integers(min_pre, T - T_post + 1))           # weeks before the start
    window = untreated.iloc[:, : n_pre + T_post]                  # pre weeks + post period
    start = window.columns[n_pre]                                 # label of the first treated week
    if rule == "fast_growth":                                     # steepest pre-period log trend
        pre = np.log(window.iloc[:, :n_pre].to_numpy(float))
        slope = np.polyfit(np.arange(n_pre), pre.T, 1)[0]         # one slope per unit
        treated = list(window.index[np.argsort(slope)[-n_treat:]])
    else:                                                         # random pilots
        treated = list(rng.choice(window.index, n_treat, replace=False))
    return inject_effects(window, {u: effect for u in treated}, start, ramp)


if __name__ == "__main__":                                        # quick demo: python Simulation.py
    rng = np.random.default_rng(0)
    panel = simulate_untreated(seed=0)
    print(f"Simulated panel: {panel.shape[0]} units x {panel.shape[1]} weeks")
    obs, truth = inject_effects(panel, {"R01": 0.10, "R02": -0.05}, start=40, ramp=4)
    print("\nStep-up over 5 weeks from week 40, truth over weeks 40-54:\n", truth.round(4))
    obs, truth = placebo_draw(panel, rng, effect=0.10, n_treat=2, rule="fast_growth")
    print(f"\nPlacebo draw: start week {obs.loc[obs.d, 'week'].min()}, "
          f"weeks {obs.week.min()}-{obs.week.max()}, pilots {list(truth.index)}")
