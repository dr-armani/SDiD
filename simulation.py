"""Simulated: 23 regions x 54 weeks of sales from a log-linear factor model; R01 gets +10% from week 41 (known truth)."""
import numpy as np
import pandas as pd
from analysis import METHODS, report

rng = np.random.default_rng(0)
N, t = 23, np.arange(54)
def ar1(rho, sd, n=1):                                   # AR(1) noise, 100 burn-in weeks
    e = rng.normal(0, sd, (n, 154))
    for s in range(1, 154): e[:, s] += rho * e[:, s - 1]
    return e[:, 100:]
u = lambda m, s: rng.normal(m, s, (N, 1))                # unit-level draws
logy = (np.log(10) + u(0, .18) + u(.0012, .0007) * t + ar1(.65, .018) + u(.8, .35) * ar1(.75, .025)
        + u(.025, .008) * np.sin(2 * np.pi * t / 52 + rng.uniform(0, 2 * np.pi, (N, 1))) + ar1(.4, .025, N))
Y = pd.DataFrame(np.exp(logy), index=[f"R{i:02d}" for i in range(1, N + 1)], columns=t + 1)
truth = 0.1 * Y.loc["R01", 41:].mean()
Y.loc["R01", 41:] *= 1.1
# hp: (ridge α, lasso α, Ridge-λ half-life) for levels and logs, optimal in a pre-period placebo with fake start week 31
report(Y, "simulation", treated="R01", pre=40, intime_pre=32, hp=((10, 0.01708, 1), (10, 0.001702, 1)), unit="Sales",
       ref=("truth", dict.fromkeys(METHODS, truth)))