# Performance Evaluation as Causal Inference Analysis
Using causal inference and counterfactual analysis for performance evaluation: one treated unit (a player, a state) against a counterfactual built from its peers. Two applications, Barry Bonds' 2001 home runs and California's Proposition 99, each estimated with the eight methods of [evals](https://github.com/dr-armani/evals).

| Path | What it is |
|---|---|
| `prop99.py` | Prop 99: loads the panel and runs the eight methods; writes `results/prop99.csv` and `figures/prop99.png` |
| `bonds.py` | Bonds' 2001 home runs with the eight methods; writes `results/bonds.csv` and `figures/bonds.png` |
| `compare.py` | Puts the two result tables side by side; writes `results/comparison.csv` (see "Comparing the two cases") |
| `analysis.py` | Shared by both: calls `fit_counterfactuals()` from evals, tunes the penalties, runs the placebo inference, and makes the table and figure (`report()`) |
| `evals/` | [evals](https://github.com/dr-armani/evals) as a git submodule; `evals/methods.py` holds the eight estimators (ITS, DiD, SC, SDiD, OLS, Ridge, Lasso, Ridge-λ) |
| `baseball.py` | Short stand-alone SDiD example: Bonds' 2001 home runs against a counterfactual from peer players, with a bonus paid per home run above it |
| `simulation.py` | Helpers to test estimators on data with a known effect: simulate a unit-by-week panel, add effects as a step or a gradual ramp, and draw placebo pilots on any panel, at random or by fastest pre-period growth. Run `python simulation.py` for a short demo |
| `notebooks/` | `baseball.ipynb` (the SDiD example) and `synthetic_control_prop99.ipynb` (step-by-step synthetic control for Prop 99; figures `figures/scm_*.png`) |
| `results/`, `figures/` | Output tables and figures |

Clone with the submodule: `git clone --recurse-submodules https://github.com/dr-armani/SDiD` (or `git submodule update --init` in an existing clone). The data are downloaded on each run.

A comparison of the eight methods on Walmart store sales is in [evals](https://github.com/dr-armani/evals).

**Inference, the same in both applications**
- **Placebo SE**: sd of the ATTs with each control unit as the treated unit (Arkhangelsky et al. 2021, Alg. 4); 95% CI = ATT ± 1.96 SE. **Perm. p**: share of all units with |ATT| ≥ the treated unit's. **RMSPE-ratio p**: rank of the post/pre RMSPE ratio (Abadie et al. 2010).
- **Conv. SE**: ITS Newey-West (3 lags), DiD TWFE clustered by unit. **In-time placebo**: a fake start before the real one, using pre-period data only (truth 0). **ATT (%)**: the same method on logs.
- Ridge α, Lasso α and the Ridge-λ half-life are tuned on pre-period data only: each unit as pseudo-treated with a fake start.
- OLS has more coefficients than pre periods, so it is the minimum-norm fit: it interpolates the pre period (pre RMSPE 0), so its RMSPE-ratio p is not reported.


## Baseball: Barry Bonds' 2001 home runs

`python bonds.py` uses the Lahman batting data: the 60 players with at least 300 at-bats in every season 1995–2001. Treated: Bonds in 2001 (73 HR); pre = 1995–2000 (6 seasons), controls = the other 59 players. Tuning: fake start in 1999; in-time placebo: fake start in 2000.

![Bonds vs counterfactuals, gaps, and ATTs with placebo CIs](figures/bonds.png)

| Method | ATT (HR) | Placebo SE | 95% CI | Perm. p | RMSPE-ratio p | Conv. SE | Pre RMSPE | In-time placebo (2000) | ATT (%, logs) |
|---|---|---|---|---|---|---|---|---|---|
| ITS | +28.5 | 9.1 | [10.7, 46.4] | 0.02 | 0.05 | 3.2 | 4.7 | +12.7 | +66 |
| DiD | +33.6 | 9.8 | [14.3, 52.9] | 0.03 | 0.02 | 1.4 | 5.5 | +11.3 | +93 |
| SC | +29.1 | 9.9 | [9.6, 48.6] | 0.03 | 0.35 | — | 4.9 | +20.0 | +74 |
| SDiD | +35.8 | 8.9 | [18.3, 53.2] | 0.02 | 0.03 | — | 1.8 | +13.0 | +122 |
| OLS | +36.0 | 9.4 | [17.6, 54.5] | 0.02 | — | — | 0.0 | +14.9 | +123 |
| Ridge | +33.8 | 9.0 | [16.1, 51.4] | 0.02 | 0.02 | — | 2.4 | +12.1 | +90 |
| Lasso | +33.8 | 9.7 | [14.8, 52.8] | 0.03 | 0.02 | — | 5.4 | +11.8 | +88 |
| Ridge-λ | +32.3 | 8.8 | [15.1, 49.5] | 0.02 | 0.02 | — | 2.8 | +12.6 | +72 |

**Findings**
- All methods find +28 to +36 home runs above a counterfactual of 37–45. SDiD's +35.8 matches `baseball.py`. Every CI excludes 0 and every perm. p is 1/60 or 2/60 (the minimum is 1/60); the one larger placebo is Luis Gonzalez (31 → 57 HR in 2001).
- Every method fails the in-time placebo (+11 to +20): Bonds' rise began in 2000 (49 HR). Part of it is in the pre-period baseline, so a 2001 start likely understates his lift.
- SC fits worst among the weighting methods (pre RMSPE 4.9, RMSPE-ratio p 0.35): Bonds sits near the top of the peer distribution, where no convex mix of peers matches him. SDiD's intercept fixes the level (RMSPE 1.8).
- With only 4–6 pre seasons, the tuned Lasso drops every peer, so its counterfactual is Bonds' own pre mean (flat line).
- Placebo SEs are 9–10 HR for every method. Conventional SEs badly understate them (DiD 1.4, ITS 3.2). Log CIs are very wide (players with few home runs swing a lot in logs), so levels are the better scale here.


## California Proposition 99

In November 1988 California raised the cigarette tax by 25 cents a pack and funded anti-smoking campaigns. The panel is the Abadie-Diamond-Hainmueller cigarette sales data (packs per capita, 39 states, 1970–2000; from the [synthdid](https://github.com/synth-inference/synthdid) repo). Treatment starts in 1989; ATT = mean gap over 1989–2000.

### Eight methods compared

`python prop99.py` downloads the panel and runs the eight methods. Tuning: fake start in 1983 (levels: α = 10, 1.82, half-life 0.5 years); in-time placebo: fake start in 1981.

![California vs counterfactuals, gaps, and ATTs with placebo CIs](figures/prop99.png)

| Method | ATT (packs) | Placebo SE | 95% CI | Perm. p | RMSPE-ratio p | Conv. SE | Pre RMSPE | In-time placebo (1981) | ATT (%, logs) |
|---|---|---|---|---|---|---|---|---|---|
| ITS | −23.6 | 7.6 | [−38.6, −8.7] | 0.23 | 0.13 | 6.9 | 6.1 | −9.5 | −25.9 |
| DiD | −27.3 | 17.5 | [−61.7, 7.0] | 0.10 | 0.10 | 2.8 | 7.2 | −11.0 | −34.4 |
| SC | −19.5 | 10.8 | [−40.6, 1.6] | 0.08 | 0.08 | — | 1.7 | −3.3 | −26.2 |
| SDiD | −15.6 | 9.5 | [−34.2, 3.0] | 0.05 | 0.03 | — | 1.8 | −1.6 | −24.9 |
| OLS | −15.4 | 14.7 | [−44.3, 13.5] | 0.18 | — | — | 0.0 | −3.2 | −20.6 |
| Ridge | −19.9 | 13.0 | [−45.4, 5.6] | 0.18 | 0.03 | — | 1.1 | −12.8 | −26.7 |
| Lasso | −25.8 | 15.4 | [−56.0, 4.4] | 0.13 | 0.08 | — | 2.4 | −19.0 | −27.3 |
| Ridge-λ | −18.5 | 13.1 | [−44.1, 7.1] | 0.18 | 0.13 | — | 1.8 | −11.6 | −25.2 |

Check against Arkhangelsky et al. (2021, Table 1): SDiD −15.6 (−15.6 here), SC −19.6 (−19.5), DiD −27.3 (−27.3).

**Findings**
- All methods find a large drop (−15 to −27 packs, −21% to −34%). Only SDiD reaches p ≤ 0.05 on the permutation test; SC, SDiD and Ridge pass on the RMSPE ratio.
- SDiD and SC have the best balance of pre fit (RMSPE ≈ 1.7) and in-time placebo (−1.6 and −3.3). DiD fails the parallel-trends check (pre RMSPE 7.2, in-time placebo −11).
- Ridge, Lasso and Ridge-λ fit the pre years closely but fail the in-time placebo (−12 to −19): with 11–19 pre years and 38 controls they overfit. Their advantage on the 143-week Walmart panel does not carry over to this short panel.
- ITS has the tightest placebo SE (7.6) but the placebo ATTs average −18.5: most states fell faster than their 1970–88 trend, so its estimate is mostly a common post-1988 decline (perm. p 0.23).
- Conventional SEs badly understate uncertainty with one treated unit: DiD's clustered SE is 2.8 against a placebo SE of 17.5.

### Synthetic control notebook

`notebooks/synthetic_control_prop99.ipynb` walks through the synthetic control method alone. "Synthetic California" is a weighted average of mostly Utah, Nevada and Delaware, matched on pre-1989 smoking. Prop 99 cut consumption by about 19 packs per person per year over 1989–2000 (about 24% below the counterfactual); the gap reached 27.5 packs by 2000, 231 packs per person in total. In the placebo test (each of the 38 donor states as the treated unit), only 1 state has a larger gap than California: pseudo p ≈ 0.05.


## Comparing the two cases

`python compare.py` puts both result tables side by side in `results/comparison.csv`. The outcomes differ (packs vs home runs), so the comparison uses scale-free measures: t = ATT / placebo SE, and the in-time placebo in placebo SEs.

| Method | ATT: Prop 99 (packs) | ATT: Bonds (HR) | t: Prop 99 | t: Bonds | Perm. p: Prop 99 | Perm. p: Bonds | Placebo SE rank: Prop 99 | Placebo SE rank: Bonds | \|In-time\| / SE: Prop 99 | \|In-time\| / SE: Bonds |
|---|---|---|---|---|---|---|---|---|---|---|
| ITS | −23.6 | +28.5 | −3.1 | 3.1 | 0.23 | 0.02 | 1 | 4 | 1.24 | 1.40 |
| DiD | −27.3 | +33.6 | −1.6 | 3.4 | 0.10 | 0.03 | 8 | 7 | 0.63 | 1.14 |
| SC | −19.5 | +29.1 | −1.8 | 2.9 | 0.08 | 0.03 | 3 | 8 | 0.31 | 2.01 |
| SDiD | −15.6 | +35.8 | −1.6 | 4.0 | 0.05 | 0.02 | 2 | 2 | 0.17 | 1.46 |
| OLS | −15.4 | +36.0 | −1.0 | 3.8 | 0.18 | 0.02 | 6 | 5 | 0.22 | 1.59 |
| Ridge | −19.9 | +33.8 | −1.5 | 3.8 | 0.18 | 0.02 | 4 | 3 | 0.99 | 1.35 |
| Lasso | −25.8 | +33.8 | −1.7 | 3.5 | 0.13 | 0.03 | 7 | 6 | 1.23 | 1.22 |
| Ridge-λ | −18.5 | +32.3 | −1.4 | 3.7 | 0.18 | 0.02 | 5 | 1 | 0.89 | 1.43 |

(Rank 1 = smallest placebo SE.)

**Findings**
- **Bonds is the clearer effect.** Every method puts it 3–4 placebo SEs from zero (p ≤ 0.03). Prop 99 is 1–2 SEs for every method except ITS, and only SDiD reaches p = 0.05. ITS's −3.1 is misleading: its placebo ATTs average −18.5, so most of it is the common post-1988 decline.
- **The choice of method matters more for Prop 99.** Its placebo SEs range from 7.6 to 17.5, against 8.8 to 9.9 for Bonds. With 6 pre seasons and one post season there is little for weighting or regression to exploit, so every method lands close to DiD.
- **SDiD is the most consistent.** It has the second-smallest placebo SE in both cases, a pre RMSPE of about 1.8 in both, the best in-time placebo for Prop 99, and the largest t for Bonds.
- **SC suffers when the treated unit is extreme.** It is third for Prop 99 on both SE and in-time placebo, but last on both for Bonds, who sits at the top of his peers.
- **The regression methods switch places.** Ridge, Lasso and Ridge-λ overfit Prop 99 (in-time placebo 0.9–1.2 SEs, the worst after ITS), but for Bonds Ridge-λ has the smallest placebo SE and Ridge the third smallest.
- **The in-time placebo cannot rank methods for Bonds.** His rise began in 2000, so every method misses it by 1.1–2.0 SEs; that is a real change, not method bias.


## Requirements

```bash
pip install -r requirements.txt
```

## References

- Abadie, A., Diamond, A., & Hainmueller, J. (2010). Synthetic control methods for comparative case studies. *JASA*, 105(490), 493–505.
- Arkhangelsky, D., Athey, S., Hirshberg, D. A., Imbens, G. W., & Wager, S. (2021). Synthetic difference-in-differences. *American Economic Review*, 111(12), 4088–4118.
