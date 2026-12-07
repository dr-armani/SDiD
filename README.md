# Performance Evaluation as Causal Inference Analysis 
Using causal inference and counterfactual analysis for performance evaluation

| File | What it is |
|---|---|
| `SDiD.py`, `SDiD.ipynb` | A short synthetic difference-in-differences (SDiD) example on baseball data: Barry Bonds' 2001 home runs against a counterfactual built from peer players, with a bonus paid per home run above it |
| `Prop99.py` | California Proposition 99 (1988 tobacco tax) on the Abadie-Diamond-Hainmueller panel (39 states, 1970–2000), estimated with the eight methods of [evals](https://github.com/dr-armani/evals); see below |
| `Simulation.py` | Helpers to test estimators on data with a known effect: simulate a unit-by-week panel, add effects as a step or a gradual ramp, and draw placebo pilots on any panel (simulated or real), at random or by fastest pre-period growth. Run `python Simulation.py` for a short demo |

A full comparison of seven methods on Walmart store sales is in [evals](https://github.com/dr-armani/evals).


## California Proposition 99: eight methods compared

`python Prop99.py` downloads the panel (packs per capita; from the [synthdid](https://github.com/synth-inference/synthdid) repo), runs ITS, DiD, SC, SDiD, OLS, Ridge, Lasso and Ridge-λ (ported from `evals.py`), and writes `prop99_results.csv` and `figures/prop99.png`. Treatment starts in 1989; ATT = mean gap over 1989–2000.

![California vs counterfactuals, gaps, and ATTs with placebo CIs](figures/prop99.png)

| Method | ATT (packs) | Placebo SE | 95% CI | Perm. p | RMSPE-ratio p | Conv. SE | Pre RMSPE | In-time placebo (1981) | ATT (%, logs) |
|---|---|---|---|---|---|---|---|---|---|
| ITS | −23.6 | 7.6 | [−38.6, −8.7] | 0.23 | 0.13 | 6.9 | 6.1 | −9.5 | −25.9 |
| DiD | −27.3 | 17.5 | [−61.7, 7.0] | 0.10 | 0.10 | 2.8 | 7.2 | −11.0 | −34.4 |
| SC | −19.5 | 10.8 | [−40.6, 1.6] | 0.08 | 0.08 | — | 1.7 | −3.3 | −26.2 |
| SDiD | −15.6 | 9.5 | [−34.2, 3.0] | 0.05 | 0.03 | — | 1.8 | −1.6 | −24.9 |
| OLS | −15.4 | 14.7 | [−44.3, 13.5] | 0.18 | 0.61 | — | 0.0 | −3.2 | −20.6 |
| Ridge | −19.9 | 13.0 | [−45.4, 5.6] | 0.18 | 0.03 | — | 1.1 | −12.8 | −26.7 |
| Lasso | −25.8 | 15.4 | [−56.0, 4.4] | 0.13 | 0.08 | — | 2.4 | −19.0 | −27.3 |
| Ridge-λ | −18.5 | 13.1 | [−44.1, 7.1] | 0.18 | 0.13 | — | 1.8 | −11.6 | −25.2 |

- **Placebo SE**: sd of the ATTs with each of the 38 control states as the treated unit (Arkhangelsky et al. 2021, Alg. 4). **Perm. p**: share of the 39 states with |ATT| ≥ California's. **RMSPE-ratio p**: ADH's post/pre RMSPE ratio rank. **Conv. SE**: ITS Newey-West (3 lags), DiD TWFE clustered by state. **In-time placebo**: fake start in 1981, data up to 1988 (truth 0). **ATT (%)**: same method on log packs.
- Ridge α, Lasso α and the Ridge-λ half-life are tuned without post-1988 data: each state as pseudo-treated with a fake start in 1983 (levels: α = 10, 1.82, half-life 0.5 years).
- OLS has 39 coefficients for 19 pre years, so it is the minimum-norm fit: it interpolates the pre period (pre RMSPE 0), which makes its RMSPE-ratio p meaningless.
- Check against Arkhangelsky et al. (2021, Table 1): SDiD −15.6 (−15.6 here), SC −19.6 (−19.5), DiD −27.3 (−27.3).

**Findings**
- All methods find a large drop (−15 to −27 packs, −21% to −34%). Only SDiD reaches p ≤ 0.05 on the permutation test; SC, SDiD and Ridge pass on the RMSPE ratio.
- SDiD and SC have the best balance of pre fit (RMSPE ≈ 1.7) and in-time placebo (−1.6 and −3.3). DiD fails the parallel-trends check (pre RMSPE 7.2, in-time placebo −11).
- Ridge, Lasso and Ridge-λ fit the pre years closely but fail the in-time placebo (−12 to −19): with 11–19 pre years and 38 controls they overfit. Their advantage on the 143-week Walmart panel does not carry over to this short panel.
- ITS has the tightest placebo SE (7.6) but the placebo ATTs average −18.5: most states fell faster than their 1970–88 trend, so its estimate is mostly a common post-1988 decline (perm. p 0.23).
- Conventional SEs badly understate uncertainty with one treated unit: DiD's clustered SE is 2.8 against a placebo SE of 17.5.
