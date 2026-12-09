# Performance Evaluation as Causal Inference Analysis
One treated unit against a counterfactual built from its peers, estimated by the eight methods of [evals](https://github.com/dr-armani/evals) (ITS, DiD, SC, SDiD, OLS, Lasso, Ridge, Ridge-λ) on three panels:

| Script | Panel | Treated | Pre / post |
|---|---|---|---|
| `bonds.py` | Lahman batting: home runs of the 60 players with ≥ 300 at-bats every season | Barry Bonds, 2001 | 1995–2000 / 2001 |
| `prop99.py` | Abadie-Diamond-Hainmueller cigarette sales, packs per capita, 39 states | California (Prop 99), 1989 | 1970–1988 / 1989–2000 |
| `simulation.py` | Simulated sales, log-linear factor model, 23 regions × 54 weeks | R01, +10% from week 41 (known truth) | weeks 1–40 / 41–54 |

Each script loads its panel and calls `report()` in `analysis.py`, which calls `fit_counterfactuals()` from `evals/methods.py` (a git submodule), runs the inference, prints the table and saves `figures/<script>.png`.

```bash
git clone --recurse-submodules https://github.com/dr-armani/quasi-experimentation && cd quasi-experimentation
pip install -r requirements.txt
python bonds.py; python prop99.py; python simulation.py
```

**Inference, the same for every panel and method**
- **Placebo SE**: sd of the ATTs with each control as the treated unit (Arkhangelsky et al. 2021, Alg. 4); 95% CI = ATT ± 1.96 SE. **t** = ATT / placebo SE.
- **Perm. p**: share of all units with |ATT| ≥ the treated unit's (floor: 1/60, 1/39, 1/23).
- **Placebo RMSE**: root mean square of the placebo ATTs (truth 0) = √(SE² + bias²), the out-of-sample error. Pre RMSE is the in-sample fit (RMSPE in Abadie et al. 2010).
- **In-time placebo**: a fake start before the real one, pre-period data only (truth 0), shown as |in-time ATT| / placebo SE.
- Ridge α, Lasso α and the Ridge-λ half-life are fixed in each script at the values that were optimal in a pre-period placebo (each unit pseudo-treated with a fake start, no post-period data). With fewer pre periods than controls, OLS is the minimum-norm fit.

## Results

![Bonds](figures/bonds.png)
![Prop 99](figures/prop99.png)
![Simulation](figures/simulation.png)

**ATT with 95% placebo CI** (in each panel's units; % from the same method on logs)

| Method | Bonds (HR) | Prop 99 (packs) | Simulation (sales; truth 1.11 = +10%) |
|---|---|---|---|
| ITS | +28.5 [10.7, 46.4] | −23.6 [−38.6, −8.7] −26% | 1.67 [0.73, 2.61] +15.9% |
| DiD | +33.6 [14.3, 52.9] | −27.3 [−61.7, 7.0] −34% | 1.49 [0.95, 2.02] +13.5% |
| SC | +29.1 [9.6, 48.6] | −19.5 [−40.6, 1.6] −26% | 1.48 [0.71, 2.25] +13.7% |
| SDiD | +35.8 [18.3, 53.2] | −15.6 [−34.2, 3.0] −25% | 1.46 [0.76, 2.16] +13.5% |
| OLS | +36.0 [17.6, 54.5] | −15.4 [−44.3, 13.5] −21% | 1.70 [0.86, 2.54] +15.9% |
| Ridge | +33.8 [16.1, 51.4] | −19.9 [−45.4, 5.6] −27% | 1.58 [1.00, 2.15] +14.8% |
| Lasso | +33.8 [14.8, 52.8] | −25.8 [−56.0, 4.4] −27% | 1.61 [1.02, 2.20] +15.2% |
| Ridge-λ | +32.3 [15.1, 49.5] | −18.5 [−44.1, 7.1] −25% | 1.59 [1.01, 2.17] +14.9% |

**Scale-free diagnostics**: t / perm. p / \|in-time\| ÷ SE

| Method | Bonds | Prop 99 | Simulation |
|---|---|---|---|
| ITS | 3.1 / 0.02 / 1.40 | −3.1 / 0.23 / 1.24 | 3.5 / 0.09 / 0.61 |
| DiD | 3.4 / 0.03 / 1.14 | −1.6 / 0.10 / 0.63 | 5.4 / 0.04 / 1.87 |
| SC | 2.9 / 0.03 / 2.01 | −1.8 / 0.08 / 0.31 | 3.8 / 0.04 / 0.84 |
| SDiD | 4.0 / 0.02 / 1.46 | −1.6 / 0.05 / 0.17 | 4.1 / 0.04 / 0.49 |
| OLS | 3.8 / 0.02 / 1.59 | −1.0 / 0.18 / 0.22 | 4.0 / 0.04 / 1.70 |
| Ridge | 3.8 / 0.02 / 1.35 | −1.5 / 0.18 / 0.99 | 5.4 / 0.04 / 1.04 |
| Lasso | 3.5 / 0.03 / 1.22 | −1.7 / 0.13 / 1.23 | 5.3 / 0.04 / 0.80 |
| Ridge-λ | 3.7 / 0.02 / 1.43 | −1.4 / 0.18 / 0.89 | 5.4 / 0.04 / 0.82 |

**Performance**: pre RMSE / placebo RMSE (in each panel's units)

| Method | Bonds | Prop 99 | Simulation |
|---|---|---|---|
| ITS | 4.74 / 9.46 | 6.08 / 19.93 | 0.33 / 0.73 |
| DiD | 5.46 / 9.76 | 7.16 / 17.29 | 0.46 / 0.27 |
| SC | 4.86 / 9.87 | 1.66 / 10.64 | 0.32 / 0.38 |
| SDiD | 1.82 / 8.83 | 1.80 / 9.38 | 0.34 / 0.35 |
| OLS | 0.00 / 9.32 | 0.00 / 14.57 | 0.18 / 0.43 |
| Ridge | 2.40 / 8.95 | 1.08 / 12.88 | 0.23 / 0.29 |
| Lasso | 5.40 / 9.61 | 2.41 / 15.99 | 0.23 / 0.30 |
| Ridge-λ | 2.79 / 8.78 | 1.79 / 12.92 | 0.23 / 0.29 |

A good pre fit does not guarantee a small placebo error: OLS interpolates the pre period (0.00) yet has the second-worst placebo RMSE in the simulation and the third-worst in Prop 99. SDiD has the lowest in Prop 99 and is within 1% of the best in Bonds.

**Findings**
- **Bonds**: every method finds +28 to +36 HR and every CI excludes 0. But every method also fails the in-time placebo, because his rise began in 2000 (49 HR), so 2001 likely understates his lift. SC fits worst: Bonds is at the top of his peers, where no convex mix of them matches him.
- **Prop 99**: every method finds a drop of 15 to 27 packs (21–34%), but only SDiD reaches p = 0.05. SDiD and SC pass the in-time placebo best (0.17 and 0.31 SE); the regression methods overfit the short pre period (about 1 SE). ITS's t = −3.1 is misleading: its placebo ATTs average −18.5, a common post-1988 decline.
- **Simulation**: every CI covers the truth. All methods overshoot it (+13.5% to +15.9% against +10%), because this one draw has a positive shock for R01 after week 41. SDiD, DiD and SC are closest (+3.5 to +3.7 points), ITS and OLS furthest (+5.9). DiD and OLS fail the in-time placebo (1.9 and 1.7 SE).
- **Across panels**: SDiD is the most consistent: the best in-time placebo in Prop 99 and the simulation, among the closest to the truth, and the second-smallest placebo SE in Bonds and Prop 99. Ridge, Lasso and Ridge-λ are among the most precise in Bonds and the simulation, but overfit Prop 99's pre period.

Check against Arkhangelsky et al. (2021, Table 1) for Prop 99: SDiD −15.6 (−15.6 here), SC −19.6 (−19.5), DiD −27.3 (−27.3). The simulation is one draw; evals repeats such placebo tests thousands of times on Walmart sales.

## References
- Abadie, A., Diamond, A., & Hainmueller, J. (2010). Synthetic control methods for comparative case studies. *JASA*, 105(490), 493–505.
- Arkhangelsky, D., Athey, S., Hirshberg, D. A., Imbens, G. W., & Wager, S. (2021). Synthetic difference-in-differences. *American Economic Review*, 111(12), 4088–4118.
