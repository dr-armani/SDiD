# Performance Evaluation as Causal Inference Analysis 
Using causal inference and counterfactual analysis for performance evaluation

| File | What it is |
|---|---|
| `SDiD.py`, `SDiD.ipynb` | A short synthetic difference-in-differences (SDiD) example on baseball data: Barry Bonds' 2001 home runs against a counterfactual built from peer players, with a bonus paid per home run above it |
| `Simulation.py` | Helpers to test estimators on data with a known effect: simulate a unit-by-week panel, add effects as a step or a gradual ramp, and draw placebo pilots on any panel (simulated or real), at random or by fastest pre-period growth. Run `python Simulation.py` for a short demo |

A full comparison of seven methods on Walmart store sales is in [evals](https://github.com/dr-armani/evals).
