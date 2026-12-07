"""Barry Bonds' 2001 home runs: the eight estimators of prop99.py (ported from dr-armani/evals) on the Lahman batting panel.

Panel (as in baseball.py): the 60 players with >= 300 at-bats in every season 1995-2001; outcome: home runs.
Treated unit: Bonds (bondsba01) in 2001 (pre = 1995-2000, 6 seasons; post = 2001). Controls: the other 59 players.
Tuning: fake start in 1999 (pre 1995-1998, post 1999-2000). In-time placebo: fake start in 2000, data up to 2000.

Run: python bonds.py  -> prints the table, writes bonds_results.csv and figures/bonds.png
"""
import pandas as pd
from prop99 import report

URL = "https://raw.githubusercontent.com/guru99-edu/R-Programming/master/lahman-batting.csv"

d = pd.read_csv(URL, usecols=["playerID", "yearID", "AB", "HR"])
d = d[d.yearID.between(1995, 2001)].groupby(["playerID", "yearID"], as_index=False).sum()
Y = d[d.AB >= 300].pivot(index="playerID", columns="yearID", values="HR").dropna()
report(Y, "bonds", "bondsba01", 2000, 1998, 1999, "Bonds", "Home runs")
