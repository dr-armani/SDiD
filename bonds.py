"""Bonds: Barry Bonds' home runs, 1995-2001, evaluated in 2001; controls: 59 players with >= 300 at-bats every season."""
import pandas as pd
from analysis import report

d = pd.read_csv("https://raw.githubusercontent.com/guru99-edu/R-Programming/master/lahman-batting.csv").query("1995 <= yearID <= 2001")
d = d.groupby(["playerID", "yearID"])[["AB", "HR"]].sum().query("AB >= 300").reset_index()
Y = d.pivot(index="playerID", columns="yearID", values="HR").dropna().rename(index={"bondsba01": "Bonds"})
report(Y, "bonds", treated="Bonds", pre=2000, fake_pre=1998, intime_pre=1999, unit="Home runs")
