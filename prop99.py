"""Prop 99: California's cigarette sales (packs per capita), 1970-2000, tax from 1989; controls: 38 states."""
import pandas as pd
from analysis import report

d = pd.read_csv("https://raw.githubusercontent.com/synth-inference/synthdid/master/data/california_prop99.csv", sep=";")
Y = d.pivot(index="State", columns="Year", values="PacksPerCapita")
# hp: (ridge α, lasso α, Ridge-λ half-life) for levels and logs, optimal in a pre-period placebo with fake start 1983
report(Y, "prop99", treated="California", pre=1988, intime_pre=1980, hp=((10, 1.821, 0.5), (17.78, 0.0125, 0.5)), unit="Packs per capita",
       ref=("Arkhangelsky et al. 2021", {"SDiD": -15.6, "SC": -19.6, "DiD": -27.3}))