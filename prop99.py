"""Prop 99: California's cigarette sales (packs per capita), 1970-2000, tax from 1989; controls: 38 states."""
import pandas as pd
from analysis import report

d = pd.read_csv("https://raw.githubusercontent.com/synth-inference/synthdid/master/data/california_prop99.csv", sep=";")
Y = d.pivot(index="State", columns="Year", values="PacksPerCapita")
report(Y, "prop99", treated="California", pre=1988, fake_pre=1982, intime_pre=1980, unit="Packs per capita",
       lit={"SDiD": -15.6, "SC": -19.6, "DiD": -27.3})  # Arkhangelsky et al. (2021), Table 1
