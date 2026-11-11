import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
cal = pd.read_csv(OUT+"cal_input.csv")
x = pd.read_csv(OUT+"cal_xmatch_raw.csv")
dra = (x.RAJ2000 - x.ra2000)*np.cos(np.radians(x.de2000))*3600
dde = (x.DEJ2000 - x.de2000)*3600
x["sep2000"] = np.hypot(dra, dde)
x = x[(x.sep2000 < 3.0) & (x["BP-RP"] > 1.4) & (x.Plx > 5)]
x = x.sort_values("sep2000").drop_duplicates("cid")
m = cal.merge(x[["cid","Source","sep2000","Plx","e_Plx","Gmag","BPmag","RPmag","BP-RP","RUWE","IPDfmp","IPDgofha","NgAL"]], on="cid")
print("matched", len(m), "of", len(cal))
print(m.groupby("src").size())
m.to_csv(OUT+"cal_matched.csv", index=False)
# how many unique sources, and those with multiple feh sources
print("unique gaia", m.Source.nunique())
d = m.groupby("Source").agg(n=("src","size"), srcs=("src", lambda s: ",".join(sorted(s)))).reset_index()
print(d.srcs.value_counts().head(15))
