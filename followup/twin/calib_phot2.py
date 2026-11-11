import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from astroquery.xmatch import XMatch
from astropy.table import Table
import astropy.units as u
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
x = pd.read_csv(OUT+"cal_xmatch_raw.csv")
m = pd.read_csv(OUT+"cal_matched.csv")
g = x[x.Source.isin(m.Source)].drop_duplicates("Source")[["Source","RAdeg","DEdeg","RAJ2000","DEJ2000","pmRA","pmDE","Plx","Gmag","BPmag","RPmag","RUWE","IPDfmp","IPDgofha","E(BP/RP)"]].copy()
# add target
g = pd.concat([g, pd.DataFrame([dict(Source=1651280857909230592, RAdeg=266.960136, DEdeg=71.930327, pmRA=26.096, pmDE=-65.379, Plx=6.8179,
     Gmag=16.262678, BPmag=17.813108, RPmag=15.052192, RUWE=1.0217, IPDfmp=0, IPDgofha=0.0235, **{"E(BP/RP)":1.45743})])], ignore_index=True)
cosd = np.cos(np.radians(g.DEdeg))
g["RAJ2000"] = g.RAdeg - g.pmRA*16.0/3.6e6/cosd; g["DEJ2000"] = g.DEdeg - g.pmDE*16.0/3.6e6
g["ra2010"] = g.RAdeg - g.pmRA*5.5/3.6e6/cosd; g["de2010"] = g.DEdeg - g.pmDE*5.5/3.6e6
g["Source"] = g.Source.astype(np.int64)
g.to_csv(OUT+"cal_gaia.csv", index=False)
t = Table.from_pandas(g[["Source","RAdeg","DEdeg","RAJ2000","DEJ2000","ra2010","de2010"]])
r1 = XMatch.query(cat1=t, cat2="vizier:I/360/syntphot", max_distance=1.5*u.arcsec, colRA1="RAdeg", colDec1="DEdeg").to_pandas()
print("syntphot", len(r1), list(r1.columns)[:40]); r1.to_csv(OUT+"cal_xm_syntphot.csv", index=False)
r2 = XMatch.query(cat1=t, cat2="vizier:II/246/out", max_distance=2.5*u.arcsec, colRA1="RAJ2000", colDec1="DEJ2000").to_pandas()
print("2mass", len(r2), list(r2.columns)); r2.to_csv(OUT+"cal_xm_2mass.csv", index=False)
r3 = XMatch.query(cat1=t, cat2="vizier:II/328/allwise", max_distance=2.5*u.arcsec, colRA1="ra2010", colDec1="de2010").to_pandas()
print("allwise", len(r3), list(r3.columns)); r3.to_csv(OUT+"cal_xm_allwise.csv", index=False)
