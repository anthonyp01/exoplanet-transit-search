import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from astroquery.xmatch import XMatch
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
cal = pd.read_csv(OUT+"cal_input.csv")
ra = []; de = []
for r, d in zip(cal.RAJ2000, cal.DEJ2000):
    try:
        rr = float(r); dd = float(d)
    except Exception:
        c = SkyCoord(str(r), str(d), unit=(u.hourangle, u.deg)); rr, dd = c.ra.deg, c.dec.deg
    ra.append(rr); de.append(dd)
cal["ra2000"] = ra; cal["de2000"] = de
cal.to_csv(OUT+"cal_input.csv", index=False)
t = Table.from_pandas(cal[["cid","ra2000","de2000"]])
res = XMatch.query(cat1=t, cat2="vizier:I/355/gaiadr3", max_distance=25*u.arcsec, colRA1="ra2000", colDec1="de2000")
x = res.to_pandas()
print("xmatch rows", len(x), list(x.columns))
x.to_csv(OUT+"cal_xmatch_raw.csv", index=False)
