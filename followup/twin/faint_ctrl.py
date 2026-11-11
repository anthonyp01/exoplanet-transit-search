import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from astroquery.vizier import Vizier
from astroquery.xmatch import XMatch
from astropy.table import Table
import astropy.units as u
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
V = Vizier(columns=["Source","RA_ICRS","DE_ICRS","RAJ2000","DEJ2000","Plx","e_Plx","pmRA","pmDE","Gmag","BPmag","RPmag","BP-RP","RUWE","IPDfmp"], row_limit=5000, column_filters={"Gmag":"15.8..16.8","BP-RP":"2.64..2.88","Plx":"5..10","RUWE":"<1.25"}, timeout=300)
from astropy.coordinates import SkyCoord
r = V.query_region(SkyCoord(266.96*u.deg, 71.93*u.deg), radius=12*u.deg, catalog="I/355/gaiadr3")
g = r[0].to_pandas(); g = g[g.Plx/g.e_Plx > 50]
print("faint control stars", len(g))
cosd = np.cos(np.radians(g.DE_ICRS)); g["ra2010"] = g.RA_ICRS - g.pmRA*5.5/3.6e6/cosd; g["de2010"] = g.DE_ICRS - g.pmDE*5.5/3.6e6
t = Table.from_pandas(g[["Source","RA_ICRS","DE_ICRS","RAJ2000","DEJ2000","ra2010","de2010"]])
sp = XMatch.query(cat1=t, cat2="vizier:I/360/syntphot", max_distance=1.0*u.arcsec, colRA1="RA_ICRS", colDec1="DE_ICRS").to_pandas()
sp = sp[sp.Source == sp.Source2].drop_duplicates("Source")
tm = XMatch.query(cat1=t, cat2="vizier:II/246/out", max_distance=2.0*u.arcsec, colRA1="RAJ2000", colDec1="DEJ2000").to_pandas().sort_values("angDist").drop_duplicates("Source")
aw = XMatch.query(cat1=t, cat2="vizier:II/328/allwise", max_distance=2.0*u.arcsec, colRA1="ra2010", colDec1="de2010").to_pandas().sort_values("angDist").drop_duplicates("Source")
d = g.merge(sp[["Source","Vmag","Rmag","Imag","gmag","rmag","imag","zmag","ymag"]], on="Source").merge(tm[["Source","Jmag","Hmag","Kmag","Qfl"]], on="Source").merge(aw[["Source","W1mag","W2mag","W3mag"]], on="Source")
d.to_csv(OUT+"faint_ctrl.csv", index=False); print("with full photometry", len(d))
