import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, time
from astroquery.vizier import Vizier
from astroquery.xmatch import XMatch
from astroquery.gaia import Gaia
from astropy.table import Table
import astropy.units as u
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
V = Vizier(columns=["**"], row_limit=-1)
def get(cat):
    return V.get_catalogs(cat)[0].to_pandas()
mann = get("J/ApJ/804/64/stars"); mann["src"]="M15"; mann["feh"]=mann["[Fe/H]"]; mann["efeh"]=mann["e_[Fe/H]"]
newt = get("J/AJ/147/20/table6"); newt["src"]="N14"; newt["feh"]=newt["[Fe/H]"]; newt["efeh"]=newt["e_[Fe/H]"]
terr = get("J/ApJS/220/16/table4"); terr["src"]="T15"; terr["feh"]=terr["MFeHK"]; terr["efeh"]=0.1
gaid = get("J/MNRAS/443/2561/stars"); gaid["src"]="G14"; gaid["feh"]=gaid["[Fe/H]"]; gaid["efeh"]=gaid["e_[Fe/H]"]
for d in [mann,newt,terr,gaid]:
    print(d["src"].iloc[0], len(d), d["feh"].notna().sum())
print(newt[["Name","2M","RAJ2000","DEJ2000"]].head())
keep = []
for d in [mann,newt,terr,gaid]:
    s = d[["src","RAJ2000","DEJ2000","feh","efeh"]].copy()
    if "Teff" in d: s["teff_lit"]=d["Teff"]
    s["name"] = d.get("SimbadName", d.get("Simbad", d.get("Name")))
    s = s[s.feh.notna()]
    keep.append(s)
cal = pd.concat(keep, ignore_index=True)
cal["cid"] = np.arange(len(cal))
cal.to_csv(OUT+"cal_input.csv", index=False)
print("total", len(cal))
t = Table.from_pandas(cal[["cid","RAJ2000","DEJ2000"]])
res = XMatch.query(cat1=t, cat2="vizier:I/355/gaiadr3", max_distance=25*u.arcsec, colRA1="RAJ2000", colDec1="DEJ2000")
x = res.to_pandas()
print("xmatch rows", len(x), list(x.columns)[:60])
x.to_csv(OUT+"cal_xmatch_raw.csv", index=False)
