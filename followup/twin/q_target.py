import warnings, json, sys
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from astroquery.gaia import Gaia
from astroquery.vizier import Vizier
import astropy.units as u
from astropy.coordinates import SkyCoord
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
SID = 1651280857909230592
RA, DEC = 266.959762, 71.930618
Gaia.ROW_LIMIT = -1
res = {}
for tab in ["gaia_source", "astrophysical_parameters", "synthetic_photometry_gspc", "xp_summary"]:
    try:
        t = Gaia.launch_job(f"SELECT * FROM gaiadr3.{tab} WHERE source_id={SID}").get_results().to_pandas()
        t.to_csv(OUT + f"target_{tab}.csv", index=False)
        print(tab, len(t))
    except Exception as e:
        print("FAIL", tab, e)
# neighbours within 15"
q = f"""SELECT source_id, ra, dec, parallax, pmra, pmdec, phot_g_mean_mag, bp_rp, ruwe,
DISTANCE(POINT(ra,dec), POINT({RA},{DEC}))*3600 AS sep FROM gaiadr3.gaia_source
WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({RA},{DEC},{40/3600.}))"""
nb = Gaia.launch_job(q).get_results().to_pandas().sort_values("sep")
nb.to_csv(OUT + "target_neighbours40.csv", index=False); print(nb.to_string())
# best neighbours
for bn in ["tmass_psc_xsc_best_neighbour", "allwise_best_neighbour", "panstarrs1_best_neighbour", "sdssdr13_best_neighbour"]:
    try:
        t = Gaia.launch_job(f"SELECT * FROM gaiadr3.{bn} WHERE source_id={SID}").get_results().to_pandas()
        print(bn, t.to_dict("records"))
    except Exception as e:
        print("FAIL", bn, e)
# VizieR
v = Vizier(columns=["**", "+_r"], row_limit=-1)
c = SkyCoord(RA*u.deg, DEC*u.deg)
cats = {"2MASS": "II/246/out", "AllWISE": "II/328/allwise", "CatWISE": "II/365/catwise", "PS1": "II/349/ps1",
        "SDSS16": "V/154/sdss16", "APASS9": "II/336/apass9", "UCAC4": "I/322A/out", "GALEX": "II/335/galex_ais",
        "TIC82": "IV/39/tic82", "APOGEE17": "III/286/catalog", "LAMOSTdr5": "V/164/dr5", "URAT1": "I/329/urat1",
        "unWISE": "II/363/unwise", "NOMAD": "I/297/out", "GSC242": "I/353/gsc242", "Andrae23": "J/ApJS/267/8",
        "Zhang23": "J/MNRAS/524/1855", "XPsp": "I/360", "KIC":"V/133/kic"}
allv = {}
for k, cat in cats.items():
    try:
        r = v.query_region(c, radius=6*u.arcsec, catalog=cat)
        if len(r) == 0:
            print(k, "none"); continue
        for i, t in enumerate(r):
            df = t.to_pandas()
            df.to_csv(OUT + f"viz_{k}_{i}.csv", index=False)
            print("====", k, r.keys()[i], len(df))
            print(df.T.to_string()[:3000])
    except Exception as e:
        print("FAIL", k, e)
