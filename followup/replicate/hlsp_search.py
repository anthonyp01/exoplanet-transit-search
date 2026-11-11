# Search MAST for every TESS-based HLSP / mission product near the target by position
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from astroquery.mast import Observations
import astropy.units as u
from astropy.coordinates import SkyCoord
c = SkyCoord(266.959762, 71.930618, unit="deg")
obs = Observations.query_region(c, radius=15 * u.arcsec)
print("n rows:", len(obs))
tab = obs.to_pandas()
tab = tab[tab.obs_collection.isin(["TESS", "HLSP"])]
g = tab.groupby(["obs_collection", "provenance_name", "dataproduct_type"]).size()
print(g.to_string())
sub = tab[~tab.provenance_name.isin(["tars", "QLP", "TASOC", "TESScut"])]
pd_cols = ["obs_collection", "provenance_name", "target_name", "sequence_number", "dataproduct_type", "t_exptime", "dataURL"]
import pandas as pd; pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print(sub[pd_cols].sort_values(["provenance_name", "sequence_number"]).to_string())
# explicit TGLC query by target name (Gaia DR3 id)
for prov in ["TGLC", "tglc", "GSFC-ELEANOR-LITE", "CDIPS", "PATHOS", "SPOC", "TESS-SPOC", "DIAMANTE", "ELEANOR"]:
    try:
        o = Observations.query_criteria(provenance_name=prov, coordinates=c, radius=0.005)
        print(prov, len(o), sorted(set(o["target_name"]))[:5] if len(o) else "")
    except Exception as e:
        print(prov, "query failed", e)
