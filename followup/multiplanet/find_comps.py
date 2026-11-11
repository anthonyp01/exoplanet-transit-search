from astroquery.mast import Catalogs, Observations
import numpy as np
cat = Catalogs.query_region("266.959762 71.930618", radius=0.6, catalog="TIC")
cat = cat[(cat["Tmag"] > 13.5) & (cat["Tmag"] < 16.0) & (cat["objType"] == "STAR")]
print(len(cat), "TIC stars 13.5<T<16 within 0.6 deg")
ids = [str(x) for x in cat["ID"]]
have = {}
for i in range(0, len(ids), 150):
    obs = Observations.query_criteria(provenance_name="tars", target_name=ids[i:i+150])
    for r in obs:
        if str(r["dataURL"]).endswith("_lc.fits"):
            have.setdefault(str(r["target_name"]), set()).add(int(r["sequence_number"]))
cat.add_column([len(have.get(str(x), ())) for x in cat["ID"]], name="nsec")
c = cat[(cat["nsec"] >= 36) & (cat["ID"] != "233212125")]
c.sort("dstArcSec")
print(c["ID", "Tmag", "Teff", "rad", "dstArcSec", "nsec"][:25])
np.savetxt("comps.txt", np.array(c["ID"][:25]).astype(int), fmt="%d")
