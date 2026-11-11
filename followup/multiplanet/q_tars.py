from astroquery.mast import Observations
import numpy as np
obs = Observations.query_criteria(provenance_name="tars", target_name="233212125")
print(len(obs))
print(obs.colnames)
rows=[]
for r in obs:
    rows.append((int(r["sequence_number"]), r["dataURL"], r["t_exptime"], r["t_min"], r["t_max"]))
rows.sort()
for x in rows: print(x)
