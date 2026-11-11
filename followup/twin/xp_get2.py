import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, time
from astroquery.gaia import Gaia
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
ids = pd.read_csv(OUT + "xp_cal_ids.csv").source_id.values
frames = []
for k in range(0, len(ids), 150):
    chunk = [int(i) for i in ids[k:k+150]]
    for attempt in range(4):
        try:
            r = Gaia.load_data(ids=chunk, data_release="Gaia DR3", retrieval_type="XP_CONTINUOUS", data_structure="RAW", format="csv", verbose=False)
            for key, v in r.items():
                for tab in v: frames.append(tab.to_pandas())
            break
        except Exception as e:
            print("retry", k, attempt, str(e)[:100], flush=True); time.sleep(5)
    print(k, sum(len(f) for f in frames), flush=True)
    pd.concat(frames, ignore_index=True).to_pickle(OUT + "xpcont_cal.pkl")
print("done")
