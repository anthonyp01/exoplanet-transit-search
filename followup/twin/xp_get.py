import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, io
from astroquery.gaia import Gaia
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
def fetch(ids, tag):
    frames = []
    for k in range(0, len(ids), 400):
        chunk = [int(i) for i in ids[k:k+400]]
        r = Gaia.load_data(ids=chunk, data_release="Gaia DR3", retrieval_type="XP_CONTINUOUS",
                           data_structure="RAW", format="csv", verbose=False)
        for key, v in r.items():
            for tab in v:
                frames.append(tab.to_pandas())
        print(tag, k, sum(len(f) for f in frames), flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_pickle(OUT + f"xpcont_{tag}.pkl")
    return df
if sys.argv[1] == "target":
    df = fetch([1651280857909230592], "target")
    print(df.columns.tolist()); print(df.iloc[0][["source_id","bp_n_parameters","rp_n_parameters","bp_standard_deviation","rp_standard_deviation"]])
else:
    ids = pd.read_csv(OUT + "xp_cal_ids.csv").source_id.values
    fetch(ids, "cal")
