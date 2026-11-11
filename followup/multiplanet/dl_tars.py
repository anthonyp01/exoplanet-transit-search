import os, sys, time, requests
from concurrent.futures import ThreadPoolExecutor
from astroquery.mast import Observations
BASE = "https://archive.stsci.edu/hlsps/"
tic = sys.argv[1]
outdir = sys.argv[2]
os.makedirs(outdir, exist_ok=True)
obs = Observations.query_criteria(provenance_name="tars", target_name=tic)
items = []
for r in obs:
    u = str(r["dataURL"])
    if u.endswith("_lc.fits"):
        items.append((int(r["sequence_number"]), u.replace("mast:HLSP/", BASE)))
items = sorted(set(items))
s = requests.Session()
def get(it):
    sec, url = it
    fn = os.path.join(outdir, os.path.basename(url))
    if os.path.exists(fn) and os.path.getsize(fn) > 1000:
        return sec, "cached"
    for k in range(5):
        try:
            r = s.get(url, timeout=90)
            if r.status_code == 200:
                open(fn, "wb").write(r.content); return sec, len(r.content)
        except Exception as e:
            pass
        time.sleep(1 + 2*k)
    return sec, "FAIL"
with ThreadPoolExecutor(12) as ex:
    for res in ex.map(get, items):
        print(res)
