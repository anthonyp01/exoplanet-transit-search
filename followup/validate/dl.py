import os, sys, time, requests
from concurrent.futures import ThreadPoolExecutor
from astroquery.mast import Observations
BASE = "https://archive.stsci.edu/hlsps/"
OUT = os.path.dirname(os.path.abspath(__file__))
tic = "233212125"
items = []
for prov, sub in [("tars", "tars"), ("QLP", "qlp")]:
    obs = Observations.query_criteria(provenance_name=prov, target_name=tic)
    for r in obs:
        u = str(r["dataURL"])
        if u.endswith("_lc.fits") or (prov == "QLP" and u.endswith(".fits")):
            items.append((sub, int(r["sequence_number"]), u.replace("mast:HLSP/", BASE)))
items = sorted(set(items))
print(len(items), "files", flush=True)
s = requests.Session()
def get(it):
    sub, sec, url = it
    fn = os.path.join(OUT, "data", sub, os.path.basename(url))
    if os.path.exists(fn) and os.path.getsize(fn) > 1000:
        return sub, sec, "cached"
    for k in range(6):
        try:
            r = s.get(url, timeout=120)
            if r.status_code == 200 and len(r.content) > 1000:
                open(fn + ".part", "wb").write(r.content); os.replace(fn + ".part", fn)
                return sub, sec, len(r.content)
        except Exception as e:
            pass
        time.sleep(1 + 2*k)
    return sub, sec, "FAIL " + url
with ThreadPoolExecutor(10) as ex:
    for res in ex.map(get, items):
        print(res, flush=True)
print("done", flush=True)
