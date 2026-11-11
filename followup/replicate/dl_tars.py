# Independent downloader for TARS HLSP light curves of TIC 233212125 (no project code used)
import os, sys, time, requests
from astroquery.mast import Observations
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tars")
obs = Observations.query_criteria(provenance_name="tars", target_name="233212125")
print("n obs rows:", len(obs))
print(obs.colnames)
urls = []
for r in obs:
    print(r["obs_id"], r["sequence_number"], r["dataURL"], r["t_min"], r["t_max"])
    urls.append((int(r["sequence_number"]), str(r["dataURL"])))
# Also list the products to see if other files exist
try:
    prods = Observations.get_product_list(obs)
    print("n products:", len(prods))
    for p in prods[:10]:
        print(p["productFilename"], p["dataURI"], p["productType"])
except Exception as e:
    print("product list failed", e)
s = requests.Session()
for sec, u in sorted(set(urls)):
    if not u.startswith("mast:HLSP/"):
        print("skip", u); continue
    url = u.replace("mast:HLSP/", "https://archive.stsci.edu/hlsps/")
    fn = os.path.join(OUT, os.path.basename(url))
    if os.path.exists(fn) and os.path.getsize(fn) > 1000:
        continue
    for k in range(4):
        try:
            r = s.get(url, timeout=90)
            if r.status_code == 200:
                open(fn, "wb").write(r.content); break
            print("status", r.status_code, url)
        except Exception as e:
            print("err", e)
        time.sleep(2 + 2 * k)
print("done; files:", len(os.listdir(OUT)))
