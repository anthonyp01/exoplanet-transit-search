import warnings; warnings.filterwarnings("ignore")
import os, urllib.request
from astroquery.mast import Observations
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/tars/"
obs = Observations.query_criteria(provenance_name="tars", target_name="233212125")
print(len(obs))
urls = sorted(set(obs["dataURL"]))
print(len(urls), urls[:3])
for u in urls:
    fn = OUT + u.split("/")[-1]
    if os.path.exists(fn): continue
    url = u.replace("mast:HLSP/tars/", "https://archive.stsci.edu/hlsps/tars/")
    try:
        urllib.request.urlretrieve(url, fn)
        print("ok", fn.split('/')[-1], os.path.getsize(fn))
    except Exception as e:
        print("FAIL", url, e)
