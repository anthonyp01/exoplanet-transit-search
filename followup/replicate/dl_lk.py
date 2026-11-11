# Search MAST (via lightkurve) for every light-curve product of TIC 233212125 and download them
import os, warnings
warnings.filterwarnings("ignore")
import lightkurve as lk
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lk")
sr = lk.search_lightcurve("TIC 233212125")
print(sr)
tab = sr.table
for row in tab:
    print(row["author"], row["mission"], row["exptime"], row["productFilename"] if "productFilename" in tab.colnames else "", row["distance"])
# also search by coordinate (some HLSPs are indexed by position)
sr2 = lk.search_lightcurve("266.959762 71.930618", radius=10)
print(sr2)
authors = sorted(set(str(a) for a in sr.table["author"]))
print("authors:", authors)
for a in authors:
    sub = sr[sr.table["author"] == a]
    d = os.path.join(OUT, a.replace(" ", "_"))
    os.makedirs(d, exist_ok=True)
    try:
        sub.download_all(download_dir=d, quality_bitmask="none")
        print("downloaded", a, len(sub))
    except Exception as e:
        print("download failed", a, e)
print("done")
