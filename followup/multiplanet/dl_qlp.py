import lightkurve as lk, os, numpy as np
sr = lk.search_lightcurve("TIC 233212125", author="QLP")
print(sr)
lcs = sr.download_all(download_dir="data/qlp")
out = []
for lc in lcs:
    sec = lc.meta.get("SECTOR")
    cols = lc.colnames
    q = np.asarray(lc.quality.value if hasattr(lc.quality,'value') else lc.quality)
    t = np.asarray(lc.time.value)
    f = np.asarray(lc.flux.value)
    fe = np.asarray(lc.flux_err.value)
    sap = np.asarray(lc["sap_flux"].value) if "sap_flux" in cols else np.full_like(f, np.nan)
    np.save(f"data/qlp/qlp_s{sec:04d}.npy", np.vstack([t, f, fe, sap, q]))
    out.append((sec, len(t), cols))
for o in out: print(o[0], o[1])
print(out[0][2])
