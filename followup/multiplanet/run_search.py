"""Full coherent BLS 0.3-150 d on masked, detrended light curves (several detrendings)."""
import os, sys, time, pickle
import numpy as np, mp
configs = [a.split(":") for a in sys.argv[1:]]   # e.g. tars:biweight:0.5
for src, meth, win in configs:
    win = float(win)
    tag = f"{src}_{meth}_{win}"
    t0 = time.time()
    secs = mp.load_tars() if src == "tars" else mp.load_qlp()
    d = mp.prep(secs, method=meth, window=win, mask_known=True)
    pickle.dump(d, open(f"prep_{tag}.pkl", "wb"))
    T = np.ptp(d["t"])
    pg = mp.period_grid(T)
    r = mp.run_bls(d, pg)
    np.savez(f"bls_{tag}.npz", **r)
    i = np.argsort(r["snr"])[::-1][:5]
    print(tag, "N", d["t"].size, "grid", pg.size, f"{time.time()-t0:.0f}s", "top:", [(round(r['P'][j],5), round(r['snr'][j],2)) for j in i], flush=True)
