"""TASOC check (S14, S15, S26): depth at the ephemeris for FLUX_RAW and FLUX_CORR (ens and cbv),
aperture size and background, compared with TARS on the same cadences."""
import os, sys, json, glob
import numpy as np
from astropy.io import fits
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fitlib import redetrend, fit, transit_mask
from load_tars import load_tars
OUT = os.path.dirname(os.path.abspath(__file__))
F = json.load(open(os.path.join(OUT, "fit_tars.json")))["free"]
P0, T0, rp, a, b = F["P"], F["t0"], F["rp"], F["a"], F["b"]
tars = {hd["sector"]: (hd["sector"], t, f, 1800.0) for hd, t, f, n0 in load_tars() if hd["sector"] in (14, 15, 26)}
def depth(secs):
    t, y, e, s, ex = redetrend(secs, P0, T0, half=0.11)
    w = transit_mask(t, P0, T0, 0.35)
    bb, ee, mm = fit(t[w], y[w], e[w], ex[w], T0, P0, rp=rp, a=a, b=b, fix=("a", "b", "P", "t0", "rp"))
    shape = mm(T0, P0, rp, a, b); ww = e[w] ** -2
    k = np.sum(ww * shape * y[w]) / np.sum(ww * shape ** 2); dk = np.sum(ww * shape ** 2) ** -0.5
    return k * -shape.min() * 1e3, dk * -shape.min() * 1e3, np.median(e) * 1e3
for kind in ("ens", "cbv"):
    for fn in sorted(glob.glob(OUT + f"/data/lk/TASOC/**/*_{kind}-lc.fits", recursive=True)):
        h = fits.open(fn); sec = h[0].header["SECTOR"]; d = h[1].data
        ap = h[3].data
        nap = int(np.sum((ap & 2) > 0))
        t = np.array(d["TIME"], float); q = d["QUALITY"]
        for col in ("FLUX_RAW", "FLUX_CORR"):
            f = np.array(d[col], float)
            if col == "FLUX_CORR":
                f = 1 + f * 1e-6
            ok = np.isfinite(t) & np.isfinite(f) & (q == 0)
            dd = depth([(sec, t[ok], f[ok], 1800.0)])
            print(f"TASOC {kind} S{sec} {col:9s}: aperture {nap} px, median raw flux {np.nanmedian(d['FLUX_RAW']):.0f} e/s, "
                  f"median bkg {np.nanmedian(d['FLUX_BKG']):.0f} e/s -> depth {dd[0]:.2f} +/- {dd[1]:.2f} ppt (pt rms {dd[2]:.1f} ppt)")
for sec in (14, 15, 26):
    dd = depth([tars[sec]])
    print(f"TARS S{sec}: depth {dd[0]:.2f} +/- {dd[1]:.2f} ppt (pt rms {dd[2]:.1f} ppt)")
