"""Loaders for QLP and TASOC light curves of TIC 233212125 (own code)."""
import glob, os
import numpy as np
from astropy.io import fits
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lk")

def load_qlp(col="SAP_FLUX"):
    out = []
    for fn in sorted(glob.glob(D + "/QLP/**/*.fits", recursive=True)):
        with fits.open(fn) as h:
            sec = int(h[0].header["SECTOR"])
            d = h[1].data
            c = col if col in d.columns.names else {"KSPSAP_FLUX": "DET_FLUX"}.get(col, col)
            t = np.array(d["TIME"], float); f = np.array(d[c], float); q = np.array(d["QUALITY"])
            cad = np.array(d["CADENCENO"])
        ok = np.isfinite(t) & np.isfinite(f) & (q == 0)
        out.append((sec, t[ok], f[ok], cad[ok], t, q))
    return out

def load_tasoc(kind="ens"):
    out = []
    for fn in sorted(glob.glob(D + f"/TASOC/**/*_{kind}-lc.fits", recursive=True)):
        with fits.open(fn) as h:
            sec = int(h[0].header["SECTOR"])
            d = h[1].data
            t = np.array(d["TIME"], float); fr = np.array(d["FLUX_RAW"], float)
            fc = np.array(d["FLUX_CORR"], float); q = np.array(d["QUALITY"]); tc = np.array(d["TIMECORR"], float)
        out.append((sec, t, fr, fc, q, tc))
    return out
