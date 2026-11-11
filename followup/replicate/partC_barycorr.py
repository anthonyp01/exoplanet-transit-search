"""Part C (2): what barycentric correction do TARS time stamps carry?
Compare TARS-TASOC offsets with TASOC's TIMECORR (the star-specific correction) and with
an astropy light-travel-time computation for the star and for other sky positions."""
import os, sys
import numpy as np
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
import astropy.units as u
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_tars import load_tars
from load_other import load_tasoc
tars = {hd["sector"]: t for hd, t, f, n0 in load_tars()}
star = SkyCoord(266.959762, 71.930618, unit="deg")
for sec, t, fr, fc, q, tc in load_tasoc("ens"):
    ok = np.isfinite(t) & np.isfinite(tc)
    t, tc = t[ok], tc[ok]
    tt = tars[sec]
    j = np.clip(np.searchsorted(t, tt), 1, t.size - 1)
    k = np.where(np.abs(t[j] - tt) < np.abs(t[j - 1] - tt), j, j - 1)
    d = (tt - t[k]) * 86400
    m = np.abs(d) < 120
    A = np.column_stack([tc[k][m] * 86400, np.ones(m.sum())])
    c, *_ = np.linalg.lstsq(A, d[m], rcond=None)
    # astropy check of TASOC TIMECORR: raw (spacecraft, TDB) time = TIME - TIMECORR; correction for the star
    traw = Time(t[k][m] - tc[k][m] + 2457000, format="jd", scale="tdb", location=EarthLocation.from_geocentric(0, 0, 0, unit="m"))
    ltt = traw.light_travel_time(star, kind="barycentric").to_value(u.s)   # geocentre approx.
    print(f"S{sec}: TARS-TASOC = {c[0]:+.3f} * TIMECORR {c[1]:+.2f} s (rms resid {np.std(d[m] - A @ c):.2f} s); "
          f"TASOC TIMECORR vs astropy LTT(star, geocentre): median diff {np.median(tc[k][m]*86400 - ltt):+.2f} s, spread {np.std(tc[k][m]*86400 - ltt):.2f} s")
    # TARS implied correction: TARS - raw
    impl = (tt[m] - (t[k][m] - tc[k][m])) * 86400
    print(f"     TARS implied correction {impl.min():+.1f} .. {impl.max():+.1f} s  (star's own: {ltt.min():+.1f} .. {ltt.max():+.1f} s)")
