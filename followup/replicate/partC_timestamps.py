"""Part C (1): compare cadence time stamps of TARS with QLP (S40-86) and TASOC (S14, 15, 26).
Matching cadences should agree to well below a minute if both are BJD_TDB for this star."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_tars import load_tars
from load_other import load_qlp, load_tasoc
tars = {hd["sector"]: t for hd, t, f, n0 in load_tars()}
print("sector  n_match  median(TARS-QLP) [s]  min  max    (nearest-cadence matching)")
allq = []
for sec, t, f, cad, tall, q in load_qlp():
    if sec not in tars: 
        print(f"S{sec}: not in TARS"); continue
    tq = tall[np.isfinite(tall)]
    tt = tars[sec]
    j = np.clip(np.searchsorted(tq, tt), 1, tq.size - 1)
    near = np.where(np.abs(tq[j] - tt) < np.abs(tq[j - 1] - tt), tq[j], tq[j - 1])
    d = (tt - near) * 86400
    ok = np.abs(d) < 60
    allq.append(np.median(d[ok]))
    print(f"S{sec:>2}  {ok.sum():6d}  {np.median(d[ok]):+8.2f}  {d[ok].min():+8.2f} {d[ok].max():+8.2f}")
print(f"QLP overall median offset {np.median(allq):+.2f} s; range {min(allq):+.2f} .. {max(allq):+.2f} s")
print("\nTASOC: sector  n_match  median(TARS-TASOC) [s]   TASOC TIMECORR range [s]")
for sec, t, fr, fc, q, tc in load_tasoc("ens"):
    tt = tars[sec]
    ta = t[np.isfinite(t)]
    j = np.clip(np.searchsorted(ta, tt), 1, ta.size - 1)
    near = np.where(np.abs(ta[j] - tt) < np.abs(ta[j - 1] - tt), ta[j], ta[j - 1])
    d = (tt - near) * 86400
    ok = np.abs(d) < 120
    print(f"S{sec:>2}  {ok.sum():6d}  {np.median(d[ok]):+8.2f} (min {d[ok].min():+.2f}, max {d[ok].max():+.2f})   "
          f"TIMECORR {np.nanmin(tc)*86400:+.1f} .. {np.nanmax(tc)*86400:+.1f}")
