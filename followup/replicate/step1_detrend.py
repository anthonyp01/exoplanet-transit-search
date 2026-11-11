import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_tars import load_tars
from mypipe import detrend_sector, bin_to, rstd
OUT = os.path.dirname(os.path.abspath(__file__))
rows = load_tars()
T, Y, E, S, TR, YR, SR = [], [], [], [], [], [], []
for hd, t, f, n0 in rows:
    tt, yy = detrend_sector(t, f, knot=0.75)
    # unbinned detrended data kept for later fits
    TR.append(tt); YR.append(yy); SR.append(np.full(tt.size, hd["sector"]))
    tb, yb, nb = bin_to(tt, yy, 30 / 1440)
    keep = nb >= max(1, int(0.5 * np.median(nb)))
    tb, yb = tb[keep], yb[keep]
    s = rstd(yb)
    T.append(tb); Y.append(yb); E.append(np.full(tb.size, s)); S.append(np.full(tb.size, hd["sector"]))
    print(f"S{hd['sector']}: {tt.size} pts -> {tb.size} 30-min bins, sigma30 = {s*1e3:.2f} ppt")
np.savez(os.path.join(OUT, "tars_detrended.npz"), t=np.concatenate(T), y=np.concatenate(Y), dy=np.concatenate(E),
         s=np.concatenate(S), tr=np.concatenate(TR), yr=np.concatenate(YR), sr=np.concatenate(SR))
print("total binned", sum(x.size for x in T))
