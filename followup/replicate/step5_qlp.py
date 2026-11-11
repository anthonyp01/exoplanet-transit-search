"""QLP: own detrending of SAP_FLUX (QUALITY==0), 30-min binning for the blind BLS."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_other import load_qlp
from mypipe import detrend_sector, bin_to, rstd
OUT = os.path.dirname(os.path.abspath(__file__))
col = sys.argv[1] if len(sys.argv) > 1 else "SAP_FLUX"
T, Y, E, S = [], [], [], []
for sec, t, f, cad, tall, q in load_qlp(col):
    good = f > 0 if col == "SAP_FLUX" else np.isfinite(f)
    tt, yy = detrend_sector(t[good], f[good], knot=0.75)
    tb, yb, nb = bin_to(tt, yy, 30 / 1440)
    keep = nb >= max(1, int(0.5 * np.median(nb)))
    tb, yb = tb[keep], yb[keep]
    s = rstd(yb)
    print(f"QLP S{sec}: {t.size} good-quality pts ({(q!=0).sum()} flagged of {q.size}) -> {tb.size} bins, sigma30={s*1e3:.2f} ppt")
    T.append(tb); Y.append(yb); E.append(np.full(tb.size, s)); S.append(np.full(tb.size, sec))
np.savez(os.path.join(OUT, f"qlp_{col}_detrended.npz"), t=np.concatenate(T), y=np.concatenate(Y), dy=np.concatenate(E), s=np.concatenate(S))
