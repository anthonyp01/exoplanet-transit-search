"""Per-sector depth (shape fixed) and per-season mid-time for TARS, QLP and TASOC; linear-ephemeris check."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_tars import load_tars
from load_other import load_qlp, load_tasoc
from fitlib import redetrend, fit, transit_mask
OUT = os.path.dirname(os.path.abspath(__file__))
F = json.load(open(os.path.join(OUT, "fit_tars.json")))["free"]
P0, T0, rp, a, b = F["P"], F["t0"], F["rp"], F["a"], F["b"]
def depth_fit(secs):
    t, y, e, s, ex = redetrend(secs, P0, T0, half=0.11)
    w = transit_mask(t, P0, T0, 0.35)
    if w.sum() < 10 or not np.any(transit_mask(t, P0, T0, 0.03)):
        return None
    bb, ee, mm = fit(t[w], y[w], e[w], ex[w], T0, P0, rp=rp, a=a, b=b, fix=("a", "b", "P", "t0"))
    # linear depth scale via rp^2 (allow negative by fitting scale on the model shape instead)
    shape = mm(T0, P0, rp, a, b)
    ww = e[w] ** -2
    k = np.sum(ww * shape * y[w]) / np.sum(ww * shape ** 2); dk = np.sum(ww * shape ** 2) ** -0.5
    d0 = -shape.min()
    return k * d0, dk * d0, np.unique(np.round((t[w][np.abs(shape) > 0] - T0) / P0)).size
tars = {hd["sector"]: (hd["sector"], t, f, float(hd["exptime"])) for hd, t, f, n0 in load_tars()}
qlp = {}
for sec, t, f, cad, tall, q in load_qlp("KSPSAP_FLUX"):
    qlp[sec] = (sec, t, f, float(np.round(np.median(np.diff(t)) * 86400 / 100) * 100))
tas = {}
for sec, t, fr, fc, q, tc in load_tasoc("ens"):
    ok = np.isfinite(t) & np.isfinite(fr) & (q == 0) & (fr > 0)
    tas[sec] = (sec, t[ok], fr[ok], 1800.0)
rows = []
print("sector | TARS depth (ppt)    | QLP depth (ppt)     | TASOC depth (ppt)")
for sec in sorted(set(tars) | set(qlp) | set(tas)):
    r = [sec]
    txt = f"S{sec:>2}   "
    for src in (tars, qlp, tas):
        v = depth_fit([src[sec]]) if sec in src else None
        r.append(v)
        txt += f"| {v[0]*1e3:6.2f} +/- {v[1]*1e3:5.2f} (n={v[2]}) " if v else "|         --          "
    rows.append(r)
    print(txt, flush=True)
# chi2 of per-sector TARS depths about the weighted mean
d = np.array([[r[1][0], r[1][1]] for r in rows if r[1]])
mu = np.sum(d[:, 0] / d[:, 1] ** 2) / np.sum(d[:, 1] ** -2)
print(f"TARS per-sector depths: weighted mean {mu*1e3:.2f} ppt, chi2/dof = {np.sum(((d[:,0]-mu)/d[:,1])**2):.1f}/{len(d)-1}")
dq = np.array([[r[2][0], r[2][1]] for r in rows if r[2]])
muq = np.sum(dq[:, 0] / dq[:, 1] ** 2) / np.sum(dq[:, 1] ** -2)
print(f"QLP per-sector depths: weighted mean {muq*1e3:.2f} ppt, chi2/dof = {np.sum(((dq[:,0]-muq)/dq[:,1])**2):.1f}/{len(dq)-1}")
json.dump([[r[0]] + [list(map(float, x)) if x else None for x in r[1:]] for r in rows], open(os.path.join(OUT, "persector_depths.json"), "w"))
