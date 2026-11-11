"""Part C (3): fit Tc separately in TARS and QLP (same transit shape), and on the same sectors."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_tars import load_tars
from load_other import load_qlp
from fitlib import redetrend, fit, derived, transit_mask
OUT = os.path.dirname(os.path.abspath(__file__))
ft = json.load(open(os.path.join(OUT, "fit_tars.json")))
F = ft["free"]
P0, T0, rp, a, b = F["P"], F["t0"], F["rp"], F["a"], F["b"]
res = {}
def do(name, secs, fix_shape=True, fixP=True):
    t, y, e, s, ex = redetrend(secs, P0, T0, half=0.11)
    w = transit_mask(t, P0, T0, 0.35)
    fixes = (("rp", "a", "b") if fix_shape else ()) + (("P",) if fixP else ())
    best, err, mdl = fit(t[w], y[w], e[w], ex[w], T0, P0, rp=rp, a=a, b=b, fix=fixes)
    # depth scale: fit a free rp with shape (a, b) fixed and P fixed, to get a depth
    b2, e2, m2 = fit(t[w], y[w], e[w], ex[w], best["t0"], P0, rp=rp, a=a, b=b, fix=("a", "b", "P", "t0"))
    dep = -m2(b2["t0"], P0, b2["rp"], a, b).min()
    ddep = dep * 2 * e2.get("rp", np.nan) / b2["rp"]
    ntr = np.unique(np.round((t[w] - T0) / P0)).size
    res[name] = dict(t0=best["t0"], t0_err=err.get("t0"), P=best["P"], P_err=err.get("P", np.nan), depth_ppt=dep * 1e3,
                     depth_err_ppt=ddep * 1e3, n_epochs=int(ntr), chi2=best["chi2"], dof=best["dof"])
    r = res[name]
    print(f"{name:34s} Tc = {r['t0']:.5f} +/- {r['t0_err']:.5f}  (Tc - TARSall = {(r['t0']-T0)*1440:+6.2f} +/- {r['t0_err']*1440:.2f} min)  "
          f"P = {r['P']:.6f}{' fixed' if fixP else ' +/- %.6f' % r['P_err']}  depth = {r['depth_ppt']:.2f} +/- {r['depth_err_ppt']:.2f} ppt  epochs={ntr}", flush=True)
tars = [(hd["sector"], t, f, float(hd["exptime"])) for hd, t, f, n0 in load_tars()]
qsec = set()
qlp_det = []
for sec, t, f, cad, tall, q in load_qlp("KSPSAP_FLUX"):
    ex = float(np.round(np.median(np.diff(t)) * 86400 / 100) * 100)
    qlp_det.append((sec, t, f, ex)); qsec.add(sec)
qlp_sap = []
for sec, t, f, cad, tall, q in load_qlp("SAP_FLUX"):
    ex = float(np.round(np.median(np.diff(t)) * 86400 / 100) * 100)
    g = f > 0
    qlp_sap.append((sec, t[g], f[g], ex))
print("exposure times used for QLP:", sorted(set(x[3] for x in qlp_det)))
do("TARS all 40 sectors (P fixed)", tars)
do("TARS, QLP sectors only (S40-86)", [x for x in tars if x[0] in qsec])
do("TARS, year 2 only (S14-26)", [x for x in tars if x[0] <= 26])
do("QLP KSPSAP/DET_FLUX, 28 sectors", qlp_det)
do("QLP SAP_FLUX, 28 sectors", qlp_sap)
do("QLP KSPSAP/DET, P free", qlp_det, fixP=False)
do("TARS S40-86, P free", [x for x in tars if x[0] in qsec], fixP=False)
json.dump(res, open(os.path.join(OUT, "partC_tc.json"), "w"), indent=1, default=float)
