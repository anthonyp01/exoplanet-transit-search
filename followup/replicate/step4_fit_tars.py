import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_tars import load_tars
from fitlib import redetrend, fit, derived, transit_mask
OUT = os.path.dirname(os.path.abspath(__file__))
# ephemeris from MY blind BLS (not the quoted one)
z = np.load(os.path.join(OUT, "bls_tars.npz"))
i = np.argmax(z["power"]); Pb, t0b = z["periods"][i], z["t0"][i]
print(f"blind BLS ephemeris: P={Pb:.6f} t0={t0b:.4f}")
secs = [(hd["sector"], t, f, float(hd["exptime"])) for hd, t, f, n0 in load_tars()]
t, y, e, s, ex = redetrend(secs, Pb, t0b, half=0.11)
np.savez(os.path.join(OUT, "tars_masked_detrended.npz"), t=t, y=y, e=e, s=s, ex=ex)
win = transit_mask(t, Pb, t0b, 0.35)
tc_ref = t0b + np.round((3343.7 - t0b) / Pb) * Pb        # reference epoch near the middle of the data
best, err, mdl = fit(t[win], y[win], e[win], ex[win], tc_ref, Pb, rp=0.09, a=38., b=0.5)
T14, rho = derived(best)
print("free fit (TARS, all 40 sectors):")
for k in ("t0", "P", "rp", "a", "b"):
    print(f"  {k} = {best[k]:.6f} +/- {err.get(k, np.nan):.6f}")
print(f"  chi2/dof = {best['chi2']:.0f}/{best['dof']}, depth(model, centre) = {-mdl(best['t0'],best['P'],best['rp'],best['a'],best['b']).min()*1e3:.2f} ppt, "
      f"T14 = {T14*24:.2f} h, rho* = {rho:.2f} rho_sun (catalogue 7.31)")
# fit with catalogue density a/Rs = 38.0
best2, err2, mdl2 = fit(t[win], y[win], e[win], ex[win], tc_ref, Pb, rp=0.09, a=38.03, b=0.5, fix=("a",))
T14b, _ = derived(best2)
print("fit with a/Rs fixed to catalogue density (38.03):")
for k in ("t0", "P", "rp", "b"):
    print(f"  {k} = {best2[k]:.6f} +/- {err2.get(k, np.nan):.6f}")
print(f"  chi2/dof = {best2['chi2']:.0f}/{best2['dof']}, T14 = {T14b*24:.2f} h, Rp = {best2['rp']*0.362*109.1:.2f} Re")
json.dump(dict(free=best, free_err=err, fixed=best2, fixed_err=err2, T14_free_h=T14*24, rho_free=rho, T14_fixed_h=T14b*24),
          open(os.path.join(OUT, "fit_tars.json"), "w"), indent=1, default=float)
# box depth in 1.5 h centred on the fitted ephemeris, and odd/even, secondary, per-season
ph = ((t - best2["t0"]) / best2["P"] + 0.5) % 1 - 0.5
dt = ph * best2["P"]
ep = np.round((t - best2["t0"]) / best2["P"]).astype(int)
w = e ** -2
def box(m):
    return -(w[m] * y[m]).sum() / w[m].sum(), w[m].sum() ** -0.5
inn = np.abs(dt) < 0.5 * 0.9 * T14b
d, de = box(inn)
print(f"box depth (inner 90% of T14): {d*1e3:.2f} +/- {de*1e3:.2f} ppt  (S/N {d/de:.1f})")
do, deo = box(inn & (ep % 2 == 1)); dv, dev = box(inn & (ep % 2 == 0))
print(f"odd {do*1e3:.2f}+/-{deo*1e3:.2f}  even {dv*1e3:.2f}+/-{dev*1e3:.2f}  diff {(do-dv)/np.hypot(deo,dev):.1f} sigma")
ph2 = ((t - best2["t0"]) / best2["P"]) % 1 - 0.5
sd, sde = box(np.abs(ph2 * best2["P"]) < 0.5 * T14b)
print(f"secondary (phase 0.5): {sd*1e3:.2f} +/- {sde*1e3:.2f} ppt")
ntr = np.unique(ep[inn]).size
print(f"transits with in-transit data: {ntr}")
