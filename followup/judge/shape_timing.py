"""Judge checks on the validate lens' detrended TARS transit windows (99 transits, all cadences):
 1) planet fit with stellar-density prior + linear ephemeris refit
 2) odd/even mid-time offset (constrains e*cos(w) of a putative 20.09-d EB) and odd/even depth
 3) physically constrained circular twin-EB (k~1, P=20.09 d, a/R fixed by masses/radii) vs planet: delta-chi2
"""
import os, json, numpy as np, batman
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, "..", "validate", "detrended_tars.npy"))
sec, n, cad, dt, f, s = d.T
n = n.astype(int); P0 = 10.046776
u = [0.259, 0.385]
G = 6.674e-11; RSUN = 6.957e8; MSUN = 1.989e30; RHOSUN = 1408.0
groups = {}
for c in np.unique(np.round(cad)):
    m = np.round(cad) == c
    groups[c] = m
print("cadences (min):", {int(k): int(v.sum()) for k, v in groups.items()}, "epochs:", len(np.unique(n)))
odd = (n % 2 != 0)

def lc(tt, rp, aR, inc_deg, per):
    out = np.empty_like(tt)
    for c, m in groups.items():
        p = batman.TransitParams(); p.t0 = 0.; p.per = per; p.rp = rp; p.a = aR; p.inc = inc_deg
        p.ecc = 0.; p.w = 90.; p.limb_dark = "quadratic"; p.u = u
        ss = max(1, int(round(c / 2.0)))
        mod = batman.TransitModel(p, tt[m], supersample_factor=ss, exp_time=c / 1440.)
        out[m] = mod.light_curve(p)
    return out

def aR_from_rho(rho, per):
    return (G * rho * RHOSUN * (per * 86400) ** 2 / (3 * np.pi)) ** (1 / 3)

def tshift(dT0, dP, delta):
    sgn = np.where(odd, 0.5, -0.5)
    return dt - (dT0 + n * dP + sgn * delta)

def chi2_planet(x, rho_prior=True, split=False):
    if split:
        k1, k2, b, rho, dT0, dP, delta = x
    else:
        k1, b, rho, dT0, dP, delta = x; k2 = k1
    if not (0.01 < k1 < 0.5 and 0.01 < k2 < 0.5 and 0 <= b < 1 + k1 and 0.3 < rho < 40):
        return 1e12
    aR = aR_from_rho(rho, P0); inc = np.degrees(np.arccos(b / aR))
    tt = tshift(dT0, dP, delta)
    m = np.empty_like(tt)
    if split:
        m[odd] = lc(tt[odd], k1, aR, inc, P0)[...] if False else 0
        mo = lc(tt, k1, aR, inc, P0); me = lc(tt, k2, aR, inc, P0)
        m = np.where(odd, mo, me)
    else:
        m = lc(tt, k1, aR, inc, P0)
    c2 = np.sum(((f - m) / s) ** 2)
    if rho_prior:
        c2 += ((rho - 7.3) / (0.15 * 7.3)) ** 2
    return c2

res = {}
x0 = [0.093, 0.6, 7.3, 0.0, 4e-5, 0.0]
best = None
for b0 in [0.2, 0.5, 0.7, 0.85]:
    for rp in [True]:
        r = minimize(chi2_planet, [0.093, b0, 7.3, 0.0, 4e-5, 0.0], args=(True, False), method="Nelder-Mead",
                     options=dict(maxiter=6000, maxfev=6000, xatol=1e-7, fatol=1e-4))
        if best is None or r.fun < best.fun: best = r
print("planet (rho prior 15%) chi2", best.fun, "x", best.x)
res["planet_rhoprior"] = dict(chi2=float(best.fun), x=list(map(float, best.x)))
xp = best.x
# free-density fit for reference
bestf = None
for b0 in [0.3, 0.6, 0.85, 0.95]:
    r = minimize(chi2_planet, [xp[0], b0, 4.0, xp[3], xp[4], xp[5]], args=(False, False), method="Nelder-Mead",
                 options=dict(maxiter=6000, maxfev=6000, xatol=1e-7, fatol=1e-4))
    if bestf is None or r.fun < bestf.fun: bestf = r
print("planet (rho free) chi2", bestf.fun, "x", bestf.x)
res["planet_free"] = dict(chi2=float(bestf.fun), x=list(map(float, bestf.x)))

# odd/even timing: profile delta with shape fixed at best, dT0,dP free
def prof_delta(delta):
    fun = lambda y: chi2_planet([xp[0], xp[1], xp[2], y[0], y[1], delta], True, False)
    r = minimize(fun, [xp[3], xp[4]], method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-5))
    return r.fun
grid = np.linspace(-0.008, 0.008, 33)
pr = np.array([prof_delta(g) for g in grid])
i = np.argmin(pr); c = np.polyfit(grid[max(0, i - 6):i + 7], pr[max(0, i - 6):i + 7], 2)
dmin = -c[1] / (2 * c[0]); derr = 1 / np.sqrt(c[0])
print("odd-even timing offset: %.2f +/- %.2f min" % (dmin * 1440, derr * 1440))
res["odd_even_dt_min"] = [float(dmin * 1440), float(derr * 1440)]
PEB = 2 * P0
res["ecosw_1sigma"] = float(derr / (2 * PEB / np.pi))
res["ecosw_best"] = float(dmin / (2 * PEB / np.pi))
print("=> e cos w = %.2e +/- %.2e" % (res["ecosw_best"], res["ecosw_1sigma"]))

# odd/even depth
r = minimize(chi2_planet, [xp[0], xp[0], xp[1], xp[2], xp[3], xp[4], 0.0], args=(True, True), method="Nelder-Mead",
             options=dict(maxiter=8000, maxfev=8000, xatol=1e-7, fatol=1e-4))
k1, k2 = r.x[0], r.x[1]
print("odd/even split: k_odd %.4f k_even %.4f chi2 %.2f (vs %.2f)" % (k1, k2, r.fun, best.fun))
res["odd_even_k"] = [float(k1), float(k2), float(r.fun)]

# twin EB circular: two equal stars, flux ratio 0.5, P = 2*P0, k=0.999; a/R1 from masses & radius with scale freedom
def chi2_twin(x, M1, R1, aR_prior_frac=0.10):
    bb, dT0, dP, scl, fr = x   # bb: impact param in units of R1; scl multiplies a/R1; fr = flux fraction of eclipsed star
    aR0 = (G * 2 * M1 * MSUN * (PEB * 86400) ** 2 / (4 * np.pi ** 2)) ** (1 / 3) / (R1 * RSUN)
    aR = aR0 * scl
    if not (0.0 < bb < 1.999 and 0.3 < scl < 3 and 0.3 < fr < 0.7):
        return 1e12
    inc = np.degrees(np.arccos(bb / aR))
    tt = tshift(dT0, dP, 0.0)
    f1 = lc(tt, 0.999, aR, inc, PEB)
    m = fr * f1 + (1 - fr)
    c2 = np.sum(((f - m) / s) ** 2)
    c2 += ((scl - 1) / aR_prior_frac) ** 2 + ((fr - 0.5) / 0.03) ** 2
    return c2

for lab, M1, R1 in [("tic_twin(0.347,0.3615)", 0.347, 0.3615), ("sed_twin(0.27,0.28)", 0.27, 0.28)]:
    bt = None
    for bb in [1.75, 1.8, 1.85, 1.9]:
        r = minimize(chi2_twin, [bb, xp[3], xp[4], 1.0, 0.5], args=(M1, R1), method="Nelder-Mead",
                     options=dict(maxiter=6000, maxfev=6000, xatol=1e-7, fatol=1e-4))
        if bt is None or r.fun < bt.fun: bt = r
    print("twin EB circ", lab, "chi2 %.2f  dchi2 vs planet %.2f  x" % (bt.fun, bt.fun - best.fun), bt.x)
    res["twinEB_" + lab] = dict(chi2=float(bt.fun), dchi2=float(bt.fun - best.fun), x=list(map(float, bt.x)))
    # unconstrained density (what an eccentric orbit could mimic): wide prior on scale
    bt2 = None
    for bb in [1.7, 1.8, 1.9]:
        for sc in [0.6, 0.8, 1.0]:
            r = minimize(chi2_twin, [bb, xp[3], xp[4], sc, 0.5], args=(M1, R1, 10.0), method="Nelder-Mead",
                         options=dict(maxiter=6000, maxfev=6000, xatol=1e-7, fatol=1e-4))
            if bt2 is None or r.fun < bt2.fun: bt2 = r
    print("twin EB free a/R", lab, "chi2 %.2f  dchi2 vs planet %.2f  x" % (bt2.fun, bt2.fun - best.fun), bt2.x)
    res["twinEB_freeaR_" + lab] = dict(chi2=float(bt2.fun), dchi2=float(bt2.fun - best.fun), x=list(map(float, bt2.x)))
json.dump(res, open(os.path.join(HERE, "shape_timing.json"), "w"), indent=1)
