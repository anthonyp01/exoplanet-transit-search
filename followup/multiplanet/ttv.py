"""Transit-timing check of the known 10.0468-d planet: fit a fixed-shape batman model
(shape from a global fit) with a free mid-time shift + depth scale per group of transits.
Groups: observing seasons, and ~4-sector chunks.  Detrending: biweight 0.5 d with the
transits masked while computing the trend (so the depth is not suppressed)."""
import numpy as np
import batman
from scipy.optimize import minimize_scalar
from wotan import flatten

import mp

secs = mp.load_tars()
T, Y, E, S = [], [], [], []
for sec, t, f in secs:
    f = f / np.median(f)
    intr = mp.known_mask(t, hw=0.15)
    ff = f.copy()
    ff[intr] = np.nan          # wotan ignores NaN when computing the trend
    trend = flatten(t, ff, method="biweight", window_length=0.75, return_trend=True, break_tolerance=0.5)[1]
    # interpolate the trend across masked points
    ok = np.isfinite(trend)
    trend = np.interp(t, t[ok], trend[ok])
    y = f / trend - 1
    sig = mp.mad_std(y[~intr])
    keep = (y < 4 * sig)  # clip flares
    cad = np.median(np.diff(t))
    T.append(t[keep]); Y.append(y[keep]); E.append(np.full(keep.sum(), sig)); S.append(np.full(keep.sum(), sec))
t, y, e, s = map(np.concatenate, (T, Y, E, S))
near = mp.known_mask(t, hw=0.3)
t, y, e, s = t[near], y[near], e[near], s[near]
cad = np.array([0.0208 if ss < 27 else (0.00694 if ss < 56 else 0.00231) for ss in s])


def model(tt, tc, P, k, b, aR, cadv):
    out = np.zeros_like(tt)
    for c in np.unique(cadv):
        m = cadv == c
        pm = batman.TransitParams()
        pm.t0, pm.per, pm.rp, pm.a = tc, P, k, aR
        pm.inc = np.degrees(np.arccos(min(b / aR, 1)))
        pm.ecc, pm.w, pm.u, pm.limb_dark = 0.0, 90.0, [0.18, 0.38], "quadratic"
        mm = batman.TransitModel(pm, tt[m], supersample_factor=max(1, int(round(c / 0.0014))), exp_time=c)
        out[m] = mm.light_curve(pm) - 1
    return out


# global shape fit (coarse): k, b with aR from catalogue density; tc/P from the task
aR = 215.03 * (mp.P1 / 365.25) ** (2 / 3) * mp.RHO ** (1 / 3)
best = None
for k in np.linspace(0.075, 0.11, 8):
    for b in np.linspace(0.0, 0.85, 10):
        m = model(t, mp.TC1, mp.P1, k, b, aR, cad)
        chi = np.sum(((y - m) / e) ** 2)
        if best is None or chi < best[0]:
            best = (chi, k, b)
chi0 = np.sum((y / e) ** 2)
print(f"global: k={best[1]:.4f} b={best[2]:.2f} aR={aR:.1f}  dchi2 vs flat = {chi0-best[0]:.1f} (S/N~{np.sqrt(chi0-best[0]):.1f})")
k, b = best[1], best[2]
epoch = np.round((t - mp.TC1) / mp.P1).astype(int)


def fit_group(m):
    """Best-fit time shift (min) and its 1-sigma error from the chi2 curve (depth scale free)."""
    tt, yy, ee, cc = t[m], y[m], e[m], cad[m]
    shifts = np.linspace(-40, 40, 161) / 1440
    chis = []
    for dt in shifts:
        mod = model(tt, mp.TC1 + dt, mp.P1, k, b, aR, cc)
        a = np.sum(mod * yy / ee ** 2) / np.sum(mod ** 2 / ee ** 2)   # free depth scale
        chis.append(np.sum(((yy - a * mod) / ee) ** 2))
    chis = np.array(chis)
    i = np.argmin(chis)
    # parabola around min
    j = slice(max(0, i - 6), min(chis.size, i + 7))
    c2 = np.polyfit(shifts[j] * 1440, chis[j], 2)
    dt_best = -c2[1] / (2 * c2[0])
    err = 1 / np.sqrt(c2[0]) if c2[0] > 0 else np.nan
    dchi = np.sum((yy / ee) ** 2) - chis.min()
    return dt_best, err, dchi, np.unique(epoch[m]).size


seas = mp.seasons(t, gap=60)
print("\nper-season O-C (minutes) vs task ephemeris (P=10.046776, Tc=3343.7340):")
res = []
for g in np.unique(seas):
    m = seas == g
    dt, er, dchi, ne = fit_group(m)
    tmid = np.median(t[m])
    res.append((tmid, dt, er))
    print(f"  season {g}: sectors {np.unique(s[m]).min()}-{np.unique(s[m]).max()}, {ne} epochs, dchi2={dchi:6.1f}, O-C = {dt:+6.2f} +- {er:5.2f} min")
res = np.array(res)
# chunks of ~4 sectors
print("\nper ~4-sector chunk O-C:")
us = np.unique(s)
chunks = [us[i:i + 4] for i in range(0, us.size, 4)]
cres = []
for ch in chunks:
    m = np.isin(s, ch)
    dt, er, dchi, ne = fit_group(m)
    cres.append((np.median(t[m]), dt, er, dchi))
    print(f"  sectors {ch[0]:>2}-{ch[-1]:<2}: {ne:2d} epochs dchi2={dchi:6.1f}  O-C = {dt:+6.2f} +- {er:5.2f} min")
cres = np.array(cres)
ok = np.isfinite(cres[:, 2]) & (cres[:, 3] > 9)
# fit a linear ephemeris correction to the chunk times, report chi2
A = np.column_stack([np.ones(ok.sum()), (cres[ok, 0] - mp.TC1) / mp.P1])
wv = 1 / cres[ok, 2] ** 2
coef = np.linalg.solve(A.T @ (A * wv[:, None]), A.T @ (wv * cres[ok, 1]))
resid = cres[ok, 1] - A @ coef
chi2 = np.sum(resid ** 2 * wv)
from scipy.stats import chi2 as C2
print(f"\nlinear-ephemeris refit to chunk times: dTc={coef[0]:+.2f} min, dP={coef[1]*60:+.3f} s; chi2={chi2:.1f} for {ok.sum()-2} dof, p={C2.sf(chi2, ok.sum()-2):.3f}; rms resid {np.std(resid):.1f} min")
np.save("ttv_chunks.npy", cres)
