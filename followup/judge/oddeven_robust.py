"""Robust odd/even test: per-transit depth (fixed best planet shape, linear baseline refit) and
per-transit mid-time; compare parity split against 'pseudo-parity' null splits and a permutation test."""
import os, json, numpy as np, batman
from scipy.optimize import minimize_scalar
HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, "..", "validate", "detrended_tars.npy"))
sec, n, cad, dt, f, s = d.T; n = n.astype(int)
P0 = 10.046776; u = [0.259, 0.385]
res = json.load(open(os.path.join(HERE, "shape_timing.json")))
k, b, rho, dT0, dP, delta = res["planet_rhoprior"]["x"]
G = 6.674e-11
aR = (G * rho * 1408 * (P0 * 86400) ** 2 / (3 * np.pi)) ** (1 / 3); inc = np.degrees(np.arccos(b / aR))
def model(tt, c):
    p = batman.TransitParams(); p.t0 = 0.; p.per = P0; p.rp = k; p.a = aR; p.inc = inc
    p.ecc = 0.; p.w = 90.; p.limb_dark = "quadratic"; p.u = u
    ss = max(1, int(round(c / 2.0)))
    return batman.TransitModel(p, tt, supersample_factor=ss, exp_time=c / 1440.).light_curve(p)
rows = []
for e in np.unique(n):
    m = n == e
    tt = dt[m] - (dT0 + e * dP); y = f[m]; sg = s[m]; c = np.median(cad[m])
    base = model(tt, c) - 1.0
    # depth scale a: y = 1 + a*base (+ linear baseline)
    A = np.vstack([np.ones_like(tt), tt, base]).T
    W = 1 / sg ** 2
    cov = np.linalg.inv(A.T @ (A * W[:, None]))
    coef = cov @ (A.T @ (W * y))
    r = y - A @ coef; red = np.sum(r ** 2 * W) / (len(y) - 3)
    ascale, aerr = coef[2], np.sqrt(cov[2, 2] * max(red, 1.0))
    # per-transit time shift (profile)
    def c2(sh):
        bb = model(tt - sh, c) - 1.0
        A2 = np.vstack([np.ones_like(tt), tt, bb]).T
        cf = np.linalg.lstsq(A2 * np.sqrt(W)[:, None], y * np.sqrt(W), rcond=None)[0]
        return np.sum((y - A2 @ cf) ** 2 * W)
    shs = np.linspace(-0.03, 0.03, 61); cc = np.array([c2(x) for x in shs])
    i = np.argmin(cc)
    rows.append((e, int(sec[m][0]), c, ascale, aerr, shs[i], cc.min(), red, m.sum()))
R = np.array(rows)
e, secs, cads, a, ae = R[:, 0].astype(int), R[:, 1], R[:, 2], R[:, 3], R[:, 4]
print("N transits", len(e), " mean depth scale %.3f" % np.average(a, weights=1 / ae ** 2))
def split_stat(mask):
    w = 1 / ae ** 2
    m1 = np.average(a[mask], weights=w[mask]); m2 = np.average(a[~mask], weights=w[~mask])
    e1 = 1 / np.sqrt(w[mask].sum()); e2 = 1 / np.sqrt(w[~mask].sum())
    # empirical scatter inflation
    chi1 = np.sum((a[mask] - m1) ** 2 * w[mask]) / (mask.sum() - 1); chi2_ = np.sum((a[~mask] - m2) ** 2 * w[~mask]) / ((~mask).sum() - 1)
    e1 *= np.sqrt(max(chi1, 1)); e2 *= np.sqrt(max(chi2_, 1))
    return m1, e1, m2, e2, (m1 - m2) / np.hypot(e1, e2), chi1, chi2_
odd = e % 2 != 0
m1, e1, m2, e2, z, c1, c2_ = split_stat(odd)
print("depth scale odd %.3f+/-%.3f even %.3f+/-%.3f  z=%.2f  (scatter chi2/dof odd %.2f even %.2f)" % (m1, e1, m2, e2, z, c1, c2_))
print("ratio even/odd = %.3f +/- %.3f" % (m2 / m1, (m2 / m1) * np.hypot(e1 / m1, e2 / m2)))
# pseudo-parity nulls
for lab, mk in [("(n//2)%2", (e // 2) % 2 == 0), ("(n//3)%2", (e // 3) % 2 == 0), ("n%4 in{0,1}", np.isin(e % 4, [0, 1])),
                ("n%3==0", e % 3 == 0), ("first half", e < np.median(e))]:
    print("  null split %-12s z=%.2f" % (lab, split_stat(mk)[4]))
rng = np.random.default_rng(1)
zs = np.array([split_stat(rng.permutation(odd))[4] for _ in range(4000)])
print("permutation p(|z|>=obs) = %.4f" % np.mean(np.abs(zs) >= abs(z)))
# by cadence group
for cval in np.unique(cads):
    mm = cads == cval
    w = 1 / ae[mm] ** 2
    o = mm & odd; ev = mm & ~odd
    if o.sum() > 1 and ev.sum() > 1:
        mo = np.average(a[o], weights=1 / ae[o] ** 2); me = np.average(a[ev], weights=1 / ae[ev] ** 2)
        print("  cadence %2d min: n_odd %d n_even %d  odd %.3f even %.3f  (+/- %.3f, %.3f)" % (cval, o.sum(), ev.sum(), mo, me, 1/np.sqrt((1/ae[o]**2).sum()), 1/np.sqrt((1/ae[ev]**2).sum())))
# timing
sh = R[:, 5] * 1440
w = 1 / np.full_like(sh, 1.0)
good = np.abs(sh) < 40
to, te = sh[odd & good], sh[~odd & good]
print("per-transit times: odd mean %.2f +/- %.2f min (n=%d), even mean %.2f +/- %.2f (n=%d); robust medians %.2f %.2f" % (
    to.mean(), to.std(ddof=1) / np.sqrt(len(to)), len(to), te.mean(), te.std(ddof=1) / np.sqrt(len(te)), len(te), np.median(to), np.median(te)))
# outlier influence: jackknife-drop largest-contributors
contrib = (a - np.average(a, weights=1/ae**2)) / ae
order = np.argsort(-np.abs(contrib))
for drop in [1, 3, 5]:
    keep = np.ones(len(a), bool); keep[order[:drop]] = False
    w = 1 / ae ** 2
    mo = np.average(a[keep & odd], weights=w[keep & odd]); me = np.average(a[keep & ~odd], weights=w[keep & ~odd])
    eo = 1 / np.sqrt(w[keep & odd].sum()); ee = 1 / np.sqrt(w[keep & ~odd].sum())
    print("  drop %d most deviant transits -> z = %.2f" % (drop, (mo - me) / np.hypot(eo, ee)))
np.save(os.path.join(HERE, "per_transit.npy"), R)
