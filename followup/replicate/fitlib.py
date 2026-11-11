"""Own transit-fit helpers: masked re-detrending and a batman fit with cadence-dependent supersampling."""
import numpy as np
import batman
from scipy.optimize import least_squares
from mypipe import robust_spline, rstd

U = (0.20, 0.40)   # quadratic limb darkening, M3.5V in TESS band (approximate, fixed)

def transit_mask(t, P, t0, half):
    ph = ((t - t0) / P + 0.5) % 1 - 0.5
    return np.abs(ph * P) < half

def redetrend(sectors, P, t0, half=0.11, knot=0.75):
    """sectors: list of (sector, t, f, exptime_s). Returns concatenated t, y, err, sector, exptime."""
    T, Y, E, S, X = [], [], [], [], []
    for sec, t, f, ex in sectors:
        o = np.argsort(t); t, f = t[o], f[o] / np.nanmedian(f)
        m = transit_mask(t, P, t0, half)
        tr = robust_spline(t, f, knot=knot, mask=m)
        y = f / tr - 1
        ok = np.isfinite(y)
        t, y, m = t[ok], y[ok], m[ok]
        s = rstd(y[~m])
        hi = (y > 4 * s)
        hi[1:] |= hi[:-1].copy()
        keep = ~hi
        T.append(t[keep]); Y.append(y[keep]); E.append(np.full(keep.sum(), s)); S.append(np.full(keep.sum(), sec)); X.append(np.full(keep.sum(), ex))
    return [np.concatenate(a) for a in (T, Y, E, S, X)]

class Model:
    def __init__(self, t, exptime):
        self.groups = []
        for ex in np.unique(exptime):
            m = exptime == ex
            p = batman.TransitParams()
            p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w, p.u, p.limb_dark = 0., 10., 0.09, 38., 89., 0., 90., list(U), "quadratic"
            ss = max(1, int(round(ex / 60.0)))   # ~1-min sub-samples
            mod = batman.TransitModel(p, t[m], supersample_factor=ss, exp_time=ex / 86400.0)
            self.groups.append((m, p, mod))
        self.n = t.size
    def __call__(self, t0, P, rp, a, b):
        out = np.empty(self.n)
        inc = np.degrees(np.arccos(np.clip(b / a, 0, 1)))
        for m, p, mod in self.groups:
            p.t0, p.per, p.rp, p.a, p.inc = t0, P, rp, a, inc
            out[m] = mod.light_curve(p) - 1.0
        return out

def fit(t, y, e, exptime, t0, P, rp=0.09, a=38., b=0.5, fix=(), bounds_extra=None):
    mdl = Model(t, exptime)
    names = ["t0", "P", "rp", "a", "b"]
    x0 = dict(t0=t0, P=P, rp=rp, a=a, b=b)
    free = [n for n in names if n not in fix]
    lo = dict(t0=t0 - 0.05, P=P - 0.002, rp=0.01, a=5., b=0.)
    hi = dict(t0=t0 + 0.05, P=P + 0.002, rp=0.5, a=150., b=1.2)
    def resid(v):
        d = dict(x0); d.update(zip(free, v))
        return (y - mdl(d["t0"], d["P"], d["rp"], d["a"], d["b"])) / e
    r = least_squares(resid, [x0[n] for n in free], bounds=([lo[n] for n in free], [hi[n] for n in free]), x_scale="jac")
    J = r.jac
    chi2 = np.sum(r.fun ** 2); dof = y.size - len(free)
    try:
        cov = np.linalg.inv(J.T @ J) * max(1.0, chi2 / dof)
        err = dict(zip(free, np.sqrt(np.diag(cov))))
    except np.linalg.LinAlgError:
        err = {}
    best = dict(x0); best.update(zip(free, r.x))
    best["chi2"], best["dof"] = chi2, dof
    return best, err, mdl

def derived(best):
    P, rp, a, b = best["P"], best["rp"], best["a"], best["b"]
    inc = np.arccos(b / a)
    arg = np.sqrt(np.clip((1 + rp) ** 2 - b ** 2, 0, None)) / (a * np.sin(inc))
    T14 = P / np.pi * np.arcsin(np.clip(arg, 0, 1))
    rho = 3 * np.pi * a ** 3 / (6.674e-8 * (P * 86400) ** 2) / 1.41   # solar units
    return T14, rho
