"""Independent minimal pipeline (does NOT import or copy project code).
Detrending: iteratively sigma-clipped cubic B-spline (scipy LSQUnivariateSpline), knots every
KNOT days, per contiguous segment (split at gaps > 0.5 d); optional transit mask.
Binning: 30-min bins per sector, per-sector robust noise -> dy.
"""
import numpy as np
from scipy.interpolate import LSQUnivariateSpline

def rstd(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x)))

def robust_spline(t, f, knot=0.75, nsig=3.0, niter=8, mask=None, gap=0.5, min_seg=0.75):
    trend = np.full(f.size, np.nan)
    cuts = np.where(np.diff(t) > gap)[0] + 1
    for idx in np.split(np.arange(t.size), cuts):
        tt, ff = t[idx], f[idx]
        if tt.size < 30 or np.ptp(tt) < min_seg:
            continue
        base = np.ones(tt.size, bool) if mask is None else ~mask[idx]
        use = base.copy()
        model = None
        for it in range(niter):
            tu = tt[use]
            kn = np.arange(tt[0] + knot, tt[-1] - 0.3 * knot, knot)
            # Schoenberg-Whitney: keep knots with >= 5 used points in each interval
            good = []
            last = tu[0]
            for k in kn:
                if np.sum((tu > last) & (tu <= k)) >= 5 and np.sum(tu > k) >= 5:
                    good.append(k); last = k
            try:
                spl = LSQUnivariateSpline(tu, ff[use], good, k=3)
            except Exception:
                p = np.polyfit(tu - tu.mean(), ff[use], 2)
                spl = lambda x, p=p, m=tu.mean(): np.polyval(p, x - m)
            model = spl(tt)
            r = ff - model
            s = rstd(r[use])
            new = base & (np.abs(r) < nsig * s)
            if np.array_equal(new, use):
                break
            use = new
        trend[idx] = model
    return trend

def detrend_sector(t, f, knot=0.75, mask=None, flare_sig=4.0):
    o = np.argsort(t)
    t, f = t[o], f[o] / np.nanmedian(f)
    tr = robust_spline(t, f, knot=knot, mask=None if mask is None else mask[o])
    y = f / tr - 1.0
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    s = rstd(y)
    hi = y > flare_sig * s
    hi[1:] |= hi[:-1].copy()      # also drop the cadence after a flare point
    return t[~hi], y[~hi]

def bin_to(t, y, dt):
    k = np.floor((t - t[0]) / dt).astype(int)
    u, inv = np.unique(k, return_inverse=True)
    n = np.bincount(inv)
    return np.bincount(inv, t) / n, np.bincount(inv, y) / n, n
