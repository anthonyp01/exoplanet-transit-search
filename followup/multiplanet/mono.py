"""Single-event (monotransit) search.
Method A: local quadratic baseline + box, fitted to the UNDETRENDED flux at each trial epoch.
Method B: plain box on the biweight-detrended flux (window 1.0 d).
Null: the same statistic for positive boxes (brightenings).
usage: python mono.py <tic|233212125> <tag>"""
import sys

import numba
import numpy as np

import mp

DURS_H = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0])


@numba.njit(parallel=True, cache=True)
def local_poly_box(t, y, w, tcs, D, W, cad_min_frac):
    n = tcs.size
    dep = np.full(n, np.nan)
    err = np.full(n, np.nan)
    nin = np.zeros(n, np.int64)
    for i in numba.prange(n):
        tc = tcs[i]
        lo = np.searchsorted(t, tc - D / 2 - W)
        hi = np.searchsorted(t, tc + D / 2 + W)
        if hi - lo < 10:
            continue
        A = np.zeros((4, 4))
        bvec = np.zeros(4)
        n_in = 0
        n_l = 0
        n_r = 0
        for j in range(lo, hi):
            x = (t[j] - tc) / (D / 2 + W)
            inb = abs(t[j] - tc) < D / 2
            if inb:
                n_in += 1
            elif t[j] < tc:
                n_l += 1
            else:
                n_r += 1
            v = np.array([1.0, x, x * x, 1.0 if inb else 0.0])
            for a in range(4):
                bvec[a] += w[j] * v[a] * y[j]
                for c in range(4):
                    A[a, c] += w[j] * v[a] * v[c]
        if n_in < 3 or n_l < 5 or n_r < 5:
            continue
        # require the box to be reasonably filled (vs 10-min cadence)
        if n_in < cad_min_frac * D / (10.0 / 1440.0) and n_in < 0.5 * D / (30.0 / 1440.0):
            continue
        det = np.linalg.det(A)
        if abs(det) < 1e-300:
            continue
        Ai = np.linalg.inv(A)
        coef = Ai @ bvec
        dep[i] = -coef[3]
        err[i] = np.sqrt(Ai[3, 3])
        nin[i] = n_in
    return dep, err, nin


@numba.njit(parallel=True, cache=True)
def plain_box(t, y, w, tcs, D):
    n = tcs.size
    dep = np.full(n, np.nan)
    err = np.full(n, np.nan)
    for i in numba.prange(n):
        lo = np.searchsorted(t, tcs[i] - D / 2)
        hi = np.searchsorted(t, tcs[i] + D / 2)
        if hi - lo < 3:
            continue
        sw = 0.0
        sy = 0.0
        for j in range(lo, hi):
            sw += w[j]
            sy += w[j] * y[j]
        dep[i] = -sy / sw
        err[i] = 1 / np.sqrt(sw)
    return dep, err


def trial_centres(t, D, step_frac=0.2):
    """Centres every step_frac*D, only where data exist within D/2."""
    step = step_frac * D
    tcs = np.arange(t.min(), t.max(), step)
    idx = np.searchsorted(t, tcs)
    idx = np.clip(idx, 1, t.size - 1)
    near = np.minimum(np.abs(t[idx] - tcs), np.abs(t[idx - 1] - tcs))
    return tcs[near < D / 2]


def run(d, label):
    t, w = d["t"], d["w"]
    res = []
    for Dh in DURS_H:
        D = Dh / 24
        tcs = trial_centres(t, D)
        W = max(0.35, 1.5 * D)
        beta = mp.red_noise_sigma(d, D)
        for sign, name in ((1, "dip"), (-1, "bump")):
            dep, err, nin = local_poly_box(t, sign * d["raw"], w, tcs, D, W, 0.5)
            snrA = dep / err / beta
            depB, errB = plain_box(t, sign * d["y1"], w, tcs, D)
            snrB = depB / errB / d["beta1"][Dh]
            res.append((Dh, name, tcs, snrA, dep, snrB, depB, beta))
    return res


def events(res, thr=6.0, kind="dip", method="A"):
    """Cluster significant trials into events; return list of (tc, Dh, snrA, depthA, snrB)."""
    ev = []
    for Dh, name, tcs, snrA, dep, snrB, depB, beta in res:
        if name != kind:
            continue
        s = snrA if method == "A" else snrB
        m = np.where(np.isfinite(s) & (s > thr))[0]
        for i in m:
            ev.append((tcs[i], Dh, snrA[i], dep[i] * 1e3, snrB[i], depB[i] * 1e3))
    ev.sort(key=lambda e: -(e[2] if method == "A" else e[4]))
    out = []
    for e in ev:
        if all(abs(e[0] - o[0]) > 0.5 for o in out):
            out.append(e)
    return out


if __name__ == "__main__":
    import pickle
    tic, tag = sys.argv[1], sys.argv[2]
    secs = mp.load_tars(tic)
    d = mp.prep(secs, method="biweight", window=0.5, mask_known=(tic == "233212125"))
    d1 = mp.prep(secs, method="biweight", window=1.0, mask_known=(tic == "233212125"))
    # align method-B data (window 1.0) to the same timestamps (nearest match)
    idx = np.clip(np.searchsorted(d1["t"], d["t"]), 0, d1["t"].size - 1)
    ok = np.abs(d1["t"][idx] - d["t"]) < 1e-6
    for k in list(d.keys()):
        if isinstance(d[k], np.ndarray) and d[k].size == ok.size:
            d[k] = d[k][ok]
    d["y1"] = d1["y"][idx[ok]]
    d["beta1"] = {Dh: mp.red_noise_sigma(dict(t=d["t"], y=d["y1"], sector=d["sector"], cad=d["cad"]), Dh / 24) for Dh in DURS_H}
    res = run(d, tag)
    pickle.dump(dict(res=res, t=d["t"], raw=d["raw"], y=d["y"], y1=d["y1"], w=d["w"], sector=d["sector"]), open(f"mono_{tag}.pkl", "wb"))
    for kind in ("dip", "bump"):
        evA = events(res, 5.0, kind, "A")
        print(tag, kind, "method A: n(>5)", len(evA), "n(>6)", sum(e[2] > 6 for e in evA), "n(>7)", sum(e[2] > 7 for e in evA))
        for e in evA[:8]:
            print(f"   tc={e[0]:10.4f} D={e[1]:4.1f}h snrA={e[2]:5.2f} depA={e[3]:6.2f}ppt snrB={e[4]:5.2f} depB={e[5]:6.2f}")
