"""Multi-planet / extra-signal search tools for TIC 233212125.

load_tars -> prep (mask known planet, detrend, clip, bin, weight) -> coherent BLS (numba, parallel)
-> peak extraction -> vetting.  Also: monotransit (single-event) scan, injection helpers.
"""
import glob
import os

import numba
import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))

# known planet (from the task statement)
P1, TC1, T14_1 = 10.046776, 3343.7340, 1.9 / 24.0
MASK_HW = 1.5 * T14_1          # half-width of the mask around each known transit (days)

# star
MSTAR, RSTAR = 0.347, 0.362
RHO = MSTAR / RSTAR ** 3       # solar units (~7.3)


def t0_central(P, rho=RHO):
    """Central-transit duration (days, k->0, circular) for period P (days)."""
    return P ** (1 / 3) * 365.25 ** (2 / 3) / (np.pi * 215.03 * rho ** (1 / 3))


def mad_std(x):
    x = np.asarray(x)
    return 1.4826 * np.median(np.abs(x - np.median(x)))


# ----------------------------------------------------------------------------- data
def load_tars(tic="233212125", ddir=None):
    ddir = ddir or os.path.join(HERE, "data", "tars" if tic == "233212125" else f"tars_{tic}")
    out = []
    for fn in sorted(glob.glob(os.path.join(ddir, f"*{int(tic):016d}*_lc.fits"))):
        with fits.open(fn) as h:
            sec = int(h[0].header["SECTOR"])
            t = np.asarray(h[1].data["TIME"], float)
            f = np.asarray(h[1].data["FLUX"], float)
        ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
        o = np.argsort(t[ok])
        out.append((sec, t[ok][o], f[ok][o]))
    return out


def load_qlp(ddir=None, col="kspsap"):
    ddir = ddir or os.path.join(HERE, "data", "qlp")
    out = []
    for fn in sorted(glob.glob(os.path.join(ddir, "qlp_s*.npy"))):
        sec = int(os.path.basename(fn)[5:9])
        t, f, fe, sap, q = np.load(fn)
        y = f if col == "kspsap" else sap
        ok = np.isfinite(t) & np.isfinite(y) & (y > 0) & (q == 0)
        o = np.argsort(t[ok])
        out.append((sec, t[ok][o], y[ok][o]))
    return out


def known_mask(t, P=P1, tc=TC1, hw=MASK_HW):
    ph = ((t - tc) / P + 0.5) % 1 - 0.5
    return np.abs(ph * P) < hw


def _bin(t, y, dt):
    idx = np.floor((t - t[0]) / dt).astype(np.int64)
    _, inv, cnt = np.unique(idx, return_inverse=True, return_counts=True)
    return np.bincount(inv, weights=t) / cnt, np.bincount(inv, weights=y) / cnt, cnt


def prep(secs, method="biweight", window=0.5, mask_known=True, bin_dt=10 / 1440,
         inject=None, return_trend=False):
    """secs: list of (sector, t, f).  inject: callable(t) -> multiplicative model or None.
    Returns dict t, y (rel. flux - 1), w (1/sigma^2), sector, season, cad (days)."""
    from wotan import flatten
    T, Y, W, S, C, R = [], [], [], [], [], []
    for sec, t, f in secs:
        f = f / np.median(f)
        if inject is not None:
            f = f * inject(t)
        if mask_known:
            m = ~known_mask(t)
            t, f = t[m], f[m]
        if t.size < 200:
            continue
        cad = np.median(np.diff(t))
        kw = dict(method=method, window_length=window, break_tolerance=0.5, edge_cutoff=0.0)
        if method == "biweight":
            kw["edge_cutoff"] = 0.0
        flat, trend = flatten(t, f, return_trend=True, **kw)
        ok = np.isfinite(flat)
        t, y, fr = t[ok], flat[ok] - 1.0, f[ok]
        s0 = mad_std(y)
        # flares: positive outliers > 3.5 sigma plus 1 point before and 2 after
        hi = y > 3.5 * s0
        hh = hi.copy()
        hh[:-1] |= hi[1:]
        hh[1:] |= hi[:-1]
        hh[2:] |= hi[:-2]
        # isolated single-point negative outliers (not physical at these cadences)
        lo = np.zeros_like(hi)
        if cad < 0.01:   # <= 10 min cadence
            z = y / s0
            nb_ok = np.r_[True, z[:-1] > -2] & np.r_[z[1:] > -2, True]
            lo = (z < -5) & nb_ok
        keep = ~(hh | lo)
        t, y, fr = t[keep], y[keep], fr[keep]
        # drop half-day chunks much noisier than the sector median (scattered light etc.)
        ch = np.floor((t - t[0]) / 0.5).astype(int)
        cs = np.full(ch.max() + 1, np.inf)
        for c in np.unique(ch):
            mc = ch == c
            if mc.sum() > 5:
                cs[c] = mad_std(y[mc])
        good = cs[ch] < 1.8 * np.median(cs[np.isfinite(cs)])
        t, y, fr = t[good], y[good], fr[good]
        if cad < 0.8 * bin_dt:
            _, fr, _ = _bin(t, fr, bin_dt)
            t, y, _ = _bin(t, y, bin_dt)
            cad_b = bin_dt
        else:
            cad_b = cad
        if t.size < 100:
            continue
        # re-centre residuals per orbit segment (split at gaps > 0.5 d): the BLS uses a zero baseline
        seg = np.r_[0, np.cumsum(np.diff(t) > 0.5)]
        for g in np.unique(seg):
            mg = seg == g
            yy = y[mg]
            sg = mad_std(yy)
            cl = np.abs(yy - np.median(yy)) < 4 * sg
            y[mg] = yy - np.mean(yy[cl])
        # local noise per 1-day chunk (robust), floored at 0.8x sector value
        ssec = mad_std(y)
        ch = np.floor((t - t[0]) / 1.0).astype(int)
        sig = np.full(t.size, ssec)
        for c in np.unique(ch):
            mc = ch == c
            if mc.sum() > 20:
                sig[mc] = max(mad_std(y[mc]), 0.8 * ssec)
        R.append(fr - 1.0)
        T.append(t), Y.append(y), W.append(sig ** -2.0)
        S.append(np.full(t.size, sec, np.int16)), C.append(np.full(t.size, cad_b))
    t, y, w, s, c, rr = map(np.concatenate, (T, Y, W, S, C, R))
    o = np.argsort(t)
    d = dict(t=t[o], y=y[o], w=w[o], sector=s[o], cad=c[o], raw=rr[o])
    d["season"] = seasons(d["t"])
    return d


def seasons(t, gap=60.0):
    lab = np.zeros(t.size, int)
    lab[1:] = np.cumsum(np.diff(t) > gap)
    return lab


# ----------------------------------------------------------------------------- BLS
DURS = np.array([0.4, 0.55, 0.75, 1.0, 1.35, 1.8, 2.4, 3.2, 4.3, 5.8, 7.6, 9.5]) / 24.0


def period_grid(T, pmin=0.3, pmax=150.0, cmin=0.02, os_=2.0):
    """Uniform in f^(1/3); phase drift over baseline T < (cmin * P^(1/3)) / os_."""
    du = cmin / (3 * T * os_)
    u = np.arange((1 / pmax) ** (1 / 3), (1 / pmin) ** (1 / 3), du)
    return np.sort(1 / u ** 3)


@numba.njit(parallel=True, fastmath=True, cache=True)
def bls(t, y, w, periods, dbin, durs, dmax_c, dmin_frac):
    """Coherent box search with zero baseline (data detrended).
    For each period: best dip (ll = 0.5*dchi2, dur idx, phase, depth) and best bump (ll).
    Durations allowed: <= dmax_c * P^(1/3) and <= dmin_frac * P."""
    n = periods.size
    ll = np.zeros(n)
    llp = np.zeros(n)
    kbest = np.zeros(n, np.int64)
    phb = np.zeros(n)
    dep = np.zeros(n)
    for i in numba.prange(n):
        P = periods[i]
        nb = int(P / dbin) + 1
        bw = P / nb
        kd = np.empty(durs.size, np.int64)
        for q in range(durs.size):
            kd[q] = max(1, int(round(durs[q] / bw)))
        kmax = kd.max()
        Wc = np.zeros(nb + kmax + 1)
        Sc = np.zeros(nb + kmax + 1)
        for j in range(t.size):
            x = t[j] / P
            b = int((x - np.floor(x)) * nb)
            if b >= nb:
                b = nb - 1
            Wc[b + 1] += w[j]
            Sc[b + 1] += w[j] * y[j]
        for b in range(kmax):
            Wc[nb + 1 + b] = Wc[1 + b]
            Sc[nb + 1 + b] = Sc[1 + b]
        for b in range(1, nb + kmax + 1):
            Wc[b] += Wc[b - 1]
            Sc[b] += Sc[b - 1]
        dlim = dmax_c * P ** (1.0 / 3.0)
        best = 0.0
        bestp = 0.0
        bk = 0
        bs = 0
        bd = 0.0
        for q in range(durs.size):
            if durs[q] > dlim or durs[q] > dmin_frac * P:
                continue
            k = kd[q]
            for st in range(nb):
                sw = Wc[st + k] - Wc[st]
                if sw <= 0:
                    continue
                ss = Sc[st + k] - Sc[st]
                v = ss * ss / sw
                if ss < 0:
                    if v > best:
                        best = v
                        bk = q
                        bs = st
                        bd = -ss / sw
                else:
                    if v > bestp:
                        bestp = v
        ll[i] = 0.5 * best
        llp[i] = 0.5 * bestp
        kbest[i] = bk
        phb[i] = (bs + 0.5 * kd[bk]) / nb
        dep[i] = bd
    return ll, llp, kbest, phb, dep


def run_bls(d, periods, dbin=0.0035, rho_margin=3.0, kmax_ratio=1.3):
    dmax_c = t0_central(1.0, RHO / rho_margin) * kmax_ratio * 1.0
    t0 = d["t"].min()
    ll, llp, kb, ph, dep = bls(d["t"] - t0, d["y"], d["w"], periods, dbin, DURS, dmax_c, 0.2)
    tc = t0 + ph * periods
    return dict(P=periods, ll=ll, llp=llp, snr=np.sqrt(2 * ll), snrp=np.sqrt(2 * llp),
                dur=DURS[kb], tc=tc, depth=dep)


def normalise(spec, periods, width=0.05):
    lp = np.log(periods)
    edges = np.arange(lp.min(), lp.max() + width, width)
    idx = np.clip(np.digitize(lp, edges) - 1, 0, edges.size - 2)
    med = np.zeros(edges.size - 1)
    sd = np.ones(edges.size - 1)
    for i in range(edges.size - 1):
        v = spec[idx == i]
        if v.size > 10:
            med[i] = np.median(v)
            sd[i] = max(mad_std(v), 1e-9)
    xs = 0.5 * (edges[1:] + edges[:-1])
    return (spec - np.interp(lp, xs, med)) / np.interp(lp, xs, sd)


def top_peaks(score, periods, n=10, excl=0.002):
    order = np.argsort(score)[::-1]
    picked = []
    for i in order:
        if all(abs(periods[i] / periods[j] - 1) > excl for j in picked):
            picked.append(i)
            if len(picked) == n:
                break
    return picked


# ----------------------------------------------------------------------------- vetting
def box(y, w, m):
    sw = w[m].sum()
    if sw <= 0:
        return np.nan, np.nan
    return -(w[m] * y[m]).sum() / sw, sw ** -0.5


def red_noise_sigma(d, dur):
    """Ratio beta of binned rms (at bin=dur) to white-noise expectation, per sector, median."""
    betas = []
    for s in np.unique(d["sector"]):
        m = d["sector"] == s
        t, y = d["t"][m], d["y"][m]
        cad = d["cad"][m][0]
        n = max(1, int(round(dur / cad)))
        if n < 2:
            betas.append(1.0)
            continue
        idx = np.floor((t - t[0]) / dur).astype(int)
        _, inv, cnt = np.unique(idx, return_inverse=True, return_counts=True)
        mb = np.bincount(inv, weights=y) / cnt
        good = cnt >= 0.7 * n
        if good.sum() < 10:
            continue
        s1 = mad_std(y)
        sb = mad_std(mb[good])
        exp = s1 / np.sqrt(np.mean(cnt[good]))
        betas.append(sb / exp)
    return float(np.median(betas)) if betas else 1.0


def vet(d, P, tc, dur):
    t, y, w = d["t"], d["y"], d["w"]
    x = (t - tc) / P
    ep = np.round(x).astype(int)
    ph = (x - ep) * P
    intr = np.abs(ph) < dur / 2
    depth, err = box(y, w, intr)
    out = dict(P=P, tc=tc, dur_h=dur * 24, depth_ppt=depth * 1e3, err_ppt=err * 1e3, snr=depth / err)
    beta = red_noise_sigma(d, dur)
    out["beta"] = beta
    out["snr_red"] = depth / (err * beta)
    do, eo = box(y, w, intr & (ep % 2 == 0))
    de, ee = box(y, w, intr & (ep % 2 == 1))
    out["odd_ppt"], out["even_ppt"] = do * 1e3, de * 1e3
    out["oddeven_sig"] = abs(do - de) / np.hypot(eo, ee)
    ph2 = (x % 1 - 0.5) * P   # time from phase 0.5
    sd, se = box(y, w, np.abs(ph2) < dur / 2)
    out["sec_ppt"], out["sec_snr"] = sd * 1e3, sd / se
    # individual events
    evs = []
    for e in np.unique(ep[intr]):
        m = intr & (ep == e)
        if m.sum() >= 2:
            dd, ee_ = box(y, w, m)
            evs.append((e, dd, ee_))
    evs = np.array(evs) if evs else np.zeros((0, 3))
    out["n_tr"] = len(evs)
    if len(evs):
        s2 = (evs[:, 1] / evs[:, 2]) ** 2 * np.sign(evs[:, 1])
        out["max_single_frac"] = float(np.max(s2) / np.sum(np.clip(s2, 0, None))) if np.sum(np.clip(s2, 0, None)) > 0 else np.nan
        out["frac_neg"] = float(np.mean(evs[:, 1] < 0))
    # per season
    seas = []
    for s in np.unique(d["season"]):
        m = intr & (d["season"] == s)
        if m.sum() >= 3:
            dd, ee_ = box(y, w, m)
            seas.append((s, dd * 1e3, ee_ * 1e3))
    out["seasons"] = seas
    if len(seas) > 1:
        sa = np.array(seas)
        chi2 = np.sum(((sa[:, 1] - depth * 1e3) / sa[:, 2]) ** 2)
        out["season_chi2_dof"] = chi2 / (len(sa) - 1)
    out["dur_ratio"] = dur / t0_central(P)
    # shape: box vs V -- compare depth in inner half vs outer half of the box
    inner = np.abs(ph) < dur / 4
    outer = intr & ~inner
    di, ei = box(y, w, inner)
    dO, eO = box(y, w, outer)
    out["inner_ppt"], out["outer_ppt"], out["io_sig"] = di * 1e3, dO * 1e3, (di - dO) / np.hypot(ei, eO)
    return out


def alias_notes(P, Pref=P1, orbit=13.7, tol=0.004):
    notes = []
    for a in range(1, 9):
        for b in range(1, 9):
            r = a / b
            if abs(P / (Pref * r) - 1) < tol and np.gcd(a, b) == 1:
                notes.append(f"{a}/{b} x P1")
    for n in range(1, 11):
        if abs(P / (orbit * n) - 1) < 0.01 or abs(P * n / orbit - 1) < 0.01:
            notes.append(f"orbit 13.7 d harmonic n={n}")
    for n in (1, 2, 3):
        if abs(P - n) / n < 0.003:
            notes.append(f"{n}-day")
    return notes
