"""Transit search in TESS light curves from TARS, the TESS All-Sky Rotation Survey
(Boyle, Bouma & Mann 2026; https://archive.stsci.edu/hlsp/tars).

Per star:
  fetch every sector -> normalise + biweight-detrend each sector (wotan)
  -> clip flares and noisy stretches -> bin to 10 min
  -> semi-coherent box search (BLS run per observing season, log-likelihoods summed)
  -> coherent refinement of the best peaks on all data -> vetting statistics.
"""
import io
import os
import time

import numba
import numpy as np
import requests
from astropy.io import fits

DATA_DIR = os.environ.get("HUNT_DATA", "hunt_data")
BASE_URL = "https://archive.stsci.edu/hlsps/"
BIN = 20 / 1440                  # bin width for fine-cadence sectors (days)
DBIN = 10 / 1440                 # phase-bin width inside the box search (days)
DURATIONS = np.array([0.02, 0.03, 0.042, 0.058, 0.08, 0.11, 0.15, 0.2])  # trial durations (days)
PMIN, PMAX = 0.3, 60.0           # period range (days)
OVERSAMPLE = 1.2                 # period-grid oversampling for the per-season search
DMIN0 = 0.021                    # shortest duration considered at P = 1 d, scaling as P^(1/3)

_session = requests.Session()
_session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64))


# ----------------------------------------------------------------------------- data access
def coverage(tics):
    """TIC ID -> sorted list of (sector, URL) for every TARS light curve of that star."""
    from astroquery.mast import Observations
    out = {}
    tics = [str(int(t)) for t in tics]
    for i in range(0, len(tics), 200):
        obs = Observations.query_criteria(provenance_name="tars", target_name=tics[i:i + 200])
        for r in obs:
            if not str(r["dataURL"]).endswith("_lc.fits"):
                continue
            out.setdefault(int(r["target_name"]), []).append(
                (int(r["sequence_number"]), r["dataURL"].replace("mast:HLSP/", BASE_URL)))
    return {k: sorted(set(v)) for k, v in out.items()}


def _get(url, tries=4):
    for k in range(tries):
        try:
            r = _session.get(url, timeout=60)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(1 + 2 * k)
    return None


def _read(item):
    sector, url = item
    raw = _get(url)
    if raw is None:
        return None
    with fits.open(io.BytesIO(raw)) as h:
        t = np.asarray(h[1].data["TIME"], float)
        f = np.asarray(h[1].data["FLUX"], float)
        prot = h[1].header.get("PER1", np.nan)
        snr1 = h[1].header.get("SNR1", np.nan)
    ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
    return sector, t[ok], f[ok], prot, snr1


def fetch(files, pool):
    """Download every sector of one star. Returns (t, f, sector, rotation-peaks) or None."""
    res = [r for r in pool.map(_read, files) if r is not None and r[1].size > 100]
    if not res:
        return None
    t = np.concatenate([r[1] for r in res])
    f = np.concatenate([r[2] for r in res])
    s = np.concatenate([np.full(r[1].size, r[0], np.int16) for r in res])
    rot = np.array([[r[0], r[3], r[4]] for r in res], float)
    return t, f, s, rot


# ----------------------------------------------------------------------------- preprocessing
def mad_std(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def _bin(t, y, dt):
    idx = np.floor((t - t[0]) / dt).astype(np.int64)
    _, inv, cnt = np.unique(idx, return_inverse=True, return_counts=True)
    return np.bincount(inv, weights=t) / cnt, np.bincount(inv, weights=y) / cnt


ROT_SNR = 100      # TARS periodogram peak / median power above which rotation is removed first
ROT_PMAX = 5.0     # only rotation faster than this (days) needs explicit removal


def remove_rotation(tt, ff, prot, niter=4):
    """Divide out a harmonic model of spot modulation at the TARS rotation period.
    Harmonics 0.5, 1, 1.5, 2, 3 x f_rot, each with quadratically evolving amplitude;
    points more than 3 sigma off the model (transits, flares) are excluded from the fit."""
    tau = (tt - tt.mean()) / (0.5 * np.ptp(tt))
    cols = [tau ** j for j in range(3)]
    for h in (0.5, 1, 1.5, 2, 3):
        arg = 2 * np.pi * h * tt / prot
        for j in range(3):
            cols += [tau ** j * np.sin(arg), tau ** j * np.cos(arg)]
    A = np.column_stack(cols)
    keep = np.ones(tt.size, bool)
    for _ in range(niter):
        coef, *_ = np.linalg.lstsq(A[keep], ff[keep], rcond=None)
        model = A @ coef
        r = ff - model
        keep = np.abs(r) < 3 * mad_std(r[keep])
    return ff / model


def prep(t, f, s, rot=None, window=0.5):
    """Detrend each sector, clip flares and noisy stretches, bin to 20 min.
    `rot` rows are (sector, TARS rotation period, TARS peak SNR); fast, strong rotators
    get their spot modulation divided out and a shorter biweight window.
    Returns dict of arrays: t, y (relative flux - 1), w (1/sigma^2), sector, season."""
    from wotan import flatten
    rot_by_sec = {int(r[0]): (r[1], r[2]) for r in rot} if rot is not None else {}
    T, Y, W, S = [], [], [], []
    for sec in np.unique(s):
        m = s == sec
        o = np.argsort(t[m])
        tt, ff = t[m][o], f[m][o] / np.median(f[m])
        prot, psnr = rot_by_sec.get(int(sec), (np.nan, np.nan))
        win = window
        if np.isfinite(prot) and psnr > ROT_SNR and prot < ROT_PMAX:
            ff = remove_rotation(tt, ff, prot)
            if prot < 2:
                win = min(window, 0.35)
        flat = flatten(tt, ff, method="biweight", window_length=win,
                       break_tolerance=0.25, edge_cutoff=0.1)
        ok = np.isfinite(flat)
        tt, y = tt[ok], flat[ok] - 1.0
        if tt.size < 100:
            continue
        # flares: positive outliers and the point after each
        hi = y > 4 * mad_std(y)
        hi[1:] |= hi[:-1].copy()
        tt, y = tt[~hi], y[~hi]
        # drop half-day chunks much noisier than the rest of the sector (scattered light)
        chunk = np.floor((tt - tt[0]) / 0.5).astype(int)
        cs = np.full(chunk.max() + 1, np.inf)
        for c in np.unique(chunk):
            mc = chunk == c
            if mc.sum() > 5:
                cs[c] = mad_std(y[mc])
        good = cs[chunk] < 2.0 * np.median(cs[np.isfinite(cs)])
        tt, y = tt[good], y[good]
        if np.median(np.diff(tt)) < 0.8 * BIN:
            tt, y = _bin(tt, y, BIN)
        sig = mad_std(y)
        if not np.isfinite(sig) or sig <= 0 or tt.size < 100:
            continue
        T.append(tt), Y.append(y), W.append(np.full(tt.size, sig ** -2)), S.append(np.full(tt.size, sec, np.int16))
    if not T:
        return None
    t, y, w, s = map(np.concatenate, (T, Y, W, S))
    return dict(t=t, y=y, w=w, sector=s, season=seasons(t, s))


def seasons(t, s, gap=40.0):
    """Label contiguous runs of sectors (gaps < `gap` days) as observing seasons."""
    secs = np.unique(s)
    lo = np.array([t[s == k].min() for k in secs])
    hi = np.array([t[s == k].max() for k in secs])
    o = np.argsort(lo)
    lab = np.zeros(secs.size, int)
    for i in range(1, secs.size):
        lab[o[i]] = lab[o[i - 1]] + (lo[o[i]] - hi[o[i - 1]] > gap)
    return lab[np.searchsorted(secs, s)]


# ----------------------------------------------------------------------------- box search
def period_grid(T, pmin=PMIN, pmax=PMAX, oversample=OVERSAMPLE):
    """Periods sampled so the phase drift over baseline T stays below the shortest
    plausible duration (DMIN0 * P^(1/3)) / oversample: uniform in frequency^(1/3)."""
    du = DMIN0 / (3 * T * oversample)
    u = np.arange((1 / pmax) ** (1 / 3), (1 / pmin) ** (1 / 3), du)
    return np.sort(1 / u ** 3)


def dur_coeff(rho, margin=2.0):
    """Coefficient c such that c * P^(1/3) (days) is the longest plausible transit:
    central transit of a companion with R_p/R_s = 0.3 on a circular orbit, around a star
    `margin` times less dense than catalogued. rho in solar units."""
    if not np.isfinite(rho) or rho <= 0:
        rho = 1.0
    return 0.0986 * (rho / margin) ** (-1 / 3)


@numba.njit(cache=True, fastmath=True)
def _bls(t, y, w, periods, dbin, kdur, cdur):
    """Box least squares with a fixed zero baseline (data are detrended).
    Durations longer than cdur * P^(1/3) days are skipped (physically implausible).
    Returns, per period: max log-likelihood gain, duration (bins), phase of mid-transit."""
    n = periods.size
    kmax = kdur.max()
    ll = np.zeros(n)
    kb = np.zeros(n, np.int64)
    ph = np.zeros(n)
    for i in range(n):
        P = periods[i]
        nb = int(P / dbin) + 1
        klim = cdur * P ** (1 / 3) * nb / P
        W = np.zeros(nb + kmax + 1)
        S = np.zeros(nb + kmax + 1)
        for j in range(t.size):
            x = t[j] / P
            b = int((x - np.floor(x)) * nb)
            if b >= nb:
                b = nb - 1
            W[b + 1] += w[j]
            S[b + 1] += w[j] * y[j]
        for b in range(kmax):
            W[nb + 1 + b] = W[1 + b]
            S[nb + 1 + b] = S[1 + b]
        for b in range(1, nb + kmax + 1):
            W[b] += W[b - 1]
            S[b] += S[b - 1]
        best = 0.0
        bk = 0
        bs = 0
        for kk in range(kdur.size):
            k = kdur[kk]
            if 3 * k > nb:          # duration must be < 1/3 of the orbit
                continue
            if kk > 0 and k > klim:
                continue
            for st in range(nb):
                sw = W[st + k] - W[st]
                if sw <= 0:
                    continue
                ss = S[st + k] - S[st]
                if ss < 0:
                    v = ss * ss / sw
                    if v > best:
                        best = v
                        bk = k
                        bs = st
        ll[i] = 0.5 * best
        kb[i] = bk
        ph[i] = (bs + 0.5 * bk) / nb
    return ll, kb, ph


KDUR = np.unique(np.maximum(2, np.round(DURATIONS / DBIN))).astype(np.int64)


def semicoherent(d, periods, cdur):
    """Sum of per-season BLS log-likelihoods on a common period grid."""
    total = np.zeros(periods.size)
    for s in np.unique(d["season"]):
        m = d["season"] == s
        ll, _, _ = _bls(d["t"][m] - d["t"][m].min(), d["y"][m], d["w"][m], periods, DBIN, KDUR, cdur)
        total += ll
    return total


def normalise(spec, periods, width=0.05):
    """Spectrum -> z-score against the local median / robust scatter in log-period windows."""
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


def top_peaks(z, periods, n=5, excl=0.01):
    """Indices of the n highest peaks, each at least `excl` (fractional) apart in period."""
    order = np.argsort(z)[::-1]
    picked = []
    for i in order:
        if all(abs(periods[i] / periods[j] - 1) > excl for j in picked):
            picked.append(i)
            if len(picked) == n:
                break
    return picked


def refine(d, P0, cdur, oversample=3.0, span=3.0):
    """Coherent BLS on all data in a narrow window around P0."""
    t0ref = d["t"].min()
    T = d["t"].max() - t0ref
    Ts = max(np.ptp(d["t"][d["season"] == s]) for s in np.unique(d["season"]))
    f0 = 1 / P0
    dfc = DMIN0 * f0 ** (2 / 3) / (Ts * OVERSAMPLE)     # coarse-grid spacing
    dff = DMIN0 * f0 ** (2 / 3) / (T * oversample)      # fine spacing for the full baseline
    f = f0 + np.arange(-span * dfc, span * dfc + dff, dff)
    periods = np.sort(1 / f)
    ll, kb, ph = _bls(d["t"] - t0ref, d["y"], d["w"], periods, DBIN, KDUR, cdur)
    j = np.argmax(ll)
    P = periods[j]
    nb = int(P / DBIN) + 1
    dur = kb[j] * P / nb
    tc = t0ref + ph[j] * P
    return dict(P=P, t0=tc, dur=dur, ll=ll[j])


# ----------------------------------------------------------------------------- vetting
def box_depth(y, w, m):
    sw = w[m].sum()
    if sw <= 0:
        return np.nan, np.nan
    return -(w[m] * y[m]).sum() / sw, sw ** -0.5


def sine_dchi2(t, y, w, P):
    """Chi-square improvement from a sinusoid at period P (weighted least squares)."""
    arg = 2 * np.pi * t / P
    A = np.column_stack([np.sin(arg), np.cos(arg)])
    Aw = A * w[:, None]
    c = np.linalg.solve(A.T @ Aw, Aw.T @ y)
    return float(c @ (Aw.T @ y))


def near_harmonic(P, prot, tol=0.02, nmax=5):
    """True if P is within tol of n*prot or prot/n (n = 1..nmax)."""
    if not np.isfinite(prot) or prot <= 0:
        return False
    for n in range(1, nmax + 1):
        if abs(P / (n * prot) - 1) < tol or abs(P * n / prot - 1) < tol:
            return True
    return False


def vet_stats(d, P, t0, dur, rho=np.nan, prot=np.nan):
    t, y, w = d["t"], d["y"], d["w"]
    x = (t - t0) / P
    epoch = np.round(x).astype(int)
    ph = (x - epoch) * P                       # days from nearest mid-transit
    intr = np.abs(ph) < dur / 2
    depth, err = box_depth(y, w, intr)
    out = dict(depth=depth, depth_err=err, snr=depth / err)
    # variability look-alikes: how much of the signal a sinusoid at P, 2P or P/2 explains
    box_dchi2 = (depth / err) ** 2
    out["sine_ratio"] = max(sine_dchi2(t, y, w, q) for q in (P, 2 * P, P / 2)) / box_dchi2
    out["rot_harmonic"] = near_harmonic(P, prot)
    # observed duration vs. a central transit for the catalogued stellar density
    r = rho if np.isfinite(rho) and rho > 0 else 1.0
    out["dur_ratio"] = dur / (0.0758 * P ** (1 / 3) * r ** (-1 / 3))
    # individual transits
    ep = np.unique(epoch[intr])
    single = []
    for e in ep:
        m = intr & (epoch == e)
        if m.sum() >= 2:
            dd, ee = box_depth(y, w, m)
            single.append(dd / ee)
    single = np.array(single)
    out["n_tr"] = int(single.size)
    out["max_single_frac"] = float(np.max(single ** 2) / np.sum(single ** 2)) if single.size and np.sum(single ** 2) > 0 else np.nan
    out["frac_neg_tr"] = float(np.mean(single < 0)) if single.size else np.nan
    # odd / even
    do, eo = box_depth(y, w, intr & (epoch % 2 == 0))
    de, ee = box_depth(y, w, intr & (epoch % 2 == 1))
    out["depth_odd"], out["depth_even"] = do, de
    out["oddeven_sig"] = abs(do - de) / np.hypot(eo, ee)
    # secondary eclipse at phase 0.5
    ph2 = ((x + 0.5) % 1 - 0.5) * P
    sd, se = box_depth(y, w, (np.abs(np.abs(ph2) - P / 2) < dur / 2))
    out["sec_depth"], out["sec_snr"] = sd, sd / se
    # per-season consistency
    seas = []
    for s in np.unique(d["season"]):
        m = intr & (d["season"] == s)
        if m.sum() >= 3:
            dd, ee = box_depth(y, w, m)
            seas.append((dd, ee))
    seas = np.array(seas)
    out["n_seasons"] = len(seas)
    if len(seas) > 1:
        chi2 = np.sum(((seas[:, 0] - depth) / seas[:, 1]) ** 2)
        out["season_chi2_dof"] = chi2 / (len(seas) - 1)
        out["season_min_snr"] = float(np.min(seas[:, 0] / seas[:, 1]))
    else:
        out["season_chi2_dof"], out["season_min_snr"] = np.nan, np.nan
    return out


def plot_candidate(d, P, t0, dur, title, path, spec=None, periods=None):
    """Diagnostic sheet: periodogram, full light curve, fold, odd/even, secondary, per-event depths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, y, w = d["t"], d["y"], d["w"]
    x = (t - t0) / P
    ep = np.round(x).astype(int)
    ph = (x - ep) * P
    intr = np.abs(ph) < dur / 2
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.28)
    if spec is not None:
        a = fig.add_subplot(gs[0, :2])
        a.plot(periods, spec, lw=0.4, c="k")
        a.axvline(P, c="r", alpha=0.3, lw=3)
        a.set_xscale("log"), a.set_xlabel("period (d)"), a.set_ylabel("summed log-likelihood")
    a = fig.add_subplot(gs[1, :2])
    a.plot(t, y * 1e3, ",", c="0.5")
    a.plot(t[intr], y[intr] * 1e3, ".", c="r", ms=2)
    a.set_xlabel("BTJD"), a.set_ylabel("rel. flux (ppt)")
    a.set_ylim(np.percentile(y, 0.05) * 1.3e3, np.percentile(y, 99.9) * 1.5e3)
    win = max(4 * dur, 0.3)
    near = np.abs(ph) < win

    def fold(ax, m, ttl, colour="k"):
        ax.plot(ph[m] * 24, y[m] * 1e3, ".", c="0.75", ms=1)
        bins = np.linspace(-win, win, 41)
        idx = np.digitize(ph[m], bins)
        bc = [(0.5 * (bins[i - 1] + bins[i]) * 24, np.median(y[m][idx == i]) * 1e3)
              for i in range(1, bins.size) if (idx == i).sum() > 3]
        if bc:
            bx, by = zip(*bc)
            ax.plot(bx, by, "o-", c=colour, ms=3)
        ax.axvspan(-dur * 12, dur * 12, color="r", alpha=0.08)
        ax.set_title(ttl, fontsize=9), ax.set_xlabel("hours from mid-transit")
        lo = np.percentile(y[near], 0.5) * 1.3e3
        ax.set_ylim(min(lo, -3), -lo * 0.6)

    fold(fig.add_subplot(gs[0, 2]), near, f"fold P={P:.5f} d")
    fold(fig.add_subplot(gs[1, 2]), near & (ep % 2 == 0), "even events", "b")
    ax = fig.add_subplot(gs[2, 2])
    fold(ax, near & (ep % 2 == 1), "odd events", "g")
    # secondary eclipse window: time from phase 0.5
    ph2 = (x % 1 - 0.5) * P
    a = fig.add_subplot(gs[2, 1])
    m2 = np.abs(ph2) < win
    a.plot(ph2[m2] * 24, y[m2] * 1e3, ".", c="0.75", ms=1)
    bins = np.linspace(-win, win, 41)
    idx = np.digitize(ph2[m2], bins)
    bc = [(0.5 * (bins[i - 1] + bins[i]) * 24, np.median(y[m2][idx == i]) * 1e3)
          for i in range(1, bins.size) if (idx == i).sum() > 3]
    if bc:
        bx, by = zip(*bc)
        a.plot(bx, by, "o-", c="m", ms=3)
    a.set_title("phase 0.5 (secondary eclipse?)", fontsize=9), a.set_xlabel("hours from phase 0.5")
    lo = np.percentile(y[near], 0.5) * 1.3e3
    a.set_ylim(min(lo, -3), -lo * 0.6)
    # per-event depth
    a = fig.add_subplot(gs[2, 0])
    for e in np.unique(ep[intr]):
        m = intr & (ep == e)
        if m.sum() >= 2:
            dd, ee = box_depth(y, w, m)
            a.errorbar(t[m].mean(), dd * 1e3, ee * 1e3, fmt="o", c="k", ms=3)
    a.axhline(0, c="0.5", lw=0.5)
    a.set_title("depth of each event", fontsize=9), a.set_xlabel("BTJD"), a.set_ylabel("ppt")
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def search_star(d, periods, rho=np.nan, prot=np.nan, n_peaks=5):
    """Full search on one prepared star. Returns list of peak dicts (best first)."""
    cdur = dur_coeff(rho)
    spec = semicoherent(d, periods, cdur)
    z = normalise(spec, periods)
    peaks = []
    for i in top_peaks(z, periods, n=n_peaks):
        r = refine(d, periods[i], cdur)
        r.update(P_sc=periods[i], z=z[i], ll_sc=spec[i], snr_sc=np.sqrt(2 * spec[i]))
        r["snr_coh"] = np.sqrt(2 * r["ll"])
        r.update(vet_stats(d, r["P"], r["t0"], r["dur"], rho, prot))
        peaks.append(r)
    return peaks, spec, z
