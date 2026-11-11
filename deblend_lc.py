"""Deblended light curves from TESS full-frame-image cutouts by forced PSF photometry.

usage: python deblend_lc.py CENTRE_TIC SOURCE_TIC P t0 dur sector [sector ...]
Every catalogue star in the cutout (T < 18) gets a Gaussian PSF at its fixed position; each
frame is fitted for all star fluxes plus a background at once, which separates the light of
stars one or two pixels apart. The SOURCE star's light curve is then folded at P and
checked for eclipse depth, a secondary eclipse, and odd/even differences; the CENTRE star
is checked for the same dip. Writes plots/deblend_TIC<source>.png.
"""
import sys
import warnings

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from wotan import flatten

import pixel_check as pc
import tars_hunt as th

warnings.filterwarnings("ignore")


def forced_photometry(h, field):
    d = h[1].data
    t = d["TIME"]
    f = d["FLUX"].astype(float)
    ok = np.isfinite(t) & (d["QUALITY"] == 0) & np.all(np.isfinite(f), axis=(1, 2))
    t, f = t[ok], f[ok]
    wcs = WCS(h[2].header)
    px = np.array(wcs.all_world2pix(field.ra.values, field.dec.values, 0)).T
    n = f.shape[1]
    inside = (px[:, 0] > -1.5) & (px[:, 0] < n + 0.5) & (px[:, 1] > -1.5) & (px[:, 1] < n + 0.5)
    fs, fpx = field[inside].reset_index(drop=True), px[inside]
    s = pc.psf_width(np.median(f, axis=0), fpx)
    X = np.column_stack([pc.gauss(f.shape[1:], x, y, s).ravel() for x, y in fpx] + [np.ones(n * n)])
    beta = np.linalg.pinv(X) @ f.reshape(len(t), -1).T          # (stars + 1) x frames
    return t, fs, beta[:-1], s


def box(t, y, P, tc_phase, dur, sig):
    ph = ((t - tc_phase) / P + 0.5) % 1 - 0.5
    m = np.abs(ph * P) < dur / 2
    if m.sum() < 2:
        return np.nan, np.nan, 0
    return -np.mean(y[m]), sig / np.sqrt(m.sum()), int(m.sum())


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astroquery.mast import Catalogs
    centre, source = int(sys.argv[1]), int(sys.argv[2])
    P, t0, dur = map(float, sys.argv[3:6])
    sectors = [int(s) for s in sys.argv[6:]]
    me = Catalogs.query_criteria(catalog="Tic", ID=centre).to_pandas().iloc[0]
    field = Catalogs.query_region(SkyCoord(me.ra, me.dec, unit="deg"), radius=pc.SIZE * 21 * u.arcsec,
                                  catalog="TIC").to_pandas()
    field = field[field.Tmag < 18].reset_index(drop=True)
    T, YS, YC, SEC = [], [], [], []
    for sec in sectors:
        try:
            h = pc.get_cutout(me.ra, me.dec, sec)
        except Exception as e:
            print(f"sector {sec}: cutout failed ({e})")
            continue
        t, fs, flux, s = forced_photometry(h, field)
        ids = fs.ID.astype(int).values
        if source not in ids or centre not in ids:
            continue
        out = []
        for tic in (source, centre):
            fl = flux[np.where(ids == tic)[0][0]]
            med = np.median(fl)
            flat = flatten(t, fl / med, method="biweight", window_length=0.5, break_tolerance=0.25, edge_cutoff=0.1)
            out.append((flat - 1, med))
        ok = np.isfinite(out[0][0]) & np.isfinite(out[1][0])
        T.append(t[ok]), YS.append(out[0][0][ok]), YC.append(out[1][0][ok]), SEC.append(np.full(ok.sum(), sec))
        dS = box(t[ok], out[0][0][ok], P, t0, dur, th.mad_std(out[0][0][ok]))
        dC = box(t[ok], out[1][0][ok], P, t0, dur, th.mad_std(out[1][0][ok]))
        print(f"sector {sec}: PSF sigma {s:.2f} px | source flux {out[0][1]:.0f} e/s, dip {dS[0]*100:.2f} +/- {dS[1]*100:.2f} % "
              f"| centre-star flux {out[1][1]:.0f} e/s, dip {dC[0]*100:.2f} +/- {dC[1]*100:.2f} %")
    t, ys, yc, sec = map(np.concatenate, (T, YS, YC, SEC))
    sig_s, sig_c = th.mad_std(ys), th.mad_std(yc)
    x = (t - t0) / P
    ep = np.round(x).astype(int)
    ph = (x - ep) * P
    intr = np.abs(ph) < dur / 2
    dp = box(t, ys, P, t0, dur, sig_s)
    dc = box(t, yc, P, t0, dur, sig_c)
    print(f"\nall sectors: SOURCE TIC {source} dip {dp[0]*100:.2f} +/- {dp[1]*100:.2f} %  |  "
          f"CENTRE TIC {centre} dip {dc[0]*100:.3f} +/- {dc[1]*100:.3f} %")
    # odd/even by epoch parity
    for name, m in (("even epochs", intr & (ep % 2 == 0)), ("odd epochs", intr & (ep % 2 == 1))):
        print(f"  {name}: {-np.mean(ys[m]) * 100:.2f} +/- {sig_s / np.sqrt(m.sum()) * 100:.2f} %")
    # secondary eclipse anywhere in phase (same duration), excluding the primary
    phases = np.arange(0.02, 0.98, 0.002)
    sec_d = []
    for p0 in phases:
        pp = ((x - p0) + 0.5) % 1 - 0.5
        m = np.abs(pp * P) < dur / 2
        sec_d.append((-np.mean(ys[m]), sig_s / np.sqrt(m.sum())) if m.sum() > 3 else (np.nan, np.nan))
    sec_d = np.array(sec_d)
    k = np.nanargmax(sec_d[:, 0] / sec_d[:, 1])
    print(f"  strongest other dip in phase: phase {phases[k]:.3f}, depth {sec_d[k, 0]*100:.2f} +/- {sec_d[k, 1]*100:.2f} % "
          f"({sec_d[k, 0] / sec_d[k, 1]:.1f} sigma); at phase 0.5: "
          f"{sec_d[np.argmin(np.abs(phases - 0.5)), 0]*100:.2f} +/- {sec_d[np.argmin(np.abs(phases - 0.5)), 1]*100:.2f} %")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    near = np.abs(ph) < 0.4
    for a, y, ttl in ((ax[0], ys, f"TIC {source} (the neighbour)"), (ax[1], yc, f"TIC {centre} (our original target)")):
        a.plot(ph[near] * 24, y[near] * 100, ".", c="0.7", ms=2)
        bins = np.linspace(-0.4, 0.4, 49)
        idx = np.digitize(ph[near], bins)
        bc = [(0.5 * (bins[i - 1] + bins[i]) * 24, np.median(y[near][idx == i]) * 100) for i in range(1, bins.size) if (idx == i).sum() > 3]
        a.plot(*zip(*bc), "o-", c="k", ms=3)
        a.set_title(ttl + f", folded at {P:.4f} d"), a.set_xlabel("hours from mid-eclipse"), a.set_ylabel("brightness change (%)")
    ax[2].plot(phases, sec_d[:, 0] / sec_d[:, 1], c="k", lw=0.8)
    ax[2].set_title(f"TIC {source}: dips at other orbital phases (sigma)"), ax[2].set_xlabel("orbital phase")
    fig.savefig(f"plots/deblend_TIC{source}.png", dpi=85, bbox_inches="tight")


if __name__ == "__main__":
    main()
