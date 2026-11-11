"""Pixel-level source check: where on the sky does a transit signal come from?

usage: python pixel_check.py TIC P t0 dur sector [sector ...]
For each sector, download a TESS full-frame-image cutout and build a difference image
(how much each pixel dims during the transits). A point-spread function is fitted at
every position on a common sky grid; chi-square maps from all sectors are summed, so the
combined map localises the source even when single sectors are noisy. Writes
plots/pixels_TIC<id>.png.
"""
import sys
import warnings

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

warnings.filterwarnings("ignore")
SIZE = 13            # cutout size (pixels)
GRID = np.arange(-100, 101, 4.0)   # sky grid offsets from the target (arcsec)


def get_cutout(ra, dec, sector):
    from astroquery.mast import Tesscut
    return Tesscut.get_cutouts(coordinates=SkyCoord(ra, dec, unit="deg"), size=SIZE, sector=sector)[0]


def difference_image(hdul, P, t0, dur, win=0.6):
    """Weighted mean over transits of (baseline - in-transit flux) per pixel, e-/s."""
    d = hdul[1].data
    t = d["TIME"]
    f = d["FLUX"].astype(float)
    ok = np.isfinite(t) & (d["QUALITY"] == 0) & np.all(np.isfinite(f), axis=(1, 2))
    t, f = t[ok], f[ok]
    shape = f.shape[1:]
    f2 = f.reshape(len(t), -1)
    num = np.zeros(f2.shape[1])
    den = np.zeros(f2.shape[1])
    n = np.round((t - t0) / P)
    used = 0
    for e in np.unique(n):
        tc = t0 + e * P
        m_in = np.abs(t - tc) < 0.4 * dur
        m_out = (np.abs(t - tc) > 0.5 * dur + 0.04) & (np.abs(t - tc) < win)
        if m_in.sum() < 2 or m_out.sum() < 12:
            continue
        X = np.vander(t[m_out] - tc, 3)                     # quadratic baseline per pixel
        coef, *_ = np.linalg.lstsq(X, f2[m_out], rcond=None)
        sig = (f2[m_out] - X @ coef).std(axis=0)
        delta = (np.vander(t[m_in] - tc, 3) @ coef - f2[m_in]).mean(axis=0)
        wgt = m_in.sum() / sig ** 2
        num += delta * wgt
        den += wgt
        used += 1
    if used == 0:
        return None
    return (num / den).reshape(shape), (den ** -0.5).reshape(shape), np.median(f, axis=0), used


def gauss(shape, x0, y0, s):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    g = np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / s ** 2)
    return g / g.sum()


def fit(img, err, model=None):
    """Weighted fit img = A*model + c (or just c); returns (A, chi2)."""
    w = err.ravel() ** -2
    cols = [np.ones(img.size)] if model is None else [model.ravel(), np.ones(img.size)]
    X = np.column_stack(cols)
    Xw = X * w[:, None]
    beta = np.linalg.solve(X.T @ Xw, Xw.T @ img.ravel())
    return (beta[0] if model is not None else 0.0), float(np.sum(w * (img.ravel() - X @ beta) ** 2))


def psf_width(oot, stars_px):
    """Common Gaussian width fitted to the out-of-transit image with all catalogue stars."""
    best = (np.inf, 1.0)
    err = np.sqrt(np.abs(oot) + 25)
    for s in np.arange(0.5, 2.01, 0.05):
        X = np.column_stack([gauss(oot.shape, x, y, s).ravel() for x, y in stars_px] + [np.ones(oot.size)])
        beta, *_ = np.linalg.lstsq(X / err.ravel()[:, None], oot.ravel() / err.ravel(), rcond=None)
        chi2 = np.sum(((oot.ravel() - X @ beta) / err.ravel()) ** 2)
        if chi2 < best[0]:
            best = (chi2, s)
    return best[1]


def main():
    from astroquery.mast import Catalogs
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tic = int(sys.argv[1])
    P, t0, dur = map(float, sys.argv[2:5])
    sectors = [int(s) for s in sys.argv[5:]]
    me = Catalogs.query_criteria(catalog="Tic", ID=tic).to_pandas().iloc[0]
    centre = SkyCoord(me.ra, me.dec, unit="deg")
    field = Catalogs.query_region(centre, radius=SIZE * 21 * u.arcsec, catalog="TIC").to_pandas()
    field = field[field.Tmag < me.Tmag + 4].reset_index(drop=True)
    # sky grid (offsets east / north of the target)
    gx, gy = np.meshgrid(GRID, GRID)
    cosd = np.cos(np.radians(me.dec))
    g_ra = me.ra + gx.ravel() / 3600 / cosd
    g_dec = me.dec + gy.ravel() / 3600
    s_dx = (field.ra - me.ra) * 3600 * cosd
    s_dy = (field.dec - me.dec) * 3600
    total = np.zeros(gx.size)
    star_chi = np.zeros(len(field))
    n_good = 0
    for sec in sectors:
        try:
            h = get_cutout(me.ra, me.dec, sec)
        except Exception as e:
            print(f"sector {sec}: cutout failed ({e})")
            continue
        res = difference_image(h, P, t0, dur)
        if res is None:
            print(f"sector {sec}: no usable transits")
            continue
        dimg, derr, oot, used = res
        wcs = WCS(h[2].header)
        spx = np.array(wcs.all_world2pix(field.ra.values, field.dec.values, 0)).T
        inside = (spx[:, 0] > -1) & (spx[:, 0] < SIZE) & (spx[:, 1] > -1) & (spx[:, 1] < SIZE)
        s = psf_width(oot, spx[inside])
        gpx = np.array(wcs.all_world2pix(g_ra, g_dec, 0)).T
        chi = np.array([fit(dimg, derr, gauss(dimg.shape, x, y, s))[1] for x, y in gpx])
        schi = np.array([fit(dimg, derr, gauss(dimg.shape, x, y, s))[1] for x, y in spx])
        null = fit(dimg, derr)[1]
        signif = null - chi.min()
        j = np.argmin(chi)
        tgt = schi[field.ID.astype(int).values == tic][0]
        print(f"sector {sec}: {used} transit(s), PSF sigma {s:.2f} px, signal in image: delta-chi2 {signif:6.1f} | "
              f"best position {np.hypot(gx.ravel()[j], gy.ravel()[j]):3.0f}\" from target | "
              f"target is worse than best by {tgt - chi.min():6.1f}")
        if signif < 9:                      # no clear (3 sigma) dimming anywhere: skip
            continue
        n_good += 1
        total += chi - chi.min()
        star_chi += schi - chi.min()
    if n_good == 0:
        print("no sector showed a clear signal in the images")
        return
    j = np.argmin(total)
    print(f"\ncombined over {n_good} sectors: best position {gx.ravel()[j]:+.0f}\" E, {gy.ravel()[j]:+.0f}\" N "
          f"of the target ({np.hypot(gx.ravel()[j], gy.ravel()[j]):.0f}\")")
    print("stars ranked by summed chi2 relative to the best position (lower = more likely the source; "
          "a difference > 9 is a 3-sigma rejection):")
    order = np.argsort(star_chi)
    for i in order[:8]:
        r = field.iloc[i]
        print(f"  TIC {int(r.ID):>11}  T={r.Tmag:5.2f}  {r.dstArcSec:5.1f}\"  delta-chi2 {star_chi[i] - total.min():7.1f}")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    im = ax.imshow((total - total.min()).reshape(gx.shape), origin="lower", cmap="magma_r",
                   extent=[GRID[0] - 2, GRID[-1] + 2, GRID[0] - 2, GRID[-1] + 2], vmax=50)
    ax.contour(gx, gy, (total - total.min()).reshape(gx.shape), levels=[2.3, 6.2, 11.8], colors="c")
    near = (np.abs(s_dx) < 100) & (np.abs(s_dy) < 100)
    ax.plot(s_dx[near], s_dy[near], "k+", ms=10)
    for i in np.where(near)[0]:
        ax.annotate(f"T={field.Tmag[i]:.1f}", (s_dx[i], s_dy[i]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.plot(0, 0, "bx", ms=14, mew=2, label=f"target TIC {tic}")
    ax.set_xlabel("arcsec east"), ax.set_ylabel("arcsec north"), ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"Where the dimming comes from ({n_good} sectors)\ncontours: 1, 2, 3 sigma", fontsize=10)
    fig.colorbar(im, label="delta chi-square")
    fig.savefig(f"plots/pixels_TIC{tic}.png", dpi=90, bbox_inches="tight")


if __name__ == "__main__":
    main()
