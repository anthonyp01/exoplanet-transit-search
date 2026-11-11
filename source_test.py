"""Head-to-head source test for two nearby stars (target vs. one neighbour).

usage: python source_test.py TARGET_TIC NEIGHBOUR_TIC P t0 dur sector [sector ...]
Per sector (cutouts cached in $HUNT_DATA/cutouts):
  1. difference image: chi-square of a PSF at the target vs. at the neighbour
  2. forced PSF photometry: transit depth in each star's separated light curve
Sectors whose difference image has no clear signal, or whose best-fit position is
far from both stars (glare from bright stars), are left out of the totals.
"""
import os
import sys
import warnings

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from wotan import flatten

import deblend_lc as dl
import pixel_check as pc
import tars_hunt as th

warnings.filterwarnings("ignore")


def cutout(tic, ra, dec, sec):
    path = f"{th.DATA_DIR}/cutouts/TIC{tic}_s{sec}.fits"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc.get_cutout(ra, dec, sec).writeto(path)
    return fits.open(path)


def main():
    from astroquery.mast import Catalogs
    tgt, alt = int(sys.argv[1]), int(sys.argv[2])
    P, t0, dur = map(float, sys.argv[3:6])
    sectors = [int(s) for s in sys.argv[6:]]
    me = Catalogs.query_criteria(catalog="Tic", ID=tgt).to_pandas().iloc[0]
    centre = SkyCoord(me.ra, me.dec, unit="deg")
    field = Catalogs.query_region(centre, radius=pc.SIZE * 21 * u.arcsec, catalog="TIC").to_pandas()
    field = field[field.Tmag < 18].reset_index(drop=True)
    ids = field.ID.astype(int).values
    it, ia = np.where(ids == tgt)[0][0], np.where(ids == alt)[0][0]
    rows = []
    for sec in sectors:
        try:
            h = cutout(tgt, me.ra, me.dec, sec)
        except Exception as e:
            print(f"sector {sec}: cutout failed ({e})")
            continue
        res = pc.difference_image(h, P, t0, dur)
        if res is None:
            continue
        dimg, derr, oot, used = res
        wcs = WCS(h[2].header)
        spx = np.array(wcs.all_world2pix(field.ra.values, field.dec.values, 0)).T
        n = dimg.shape[0]
        inside = (spx[:, 0] > -1) & (spx[:, 0] < n) & (spx[:, 1] > -1) & (spx[:, 1] < n)
        s = pc.psf_width(oot, spx[inside])
        chi_t = pc.fit(dimg, derr, pc.gauss(dimg.shape, *spx[it], s))[1]
        chi_a = pc.fit(dimg, derr, pc.gauss(dimg.shape, *spx[ia], s))[1]
        null = pc.fit(dimg, derr)[1]
        # free-position best fit, to spot sectors dominated by something else
        gx, gy = np.meshgrid(np.arange(0, n - 1 + 1e-9, 0.1), np.arange(0, n - 1 + 1e-9, 0.1))
        chi = np.array([pc.fit(dimg, derr, pc.gauss(dimg.shape, x, y, s))[1] for x, y in zip(gx.ravel(), gy.ravel())])
        j = np.argmin(chi)
        bra, bdec = wcs.all_pix2world([[gx.ravel()[j], gy.ravel()[j]]], 0)[0]
        off = SkyCoord(bra, bdec, unit="deg").separation(centre).arcsec
        # forced photometry depths for both stars
        t, fs, flux, _ = dl.forced_photometry(h, field)
        fids = fs.ID.astype(int).values
        depths = []
        for tic in (tgt, alt):
            fl = flux[np.where(fids == tic)[0][0]]
            flat = flatten(t, fl / np.median(fl), method="biweight", window_length=0.5,
                           break_tolerance=0.25, edge_cutoff=0.1)
            ok = np.isfinite(flat)
            ph = ((t[ok] - t0) / P + 0.5) % 1 - 0.5
            m = np.abs(ph * P) < dur / 2
            y = flat[ok] - 1
            depths.append((-np.mean(y[m]), th.mad_std(y) / np.sqrt(max(m.sum(), 1))))
        rows.append((sec, null - chi.min(), off, chi_t - chi_a, *depths[0], *depths[1]))
        r = rows[-1]
        print(f"sector {sec:>3}: signal delta-chi2 {r[1]:6.1f}, best fit {r[2]:4.0f}\" from target | "
              f"chi2(target) - chi2(neighbour) = {r[3]:+7.1f} | depth on target {100 * r[4]:+.2f}+/-{100 * r[5]:.2f}%, "
              f"on neighbour {100 * r[6]:+.2f}+/-{100 * r[7]:.2f}%")
    R = np.array(rows)
    sep = SkyCoord(field.ra[ia], field.dec[ia], unit="deg").separation(centre).arcsec
    good = (R[:, 1] > 9) & (R[:, 2] < sep + 15)
    print(f"\nclean sectors (clear signal, best fit within {sep + 15:.0f}\" of the target): {int(good.sum())} of {len(R)}")
    print(f"summed chi2(target) - chi2(neighbour) over clean sectors: {R[good, 3].sum():+.1f} "
          f"(positive favours the neighbour; |value| > 9 is 3 sigma)")
    print(f"  sectors favouring the neighbour: {int((R[good, 3] > 0).sum())}, favouring the target: {int((R[good, 3] < 0).sum())}")
    for k, name in ((4, f"TIC {tgt} (target)"), (6, f"TIC {alt} (neighbour)")):
        w = R[:, k + 1] ** -2
        print(f"forced-photometry depth, all sectors, {name}: {100 * np.sum(w * R[:, k]) / w.sum():.3f} "
              f"+/- {100 / np.sqrt(w.sum()):.3f}%")


if __name__ == "__main__":
    main()
