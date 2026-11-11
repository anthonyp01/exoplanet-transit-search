"""Characterise the eclipsing binary TIC 233087647 from deblended TESS full-frame images.

usage: python eb_characterize.py sector [sector ...]
Measures each eclipse's mid-time, fits a linear ephemeris, estimates depth and duration,
searches every orbital phase for a second (secondary) eclipse, and predicts upcoming
eclipses in UTC. Cutouts are cached in $HUNT_DATA/cutouts.
"""
import os
import sys
import warnings

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord, EarthLocation
from astropy.io import fits
from astropy.time import Time
from wotan import flatten

import deblend_lc as dl
import pixel_check as pc
import tars_hunt as th

warnings.filterwarnings("ignore")
CENTRE, SOURCE = 233087646, 233087647
P0, T00, DUR0 = 31.049389040370823, 1700.514464152026, 0.0833


def cutout(ra, dec, sec):
    path = f"{th.DATA_DIR}/cutouts/TIC{CENTRE}_s{sec}.fits"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc.get_cutout(ra, dec, sec).writeto(path)
    return fits.open(path)


def main():
    from astroquery.mast import Catalogs
    sectors = [int(s) for s in sys.argv[1:]]
    me = Catalogs.query_criteria(catalog="Tic", ID=CENTRE).to_pandas().iloc[0]
    src = Catalogs.query_criteria(catalog="Tic", ID=SOURCE).to_pandas().iloc[0]
    field = Catalogs.query_region(SkyCoord(me.ra, me.dec, unit="deg"), radius=pc.SIZE * 21 * u.arcsec,
                                  catalog="TIC").to_pandas()
    field = field[field.Tmag < 18].reset_index(drop=True)
    f_expected = 15000 * 10 ** (-0.4 * (src.Tmag - 10))      # TESS zero point ~15000 e/s at T = 10
    T, Y, DF, SEC = [], [], [], []
    for sec in sectors:
        try:
            h = cutout(me.ra, me.dec, sec)
        except Exception as e:
            print(f"sector {sec}: cutout failed ({e})")
            continue
        t, fs, flux, s = dl.forced_photometry(h, field)
        ids = fs.ID.astype(int).values
        if SOURCE not in ids:
            continue
        fl = flux[np.where(ids == SOURCE)[0][0]]
        trend = flatten(t, fl, method="biweight", window_length=0.5, break_tolerance=0.25,
                        edge_cutoff=0.1, return_trend=True)[1]
        ok = np.isfinite(trend)
        T.append(t[ok]), Y.append(fl[ok] / trend[ok] - 1), DF.append(fl[ok] - trend[ok])
        SEC.append(np.full(ok.sum(), sec))
    t, y, df, sec = map(np.concatenate, (T, Y, DF, SEC))
    # --- eclipse template from all data
    x = (t - T00) / P0
    n = np.round(x).astype(int)
    tau = (x - n) * P0 * 24                               # hours from predicted mid-eclipse
    edges = np.arange(-4, 4.001, 1 / 12)                  # 5-minute bins
    mid = 0.5 * (edges[1:] + edges[:-1])
    idx = np.digitize(tau, edges) - 1
    tmpl = np.array([np.median(df[idx == i]) if (idx == i).sum() > 5 else 0.0 for i in range(mid.size)])
    # --- individual eclipse times (template shift + free scale)
    times = []
    for e in np.unique(n):
        m = (n == e) & (np.abs(tau) < 4)
        if (np.abs(tau[m]) < 1.5).sum() < 6:
            continue
        sig = th.mad_std(df[m & (np.abs(tau) > 2.5)]) if (m & (np.abs(tau) > 2.5)).sum() > 10 else th.mad_std(df[m])
        best = []
        for sh in np.arange(-1.5, 1.5001, 1 / 60):
            model = np.interp(tau[m] - sh, mid, tmpl)
            a = np.sum(model * df[m]) / np.sum(model ** 2)
            best.append((np.sum((df[m] - a * model) ** 2) / sig ** 2, sh))
        best = np.array(best)
        k = np.argmin(best[:, 0])
        good = best[:, 0] < best[k, 0] + 1
        err = max(0.5 * np.ptp(best[good, 1]), 1 / 60)    # hours
        times.append((e, T00 + e * P0 + best[k, 1] / 24, err / 24, int(sec[m][0])))
    times = np.array(times)
    # --- linear ephemeris, reference epoch near the middle
    e, tm, te = times[:, 0], times[:, 1], times[:, 2]
    eref = np.round(np.average(e, weights=te ** -2))
    A = np.column_stack([np.ones(e.size), e - eref])
    W = te ** -2
    cov = np.linalg.inv(A.T @ (A * W[:, None]))
    beta = cov @ (A.T @ (W * tm))
    resid = tm - A @ beta
    chi2r = np.sum(W * resid ** 2) / (e.size - 2)
    cov *= max(chi2r, 1)
    Tref, P = beta
    sT, sP = np.sqrt(np.diag(cov))
    print(f"{e.size} eclipses timed over {int(np.ptp(e))} orbits; timing scatter {np.std(resid) * 1440:.1f} min "
          f"(reduced chi2 {chi2r:.2f})")
    print(f"ephemeris: mid-eclipse BJD_TDB = {Tref + 2457000:.5f} +/- {sT * 1440:.1f} min  +  E x "
          f"{P:.6f} +/- {sP * 86400:.1f} s")
    # --- depth and duration from the template (absolute flux drop vs. the expected star flux)
    drop_min = -tmpl.min()
    below = mid[tmpl < -0.1 * drop_min]
    print(f"deepest point: flux drop {drop_min:.1f} e/s = {100 * drop_min / f_expected:.0f}% of the star's "
          f"expected {f_expected:.0f} e/s; eclipse lasts ~{np.ptp(below) + 1 / 12:.1f} h (to 10% of depth)")
    shape_flat = np.mean(tmpl[np.abs(mid) < 0.4]) / tmpl.min()
    print(f"shape: mean depth in the central 50 min is {100 * shape_flat:.0f}% of the minimum "
          f"(a flat-bottomed total eclipse would be ~100%, a sharp V much less)")
    # --- any second eclipse? scan all phases with several durations on the relative light curve
    sig = th.mad_std(y)
    ph = ((t - Tref) / P) % 1
    print("second-eclipse search (depth in % of the star's light, anywhere outside the main eclipse):")
    for dh in (1, 2, 4, 6, 8):
        best = (0, 0, 0)
        for p0 in np.arange(0.01, 0.99, 0.0005):
            m = np.abs(((ph - p0 + 0.5) % 1 - 0.5) * P * 24) < dh / 2
            if m.sum() > 5:
                dd, ee = -np.mean(y[m]), sig / np.sqrt(m.sum())
                if dd / ee > best[0]:
                    best = (dd / ee, p0, dd)
        m5 = np.abs(((ph - 0.5 + 0.5) % 1 - 0.5) * P * 24) < dh / 2
        print(f"  {dh} h long: strongest dip {100 * best[2]:.2f}% ({best[0]:.1f} sigma, phase {best[1]:.3f}); "
              f"at phase 0.5: {-100 * np.mean(y[m5]):.2f} +/- {100 * sig / np.sqrt(m5.sum()):.2f}%")
    # --- upcoming eclipses (UTC, geocentric)
    star = SkyCoord(src.ra * u.deg, src.dec * u.deg)
    now = Time("2026-09-26T12:00:00", scale="utc")
    e0 = int(np.ceil((now.tdb.jd - 2457000 - Tref) / P))
    print("next eclipses (mid-time, UTC; +/- is the 1-sigma prediction uncertainty):")
    geo = EarthLocation.from_geocentric(0, 0, 0, unit=u.m)
    for k in range(e0, e0 + 6):
        bjd = Time(Tref + k * P + 2457000, format="jd", scale="tdb")
        ltt = bjd.light_travel_time(star, kind="barycentric", location=geo)
        utc = (bjd - ltt).utc
        unc = np.sqrt(sT ** 2 + (k * sP) ** 2 + 2 * k * cov[0, 1]) * 1440
        print(f"  {utc.strftime('%Y-%m-%d %H:%M')} UTC  +/- {unc:.0f} min")


if __name__ == "__main__":
    main()
