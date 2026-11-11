"""Part B audit of pixel_check.py / deblend_lc.py (imported read-only):
 (a) WCS/array orientation on a REAL TESScut cutout (bright T~13 pair 78-81" from the target);
 (b) synthetic cutouts built on the real S58 WCS and time stamps, with the transit injected either on the
     target or on the 34.7" neighbour TIC 233212124 -> does difference_image + PSF grid fit put it on the right star,
     and does forced_photometry assign the dip to the right star?"""
import os, sys
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["NUMBA_CACHE_DIR"] = os.path.join(HERE, "numba_cache")
PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJ)
import pixel_check as pc
import deblend_lc as dl
import batman
field = pd.read_csv(os.path.join(HERE, "tic_field.csv"))
me = field[field.ID == 233212125].iloc[0]
TGT, NB = 233212125, 233212124
P, T0, DUR = 10.046815, 3343.73428, 0.079
for sec in (58, 60):
    h = fits.open(os.path.join(HERE, "data", "cutouts", f"cut_s{sec}.fits"))
    wcs = WCS(h[2].header)
    f = h[1].data["FLUX"]; q = h[1].data["QUALITY"]
    med = np.nanmedian(f[q == 0], axis=0)
    print(f"\n=== S{sec}: cutout {med.shape}, camera {h[0].header.get('CAMERA')} ccd {h[0].header.get('CCD')}")
    for tic in (TGT, NB, 233212122, 233212121):
        r = field[field.ID == tic].iloc[0]
        x, y = wcs.all_world2pix(r.ra, r.dec, 0)
        xi, yi = int(round(float(x))), int(round(float(y)))
        print(f"  TIC {tic} T={r.Tmag:.2f}: WCS -> col {float(x):.2f}, row {float(y):.2f}; median image at [row {yi}, col {xi}] = "
              f"{med[yi, xi] if 0 <= yi < med.shape[0] and 0 <= xi < med.shape[1] else np.nan:.0f} e/s; swapped [row {xi}, col {yi}] = "
              f"{med[xi, yi] if 0 <= yi < med.shape[1] and 0 <= xi < med.shape[0] else np.nan:.0f} e/s")
    # flux-weighted centroid of the background-subtracted image near the bright pair's WCS position
    pair = field[field.ID.isin([233212122, 233212121])]
    px = np.array(wcs.all_world2pix(pair.ra.values, pair.dec.values, 0)).T
    wx = np.average(px[:, 0], weights=10 ** (-0.4 * pair.Tmag.values)); wy = np.average(px[:, 1], weights=10 ** (-0.4 * pair.Tmag.values))
    b = med - np.nanmedian(med)
    yy, xx = np.mgrid[:med.shape[0], :med.shape[1]]
    m = (np.hypot(xx - wx, yy - wy) < 2.0) & (b > 0)
    cx, cy = np.sum(b[m] * xx[m]) / b[m].sum(), np.sum(b[m] * yy[m]) / b[m].sum()
    print(f"  T~13 pair: WCS (flux-weighted) col {wx:.2f}, row {wy:.2f}; image centroid within 2 px: col {cx:.2f}, row {cy:.2f} (edge-truncated)")
# ---- synthetic tests on the S58 geometry
h = fits.open(os.path.join(HERE, "data", "cutouts", "cut_s58.fits"))
wcs = WCS(h[2].header)
t = np.array(h[1].data["TIME"], float); q = np.array(h[1].data["QUALITY"])
shape = h[1].data["FLUX"].shape[1:]
fld = field[field.Tmag < 18].reset_index(drop=True)
spx = np.array(wcs.all_world2pix(fld.ra.values, fld.dec.values, 0)).T
flux0 = 15000 * 10 ** (-0.4 * (fld.Tmag.values - 10))
sig_psf = 0.85
psfs = np.array([pc.gauss(shape, x, y, sig_psf) * (lambda g: 1.0)(0) for x, y in spx])
# un-normalised Gaussians so stars near/outside the edge lose flux physically
yy, xx = np.mgrid[:shape[0], :shape[1]]
psfs = np.array([np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sig_psf ** 2) / (2 * np.pi * sig_psf ** 2) for x, y in spx])
p = batman.TransitParams()
p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w, p.u, p.limb_dark = T0, P, 0.1, 38.0, np.degrees(np.arccos(0.6 / 38)), 0., 90., [0.2, 0.4], "quadratic"
lc = batman.TransitModel(p, t).light_curve(p)
def synth(src, depth_on_src, seed=0):
    rng = np.random.default_rng(seed)
    fl = np.empty((t.size,) + shape)
    amp = np.tile(flux0, (t.size, 1))
    j = np.where(fld.ID.values == src)[0][0]
    amp[:, j] *= 1 - (1 - lc) * depth_on_src / (1 - lc.min())
    img = np.einsum("ts,syx->tyx", amp, psfs) + 60.0
    noise = np.sqrt(img * 158.4 + 10 ** 2) / 158.4
    return img + noise * rng.standard_normal(img.shape)
def hdu_with(flux):
    cols = fits.ColDefs([fits.Column(name="TIME", format="D", array=t), fits.Column(name="QUALITY", format="J", array=q),
                         fits.Column(name="FLUX", format=f"{shape[0]*shape[1]}E", dim=f"({shape[1]},{shape[0]})", array=flux.astype(np.float32))])
    return fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols), fits.ImageHDU(header=h[2].header, data=h[2].data)])
cosd = np.cos(np.radians(me.dec))
gx, gy = np.meshgrid(pc.GRID, pc.GRID)
g_ra = me.ra + gx.ravel() / 3600 / cosd; g_dec = me.dec + gy.ravel() / 3600
gpx = np.array(wcs.all_world2pix(g_ra, g_dec, 0)).T
nbrow = field[field.ID == NB].iloc[0]
blend_frac_t = None
for src, dsrc in ((TGT, 0.009), (NB, 0.009 * (1 + 10 ** (-0.4 * (me.Tmag - nbrow.Tmag))))):
    for seed in (0, 1):
        hh = hdu_with(synth(src, dsrc, seed))
        dimg, derr, oot, used = pc.difference_image(hh, P, T0, DUR)
        inside = (spx[:, 0] > -1) & (spx[:, 0] < shape[1]) & (spx[:, 1] > -1) & (spx[:, 1] < shape[0])
        s = pc.psf_width(oot, spx[inside])
        chi = np.array([pc.fit(dimg, derr, pc.gauss(dimg.shape, x, y, s))[1] for x, y in gpx])
        j = np.argmin(chi)
        ct = pc.fit(dimg, derr, pc.gauss(dimg.shape, *spx[fld.ID.values == TGT][0], s))[1]
        cn = pc.fit(dimg, derr, pc.gauss(dimg.shape, *spx[fld.ID.values == NB][0], s))[1]
        null = pc.fit(dimg, derr)[1]
        # forced photometry
        tt, fs, fl, s2 = dl.forced_photometry(hh, fld)
        ids = fs.ID.astype(int).values
        dd = {}
        for tic in (TGT, NB):
            y = fl[np.where(ids == tic)[0][0]]; y = y / np.median(y) - 1
            dd[tic] = dl.box(tt, y, P, T0, DUR * 0.8, 1.4826 * np.median(np.abs(y - np.median(y))))
        print(f"synthetic, dip injected on TIC {src} (depth on that star {dsrc*1e3:.1f} ppt), seed {seed}: {used} transits; PSF sigma fit {s:.2f} (true {sig_psf}); "
              f"signal dchi2 {null - chi.min():.0f}; best grid pos ({gx.ravel()[j]:+.0f}\",{gy.ravel()[j]:+.0f}\") "
              f"= {np.hypot(gx.ravel()[j], gy.ravel()[j]):.0f}\" from target (neighbour at {nbrow.dstArcSec:.1f}\"); chi2(target)-chi2(neighbour) = {ct - cn:+.1f}; "
              f"forced-phot dip: target {dd[TGT][0]*1e3:.2f}+/-{dd[TGT][1]*1e3:.2f}, neighbour {dd[NB][0]*1e3:.2f}+/-{dd[NB][1]*1e3:.2f} ppt", flush=True)
