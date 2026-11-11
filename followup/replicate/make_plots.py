import os, sys, json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_other import load_qlp
from fitlib import redetrend, Model, transit_mask
OUT = os.path.dirname(os.path.abspath(__file__))
F = json.load(open(os.path.join(OUT, "fit_tars.json")))["free"]
P0, T0 = F["P"], F["t0"]
fig, ax = plt.subplots(2, 3, figsize=(17, 9))
for a, tag, ttl in ((ax[0, 0], "tars", "TARS (own spline detrend), blind astropy BLS"), (ax[0, 1], "qlpksp", "QLP KSPSAP/DET_FLUX, blind astropy BLS")):
    z = np.load(os.path.join(OUT, f"bls_{tag}.npz")); zs = np.load(os.path.join(OUT, f"bls_{tag}_z.npy"))
    a.plot(z["periods"], zs, lw=0.3, c="k"); a.set_xscale("log"); a.axvline(10.0468, c="r", alpha=0.3, lw=4)
    a.set_xlabel("period (d)"); a.set_ylabel("BLS power, local z-score"); a.set_title(ttl, fontsize=10)
def fold(a, t, y, e, ttl, col="k"):
    ph = (((t - T0) / P0 + 0.5) % 1 - 0.5) * P0 * 24
    m = np.abs(ph) < 8
    a.plot(ph[m], y[m] * 1e3, ",", c="0.75")
    bins = np.arange(-8, 8.01, 0.4); idx = np.digitize(ph[m], bins)
    w = e[m] ** -2
    bx = [0.5 * (bins[i - 1] + bins[i]) for i in range(1, bins.size) if (idx == i).sum() > 3]
    by = [np.sum(w[idx == i] * y[m][idx == i]) / np.sum(w[idx == i]) * 1e3 for i in range(1, bins.size) if (idx == i).sum() > 3]
    be = [np.sum(w[idx == i]) ** -0.5 * 1e3 for i in range(1, bins.size) if (idx == i).sum() > 3]
    a.errorbar(bx, by, be, fmt="o", c=col, ms=3)
    tm = np.linspace(-8, 8, 800) / 24 + T0
    mdl = Model(tm, np.full(tm.size, 120.0))(T0, P0, F["rp"], F["a"], F["b"])
    a.plot((tm - T0) * 24, mdl * 1e3, c="r", lw=1)
    a.set_ylim(-16, 8); a.axhline(0, c="0.5", lw=0.5); a.set_xlabel("hours from mid-transit"); a.set_ylabel("ppt"); a.set_title(ttl, fontsize=10)
z = np.load(os.path.join(OUT, "tars_masked_detrended.npz"))
fold(ax[0, 2], z["t"], z["y"], z["e"], f"TARS 40 sectors, fold on own fit P={P0:.6f}\nred: own batman fit (depth {8.95:.1f} ppt)")
q = []
for sec, t, f, cad, tall, qq in load_qlp("KSPSAP_FLUX"):
    q.append((sec, t, f, float(np.round(np.median(np.diff(t)) * 86400 / 100) * 100)))
t, y, e, s, ex = redetrend(q, P0, T0)
fold(ax[1, 0], t, y, e, "QLP KSPSAP/DET_FLUX 28 sectors (own re-detrend), TARS model overplotted", "b")
tas = []
for fn in sorted(glob.glob(OUT + "/data/lk/TASOC/**/*_cbv-lc.fits", recursive=True)):
    h = fits.open(fn); d = h[1].data
    ok = np.isfinite(d["TIME"]) & np.isfinite(d["FLUX_CORR"]) & (d["QUALITY"] == 0)
    tas.append((h[0].header["SECTOR"], np.array(d["TIME"][ok], float), 1 + np.array(d["FLUX_CORR"][ok], float) * 1e-6, 1800.0))
t, y, e, s, ex = redetrend(tas, P0, T0)
fold(ax[1, 1], t, y, e, "TASOC cbv FLUX_CORR, S14+S15+S26 (independent pipeline)", "g")
dep = json.load(open(os.path.join(OUT, "persector_depths.json")))
secs = [r[0] for r in dep]
for k, (lab, c) in enumerate((("TARS", "k"), ("QLP", "b"), ("TASOC ens raw", "g"))):
    xs = [r[0] + 0.25 * k for r in dep if r[k + 1]]; ys = [r[k + 1][0] * 1e3 for r in dep if r[k + 1]]; es = [r[k + 1][1] * 1e3 for r in dep if r[k + 1]]
    if k < 2: ax[1, 2].errorbar(xs, ys, es, fmt="o", c=c, ms=3, label=lab)
ax[1, 2].axhline(8.97, c="k", lw=0.5); ax[1, 2].axhline(0, c="0.5", lw=0.5); ax[1, 2].legend(fontsize=8)
ax[1, 2].set_xlabel("sector"); ax[1, 2].set_ylabel("depth (ppt), shape fixed"); ax[1, 2].set_title("per-sector depth (TARS chi2/dof 45/39)", fontsize=10)
fig.suptitle("TIC 233212125: independent replication (own download, detrending, BLS, fit)", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "replication_summary.png"), dpi=85)
print("saved")
