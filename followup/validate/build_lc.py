"""Build detrended, phase-folded, binned light curves of TIC 233212125 from TARS and QLP."""
import os, glob, numpy as np
from astropy.io import fits
OUT = os.path.dirname(os.path.abspath(__file__))
P, TC = 10.046776, 3343.7340
T14 = 1.9/24
HW = 0.30          # half-window around each transit [d]
MASK = 0.065       # in-transit mask half-width [d] (~1.64 x T14/2)

def mad(x):
    return 1.4826*np.nanmedian(np.abs(x - np.nanmedian(x)))

def load_tars():
    out = []
    for f in sorted(glob.glob(os.path.join(OUT, "data/tars/*_lc.fits"))):
        with fits.open(f) as h:
            sec = h[0].header["SECTOR"]; exp = h[0].header.get("EXPTIME", np.nan)
            t = np.asarray(h[1].data["TIME"], float); y = np.asarray(h[1].data["FLUX"], float)
        m = np.isfinite(t) & np.isfinite(y)
        cad = np.nanmedian(np.diff(t[m]))*1440
        out.append((sec, t[m], y[m]/np.nanmedian(y[m]), cad))
    return out

def load_qlp():
    out = []
    for f in sorted(glob.glob(os.path.join(OUT, "data/qlp/*.fits"))):
        with fits.open(f) as h:
            sec = h[0].header["SECTOR"]
            d = h[1].data
            t = np.asarray(d["TIME"], float); q = np.asarray(d["QUALITY"])
            # SAP flux detrended locally ourselves (avoid KSP spline shaping the transit)
            y = np.asarray(d["SAP_FLUX"], float)
        m = np.isfinite(t) & np.isfinite(y) & (q == 0)
        cad = np.nanmedian(np.diff(t[m]))*1440
        out.append((sec, t[m], y[m]/np.nanmedian(y[m]), cad))
    return out

def detrend(sectors, order=2, label=""):
    rows = []
    info = []
    for sec, t, y, cad in sectors:
        n0 = int(np.ceil((t.min() - HW - TC)/P)); n1 = int(np.floor((t.max() + HW - TC)/P))
        for n in range(n0, n1+1):
            tc = TC + n*P
            w = np.abs(t - tc) < HW
            if w.sum() < 10: continue
            tt, yy = t[w] - tc, y[w]
            oot = np.abs(tt) > MASK
            intr = np.abs(tt) < T14/2
            npc = HW*2*1440/cad
            # coverage requirements: both sides of the transit and in-transit
            left = (tt < -MASK).sum(); right = (tt > MASK).sum()
            need = 0.25*(HW - MASK)*1440/cad
            if left < need or right < need or intr.sum() < 0.5*T14*1440/cad:
                continue
            keep = oot.copy()
            for it in range(5):
                c = np.polyfit(tt[keep], yy[keep], order)
                r = yy - np.polyval(c, tt)
                s = mad(r[keep])
                new = oot & (np.abs(r) < 4*s)
                if new.sum() == keep.sum(): break
                keep = new
            trend = np.polyval(c, tt)
            yd = yy/trend
            # remove >5 sigma outliers everywhere (in transit too, generous)
            s = mad(yd[oot] - 1)
            good = np.abs(yd - 1) < 6*s
            for a, b in zip(tt[good], yd[good]):
                rows.append((sec, n, cad, a, b, s))
            info.append((sec, n, cad, s, np.mean(1 - yd[intr & good])))
    return np.array(rows), info

def binlc(dt, y, width, lo=-HW, hi=HW):
    edges = np.arange(lo, hi + 1e-9, width)
    c, f, e, nn = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (dt >= a) & (dt < b)
        if m.sum() < 3: continue
        c.append(np.mean(dt[m])); f.append(np.mean(y[m]))
        e.append(np.std(y[m], ddof=1)/np.sqrt(m.sum())); nn.append(m.sum())
    return np.array(c), np.array(f), np.array(e), np.array(nn)

if __name__ == "__main__":
    tars = load_tars(); qlp = load_qlp()
    print("TARS sectors:", [(s, round(c, 1)) for s, _, _, c in tars])
    print("QLP sectors:", [(s, round(c, 1)) for s, _, _, c in qlp])
    for name, secs in [("tars", tars), ("qlp", qlp)]:
        rows, info = detrend(secs, label=name)
        np.save(os.path.join(OUT, f"detrended_{name}.npy"), rows)
        info = np.array(info)
        print(f"{name}: {len(info)} transits kept, {len(rows)} points")
        for cadlo, cadhi, lab in [(0, 4, "200s"), (4, 15, "10min"), (15, 40, "30min"), (0, 15, "le10min"), (0, 40, "all")]:
            m = (rows[:, 2] > cadlo) & (rows[:, 2] <= cadhi)
            if m.sum() == 0: continue
            dt, y = rows[m, 3], rows[m, 4]
            intr = np.abs(dt) < 0.5*T14*0.8   # central 80% of transit
            oot = np.abs(dt) > MASK
            d = np.mean(1 - y[intr]) - np.mean(1 - y[oot])
            ed = np.sqrt(np.var(y[intr])/intr.sum() + np.var(y[oot])/oot.sum())
            ntr = len(np.unique(rows[m, 1]))
            print(f"  {lab:8s} ntr={ntr:3d} npts={m.sum():6d}  box depth (central 80%) = {1e3*d:.2f} +/- {1e3*ed:.2f} ppt")
