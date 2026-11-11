import warnings; warnings.filterwarnings("ignore")
import glob, numpy as np, pandas as pd
from astropy.io import fits
from astropy.timeseries import LombScargle
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
P, T0, W = 10.046776, 3343.7340, 2.0/24
rows = []; allt = []; allf = []; secs = []
fmin, fmax = 1/13.0, 1/0.08
freq = np.linspace(fmin, fmax, 60000)
stack = np.zeros_like(freq); nst = 0
fig, axes = plt.subplots(8, 5, figsize=(22, 20)); axes = axes.ravel()
for i, fn in enumerate(sorted(glob.glob(OUT+"tars/*.fits"))):
    h = fits.open(fn); hd0 = h[0].header; hd1 = h[1].header; d = h[1].data
    t = np.array(d["TIME"], float); f = np.array(d["FLUX"], float)
    ok = np.isfinite(t) & np.isfinite(f)
    ph = ((t - T0 + 0.5*P) % P) - 0.5*P
    ok &= np.abs(ph) > W
    t, f = t[ok], f[ok]
    f = f/np.nanmedian(f) - 1
    # sigma clip 5 MAD
    mad = 1.4826*np.nanmedian(np.abs(f - np.nanmedian(f)))
    k = np.abs(f - np.nanmedian(f)) < 5*mad
    t, f = t[k], f[k]
    # bin to 30 min for uniformity
    dt = np.nanmedian(np.diff(t))
    if dt < 0.02:
        nb = int(round(0.0208/dt))
        n = len(t)//nb
        t = t[:n*nb].reshape(n, nb).mean(1); f = f[:n*nb].reshape(n, nb).mean(1)
    ls = LombScargle(t, f)
    pw = ls.power(freq)
    j = np.argmax(pw)
    fap = ls.false_alarm_probability(pw[j], minimum_frequency=fmin, maximum_frequency=fmax)
    # amplitude at peak
    mdl = ls.model(t, freq[j]); amp = 0.5*(mdl.max() - mdl.min())
    sec = hd0["SECTOR"]
    r = dict(sector=sec, n=len(t), rms_ppt=1e3*np.std(f), p2p_ppt=1e3*hd1.get("P2PRMS", np.nan),
             myP=1/freq[j], myPow=pw[j], myFAP=fap, myAmp_ppt=1e3*amp)
    for q in range(1, 6):
        r[f"PER{q}"] = hd1.get(f"PER{q}"); r[f"SNR{q}"] = hd1.get(f"SNR{q}")
    r["AMPFIT"] = hd1.get("AMPFIT"); r["SNR"] = hd1.get("SNR"); r["BIC1T"] = hd1.get("BIC1T"); r["BIC2T"] = hd1.get("BIC2T")
    rows.append(r)
    stack += pw; nst += 1
    ax = axes[i]; ax.plot(1/freq, pw, lw=0.5); ax.set_xscale("log"); ax.set_title(f"S{sec} P={1/freq[j]:.3f} FAP={fap:.1e}", fontsize=8)
    allt.append(t); allf.append(f); secs.append(np.full(len(t), sec))
plt.tight_layout(); plt.savefig(OUT+"rot_per_sector.png", dpi=70)
df = pd.DataFrame(rows).sort_values("sector")
pd.set_option("display.width", 250)
print(df[["sector","n","rms_ppt","myP","myPow","myFAP","myAmp_ppt","PER1","SNR1","PER2","SNR2","PER3","SNR3","AMPFIT","SNR"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
df.to_csv(OUT+"rot_sectors.csv", index=False)
# stacked periodogram
stack /= nst
jj = np.argsort(stack)[::-1]
print("Top stacked peaks:")
used = []
for j in jj:
    p = 1/freq[j]
    if all(abs(p-u)/u > 0.03 for u in used):
        used.append(p); print(f"  P={p:.4f} d  meanPow={stack[j]:.4f}")
    if len(used) >= 10: break
# null: stacked power distribution median
print("median stacked power", np.median(stack), "99.9 pct", np.percentile(stack, 99.9))
# per-year combined LS (sectors grouped by contiguous cycles)
T = np.concatenate(allt); F = np.concatenate(allf); S = np.concatenate(secs)
groups = {"S14-26": (14, 26), "S40-60": (40, 60), "S73-86": (73, 86)}
fig2, ax2 = plt.subplots(len(groups)+1, 1, figsize=(10, 12))
freq2 = np.linspace(1/30.0, 1/0.08, 200000)
for gi, (g, (a, b)) in enumerate(groups.items()):
    m = (S >= a) & (S <= b)
    ls = LombScargle(T[m], F[m]); pw = ls.power(freq2)
    j = np.argmax(pw); fap = ls.false_alarm_probability(pw[j])
    top = np.argsort(pw)[::-1]; used = []
    for jx in top:
        p = 1/freq2[jx]
        if all(abs(p-u)/u > 0.02 for u in used): used.append(p)
        if len(used) >= 5: break
    print(g, "N=", m.sum(), "peak P=", 1/freq2[j], "pow", pw[j], "FAP", fap, "top5", np.round(used, 4))
    ax2[gi].plot(1/freq2, pw, lw=0.4); ax2[gi].set_xscale("log"); ax2[gi].set_title(g)
ax2[-1].plot(1/freq, stack, lw=0.6); ax2[-1].set_xscale("log"); ax2[-1].set_title("mean of per-sector LS")
ax2[-1].set_xlabel("Period [d]")
plt.tight_layout(); plt.savefig(OUT+"rot_combined.png", dpi=90)
np.save(OUT+"rot_stack.npy", np.vstack([freq, stack]))
