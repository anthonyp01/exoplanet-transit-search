"""Rank BLS peaks: raw power, SDE, and power after removing the slow trend (running median in log P)."""
import os, sys
import numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))
tag = sys.argv[1] if len(sys.argv) > 1 else "tars"
z = np.load(os.path.join(OUT, f"bls_{tag}.npz"))
P, pw, dep, dur, t0, snr = z["periods"], z["power"], z["depth"], z["duration"], z["t0"], z["snr"]
lp = np.log(P)
# trend: running median / robust sigma in windows of 0.05 in ln P
edges = np.arange(lp.min(), lp.max() + 0.05, 0.05)
idx = np.clip(np.digitize(lp, edges) - 1, 0, edges.size - 2)
med = np.array([np.median(pw[idx == i]) for i in range(edges.size - 1)])
sd = np.array([1.4826 * np.median(np.abs(pw[idx == i] - np.median(pw[idx == i]))) for i in range(edges.size - 1)])
xc = 0.5 * (edges[1:] + edges[:-1])
zs = (pw - np.interp(lp, xc, med)) / np.interp(lp, xc, sd)
sde = (pw - pw.mean()) / pw.std()
def peaks(stat, n=12, excl=0.002):
    order = np.argsort(stat)[::-1]; out = []
    for i in order:
        if all(abs(P[i] / P[j] - 1) > excl for j in out):
            out.append(i)
            if len(out) == n: break
    return out
for name, stat in (("raw likelihood power", pw), ("detrended z (local median/MAD)", zs)):
    print(f"\n== top peaks by {name} ({tag}) ==")
    for r, i in enumerate(peaks(stat)):
        print(f"{r+1:2d} P={P[i]:10.5f} d  power={pw[i]:8.1f}  z={zs[i]:7.1f}  SDE={sde[i]:6.1f}  depth={dep[i]*1e3:6.2f} ppt  "
              f"dur={dur[i]*24:5.2f} h  t0={t0[i]:.4f}  depth_snr={snr[i]:5.1f}")
Pref, Tref = 10.046776, 3343.7340
i = np.argmax(np.where(np.abs(P / Pref - 1) < 1e-4, pw, -np.inf))
tc = t0[i] + np.round((Tref - t0[i]) / P[i]) * P[i]
print(f"\nbest near reference: P={P[i]:.6f} (ref {Pref}), dP={P[i]-Pref:+.6f}; t0 propagated to ref epoch {tc:.4f} "
      f"(ref {Tref}; diff {(tc-Tref)*1440:+.1f} min); depth {dep[i]*1e3:.2f} ppt, dur {dur[i]*24:.2f} h, SNR {snr[i]:.1f}")
for k, nm in ((0.5, "P/2"), (2, "2P"), (1/3, "P/3"), (3, "3P")):
    m = np.abs(P / (Pref * k) - 1) < 2e-4
    if m.any():
        j = np.where(m)[0][np.argmax(pw[m])]
        print(f"  alias {nm}: P={P[j]:.5f} power={pw[j]:.1f} z={zs[j]:.1f} depth={dep[j]*1e3:.2f}")
np.save(os.path.join(OUT, f"bls_{tag}_z.npy"), zs)
