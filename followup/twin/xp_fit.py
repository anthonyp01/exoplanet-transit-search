import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from gaiaxpy import calibrate
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
TID = 1651280857909230592
xc = pd.concat([pd.read_pickle(OUT+"xpcont_cal.pkl"), pd.read_pickle(OUT+"xpcont_target.pkl")], ignore_index=True).drop_duplicates("source_id")
for c in ["bp_coefficients","bp_coefficient_errors","bp_coefficient_correlations","rp_coefficients","rp_coefficient_errors","rp_coefficient_correlations"]:
    xc[c] = xc[c].apply(lambda s: np.array([float(v) for v in str(s).strip("()[]").split(",")]) if isinstance(s, str) else np.asarray(s))
wl = np.arange(400, 1001, 5.0)
sp, _ = calibrate(xc, sampling=wl, save_file=False)
F = np.vstack(sp.flux.values); E = np.vstack(sp.flux_error.values); ids = sp.source_id.values.astype(np.int64)
m = pd.read_csv(OUT+"cal_master.csv"); m["bprp"] = m.BPmag - m.RPmag
lab = pd.DataFrame({"Source": ids}).merge(m[["Source","feh","bprp","RUWE","Gmag"]], on="Source", how="left")
norm = F.mean(1, keepdims=True); Fn = F/norm; En = E/norm
it = np.where(ids == TID)[0][0]
cal = np.where((ids != TID) & lab.feh.notna().values & (lab.RUWE.values < 1.3))[0]
x = lab.bprp.values - 2.76; fe = lab.feh.values
def D(x, fe): return np.vstack([np.ones_like(x), x, x**2, x**3, fe, fe*x]).T
A = D(x[cal], fe[cal]); good = np.ones(len(cal), bool)
for k in range(5):
    coef, *_ = np.linalg.lstsq(A[good], Fn[cal][good], rcond=None)
    R = Fn[cal] - A @ coef
    s = 1.4826*np.median(np.abs(R[good]), 0)
    chi = np.sqrt(np.mean((R/s)**2, 1)); good = chi < 3
S2 = s**2
# fit target: free bprp offset (spectral-shape temperature) and feh; target flux errors + model scatter (diagonal)
fg = np.arange(-0.8, 0.81, 0.01); xg = np.arange(-0.25, 0.251, 0.005)
best = (np.inf, None, None); ch = np.zeros((len(xg), len(fg)))
for i, xx in enumerate(xg):
    Ad = D(np.full(len(fg), xx), fg); P = Ad @ coef
    r = Fn[it] - P; ch[i] = np.sum(r**2/(S2 + En[it]**2), 1)
i, j = np.unravel_index(ch.argmin(), ch.shape)
prof = ch.min(0); ok = prof < prof.min() + 1
print(f"XP spectral fit: N_cal={good.sum()} ; target best [Fe/H]={fg[j]:+.2f} (1-sigma range {fg[ok].min():+.2f}..{fg[ok].max():+.2f}); shape-colour offset {xg[i]:+.3f}; chi2={ch.min():.1f} for {len(wl)} pix")
# validation: leave-in scatter of XP-feh for calibrators
est = []
for c in cal[good]:
    r = Fn[c] - (D(np.full(len(fg), x[c]), fg) @ coef); cc = np.sum(r**2/(S2 + En[c]**2), 1); est.append(fg[cc.argmin()])
est = np.array(est); d = est - fe[cal[good]]
print(f"calibrator XP-[Fe/H] (colour fixed): bias {np.median(d):+.3f}, scatter {1.4826*np.median(np.abs(d-np.median(d))):.3f}")
r = Fn[it] - (D(np.array([x[it]]*len(fg)), fg) @ coef); cc = np.sum(r**2/(S2 + En[it]**2), 1)
print(f"target XP-[Fe/H] with colour fixed at observed BP-RP: {fg[cc.argmin()]:+.2f}")
plt.rcParams["text.usetex"] = False; plt.figure(figsize=(9,4)); plt.plot(wl, Fn[it], "k", label="target"); 
for fv in [-0.3, 0.0, 0.3]: plt.plot(wl, (D(np.array([x[it]]), np.array([fv])) @ coef)[0], label=f"model [Fe/H]={fv:+.1f}")
plt.legend(); plt.xlabel("wavelength [nm]"); plt.ylabel("normalised flux"); plt.savefig(OUT+"xp_fit.png", dpi=90)
