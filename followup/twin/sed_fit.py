import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
TID = 1651280857909230592
df = pd.read_csv(OUT+"cal_master.csv")
bands = {"G":"Gmag","BP":"BPmag","RP":"RPmag","V":"Vmag","R":"Rmag","I":"Imag","g":"gmag","r":"rmag","i":"imag","z":"zmag","y":"ymag","J":"Jmag","H":"Hmag","W1":"W1mag","W2":"W2mag","W3":"W3mag"}
B = list(bands)
df["DM"] = -5*np.log10(df.Plx/100.)   # m - M
df["MK"] = df.Kmag - df.DM
df["bprp"] = df.BPmag - df.RPmag
for b, c in bands.items(): df["c_"+b] = df[c] - df.Kmag
T = df[df.Source == TID].iloc[0]
cal = df[(df.Source != TID) & df.feh.notna() & (df.Plx > 10) & (df.RUWE < 1.3) & (df.IPDfmp < 3) & (df.Qfl == "AAA") &
         (df.bprp > 2.2) & (df.bprp < 3.4) & (df.MK > 5.3) & (df.MK < 8.9) & (df.W1mag > 8.1) & (df.W2mag > 6.8)].copy()
cal = cal.dropna(subset=["c_"+b for b in B])
print("calibrators used:", len(cal), cal.fsrc.value_counts().to_dict(), "feh range", cal.feh.min(), cal.feh.max(), "median", cal.feh.median())
def design(u, feh):
    u = np.atleast_1d(u); feh = np.broadcast_to(feh, u.shape)
    return np.vstack([np.ones_like(u), u, u**2, u**3, feh, feh*u, feh*u**2]).T
coef = {}; good = np.ones(len(cal), bool)
u = cal.MK.values - 7.0; fe = cal.feh.values
for it in range(6):
    R = []
    for b in B:
        y = cal["c_"+b].values
        A = design(u[good], fe[good]); cb, *_ = np.linalg.lstsq(A, y[good], rcond=None)
        coef[b] = cb; R.append(y - design(u, fe) @ cb)
    R = np.array(R).T
    s = 1.4826*np.median(np.abs(R[good] - np.median(R[good], 0)), 0)
    newgood = np.all(np.abs(R) < 3.5*s, axis=1)
    if (newgood == good).all(): break
    good = newgood
print("kept after clipping:", good.sum())
C = np.cov(R[good].T)
sig = np.sqrt(np.diag(C))
print("residual rms per colour (X-Ks):", {b: round(v, 3) for b, v in zip(B, sig)})
print("[Fe/H] sensitivity d(X-Ks)/d[Fe/H] at MK=6.62 and 7.37:")
for b in B:
    cb = coef[b]
    print(f"  {b:3s}", " ".join(f"{cb[4]+cb[5]*uu+cb[6]*uu**2:+.3f}" for uu in [6.62-7, 7.37-7]))
def colour(b, MK, feh):
    return (design(np.atleast_1d(MK)-7.0, feh) @ coef[b])
# target observed colours and measurement errors
def emag(F, eF): return 1.0857*eF/F
emeas = {"G":0.003, "BP":1.0857/108.99, "RP":1.0857/672.88, "V":emag(T.FV,T.e_FV), "R":emag(T.FR,T.e_FR), "I":emag(T.FI,T.e_FI), "g":emag(T.Fg,T.e_Fg),
         "r":emag(T.Fr,T.e_Fr), "i":emag(T.Fi,T.e_Fi), "z":emag(T.Fz,T.e_Fz), "y":emag(T.Fy,T.e_Fy), "J":T.e_Jmag, "H":T.e_Hmag, "W1":T.e_W1mag, "W2":T.e_W2mag, "W3":T.e_W3mag}
eK = T.e_Kmag
obs = np.array([T["c_"+b] for b in B])
Ct = C + np.diag([emeas[b]**2 for b in B]) + eK**2
Ci = np.linalg.inv(Ct)
MKobs = T.MK
print(f"target: M_Ks={MKobs:.3f}  BP-RP={T.bprp:.3f}  DM={T.DM:.3f}")
fehg = np.round(np.arange(-0.9, 0.91, 0.01), 3)
def model_colours(delta, feh):
    if delta is None:   # single
        return np.array([colour(b, MKobs, feh)[0] for b in B])
    MK1 = MKobs + 2.5*np.log10(1 + 10**(-0.4*delta)); MK2 = MK1 + delta
    out = []
    for b in B:
        M1 = MK1 + colour(b, MK1, feh)[0]; M2 = MK2 + colour(b, MK2, feh)[0]
        Mc = -2.5*np.log10(10**(-0.4*M1) + 10**(-0.4*M2)); out.append(Mc - MKobs)
    return np.array(out)
def chi2(delta, feh):
    r = obs - model_colours(delta, feh); return r @ Ci @ r, r
res = {}
deltas = [None] + list(np.round(np.arange(0, 2.01, 0.05), 3))
grid = np.zeros((len(deltas), len(fehg)))
for i, d in enumerate(deltas):
    for j, f in enumerate(fehg):
        grid[i, j] = chi2(d, f)[0]
np.save(OUT+"sed_grid.npy", grid)
def best(i):
    j = np.argmin(grid[i]); return fehg[j], grid[i, j]
fs, cs = best(0); ft, ct = best(1)
print(f"SINGLE: best [Fe/H]={fs:+.2f} chi2={cs:.2f} (dof={len(B)-1})")
print(f"TWIN (dM_K=0): best [Fe/H]={ft:+.2f} chi2={ct:.2f}")
ib = np.unravel_index(np.argmin(grid[1:]), grid[1:].shape)
print(f"BEST BINARY: dM_K={deltas[1+ib[0]]:.2f} [Fe/H]={fehg[ib[1]]:+.2f} chi2={grid[1+ib[0], ib[1]]:.2f}")
print("chi2_min vs dM_K (binary) :", " ".join(f"{d:.2f}:{grid[1+k].min():.1f}" for k, d in enumerate(deltas[1:]) if k % 2 == 0))
# priors: field M dwarf [Fe/H] ~ N(-0.05, 0.20)
pri = np.exp(-0.5*((fehg+0.05)/0.20)**2)
L = np.exp(-0.5*(grid - grid.min()))
Lflat = L.sum(1); Lpri = (L*pri).sum(1)
print(f"Likelihood ratio twin/single (flat feh prior)  = {Lflat[1]/Lflat[0]:.3g}")
print(f"Likelihood ratio twin/single (field feh prior) = {Lpri[1]/Lpri[0]:.3g}")
# profile residuals for single and twin best fits
_, rs = chi2(None, fs); _, rt = chi2(0.0, ft)
print("residuals obs-model (mag) single | twin | sigma:")
for b, a1, a2, s1 in zip(B, rs, rt, np.sqrt(np.diag(Ct))):
    print(f"  {b:3s} {a1:+.3f} | {a2:+.3f} | {s1:.3f}")
# ---- (2) CMD-style over-luminosity & metallicity needed if single
def fitcmd(ycol):
    x = cal.bprp.values; y = cal[ycol].values
    A = np.vstack([np.ones_like(x), x-2.76, (x-2.76)**2, (x-2.76)**3, cal.feh.values]).T
    g2 = good.copy()
    for _ in range(5):
        cb, *_ = np.linalg.lstsq(A[g2], y[g2], rcond=None); rr = y - A @ cb
        s = 1.4826*np.median(np.abs(rr[g2])); g2 = np.abs(rr) < 3*s
    return cb, s
for ycol, lab, tv in [("MK", "M_Ks", T.MK), ("MG", "M_G", T.Gmag - T.DM)]:
    if ycol == "MG": cal["MG"] = cal.Gmag - cal.DM
    cb, s = fitcmd(ycol)
    pred0 = cb[0]; dfe = cb[4]
    print(f"{lab} at BP-RP=2.761, [Fe/H]=0: {pred0:.3f}; target {tv:.3f}; over-luminosity {pred0 - tv:+.3f} mag; dM/d[Fe/H]={dfe:+.3f}; scatter {s:.3f}; [Fe/H] needed if single = {(tv - pred0)/dfe:+.2f}")
json.dump(dict(single_feh=float(fs), single_chi2=float(cs), twin_feh=float(ft), twin_chi2=float(ct), best_delta=float(deltas[1+ib[0]]), best_feh=float(fehg[ib[1]]), best_chi2=float(grid[1+ib[0], ib[1]]),
               LR_flat=float(Lflat[1]/Lflat[0]), LR_prior=float(Lpri[1]/Lpri[0]), ncal=int(good.sum())), open(OUT+"sed_result.json", "w"), indent=1)
# plot chi2 profile
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(fehg, grid[0], label="single"); ax[0].plot(fehg, grid[1], label="equal twin"); ax[0].set_xlabel("[Fe/H]"); ax[0].set_ylabel("chi2"); ax[0].legend(); ax[0].set_ylim(0, max(60, cs+10))
ax[1].plot(deltas[1:], grid[1:].min(1), "o-"); ax[1].axhline(cs, color="r", ls="--", label="single best"); ax[1].set_xlabel("Delta M_Ks between components"); ax[1].set_ylabel("chi2 (min over [Fe/H])"); ax[1].legend()
plt.tight_layout(); plt.savefig(OUT+"sed_chi2.png", dpi=90)
cal.assign(good=good).to_csv(OUT+"cal_used.csv", index=False)
