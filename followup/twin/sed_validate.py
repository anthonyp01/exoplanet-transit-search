import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
TID = 1651280857909230592
df = pd.read_csv(OUT+"cal_master.csv"); cal = pd.read_csv(OUT+"cal_used.csv")
ALL = ["G","BP","RP","V","R","I","g","r","i","z","y","J","H","W1","W2","W3"]
bands = {"G":"Gmag","BP":"BPmag","RP":"RPmag","V":"Vmag","R":"Rmag","I":"Imag","g":"gmag","r":"rmag","i":"imag","z":"zmag","y":"ymag","J":"Jmag","H":"Hmag","W1":"W1mag","W2":"W2mag","W3":"W3mag"}
df["DM"] = -5*np.log10(df.Plx/100.); df["MK"] = df.Kmag - df.DM
for b, c in bands.items(): df["c_"+b] = df[c] - df.Kmag
T = df[df.Source == TID].iloc[0]
def design(u, feh):
    u = np.atleast_1d(u); feh = np.broadcast_to(feh, u.shape)
    return np.vstack([np.ones_like(u), u, u**2, u**3, feh, feh*u, feh*u**2]).T
emeas_all = {"G":0.003,"BP":0.00996,"RP":0.0016,"V":0.0087,"R":0.0039,"I":0.0024,"g":0.0156,"r":0.0066,"i":0.0031,"z":0.0027,"y":0.0057,"J":0.025,"H":0.027,"W1":0.023,"W2":0.021,"W3":0.139}
fehg = np.round(np.arange(-0.9, 0.91, 0.01), 3)
def run(B, verbose=True, loo=None):
    c = cal[cal.good] if loo is None else cal[cal.good & (cal.Source != loo)]
    u = c.MK.values - 7; fe = c.feh.values
    coef = {}; R = []
    for b in B:
        y = c["c_"+b].values; A = design(u, fe); cb, *_ = np.linalg.lstsq(A, y, rcond=None); coef[b] = cb; R.append(y - A @ cb)
    R = np.array(R).T; Cm = np.cov(R.T)
    Ct = Cm + np.diag([emeas_all[b]**2 for b in B]) + 0.025**2
    Ci = np.linalg.inv(Ct)
    def pred(MK, feh):  # returns (nfeh, nband) colours
        A = design(np.full(len(feh), MK) - 7, feh)
        return np.array([A @ coef[b] for b in B]).T
    def fit(obs, MKobs):
        ps = pred(MKobs, fehg); r = obs - ps; chs = np.einsum("ij,jk,ik->i", r, Ci, r)
        MK1 = MKobs + 0.753; pt = pred(MK1, fehg); r = obs - pt; cht = np.einsum("ij,jk,ik->i", r, Ci, r)
        return chs.min(), fehg[chs.argmin()], cht.min(), fehg[cht.argmin()]
    return fit, R
# 1) target with various band subsets
subsets = {"all16": ALL, "no_W3": [b for b in ALL if b != "W3"], "Gaia+2MASS+WISE": ["G","BP","RP","J","H","W1","W2"],
           "no_XPsynth": ["G","BP","RP","J","H","W1","W2","W3"], "no_WISE": [b for b in ALL if b not in ("W1","W2","W3")],
           "no_2MASS_JH": [b for b in ALL if b not in ("J","H")], "optical_only+K": ["G","BP","RP","V","R","I","g","r","i","z","y"]}
for name, B in subsets.items():
    fit, R = run(B)
    obs = np.array([T["c_"+b] for b in B])
    cs, fs, ct, ft = fit(obs, T.MK)
    print(f"{name:18s} nb={len(B):2d}  single chi2={cs:6.2f} feh={fs:+.2f} | twin chi2={ct:6.2f} feh={ft:+.2f} | dchi2(twin-single)={ct-cs:+.1f}")
# 2) injection test with all16-minus-W3 (W3 weak): use each clean calibrator as (a) single, (b) simulated twin (shift MK by -0.753, colours unchanged)
B = [b for b in ALL if b != "W3"]
rng = np.random.default_rng(1)
rows = []
cl = cal[cal.good]
for k, (_, s) in enumerate(cl.iterrows()):
    fit, _ = run(B, loo=s.Source)
    obs = np.array([s["c_"+b] for b in B]) + rng.normal(0, [emeas_all[b] for b in B])
    cs, fs, ct, ft = fit(obs, s.MK)                 # genuine single
    cs2, fs2, ct2, ft2 = fit(obs, s.MK - 0.753)     # same star made into an equal twin
    rows.append(dict(Source=s.Source, feh=s.feh, MK=s.MK, d_single=ct-cs, fs=fs, d_twin=ct2-cs2, fs_twin_as_single=fs2, ft2=ft2, chi2s=cs, chi2t2=ct2))
v = pd.DataFrame(rows); v.to_csv(OUT+"sed_injection.csv", index=False)
print("\nINJECTION (leave-one-out, target-like noise), N =", len(v))
print(" genuine singles: dchi2(twin-single) median %.1f; frac with dchi2 > 29.6 (target): %.3f; frac with dchi2<0 (twin preferred): %.3f" % (v.d_single.median(), (v.d_single > 29.6).mean(), (v.d_single < 0).mean()))
print(" simulated twins: dchi2(twin-single) median %.1f; frac with dchi2 > 0 (misclassified as single): %.3f; frac > 29.6: %.3f" % (v.d_twin.median(), (v.d_twin > 0).mean(), (v.d_twin > 29.6).mean()))
print(" simulated twins fitted as single -> apparent [Fe/H] shift: median %+.2f" % np.median(v.fs_twin_as_single - v.feh))
print(" genuine single chi2 distribution: median %.1f, 90th pct %.1f (target single chi2 ~ see above)" % (v.chi2s.median(), np.percentile(v.chi2s, 90)))
# restrict to calibrators similar to target
sim = v[(v.MK > 6.2) & (v.MK < 7.8)]
print(" similar-MK subset N=%d: singles frac dchi2>29.6: %.3f; twins frac dchi2>0: %.3f; twins median dchi2 %.1f; singles median %.1f" % (len(sim), (sim.d_single>29.6).mean(), (sim.d_twin>0).mean(), sim.d_twin.median(), sim.d_single.median()))
# 3) Johnson & Apps 2009 check (V from Gaia synthetic photometry)
def ja09(vk): return -9.58933 + 17.3952*vk - 8.88365*vk**2 + 2.22598*vk**3 - 0.258854*vk**4 + 0.0113399*vk**5
c = cal[cal.good]; vk = c.Vmag - c.Kmag
fe_ja = 0.56*(ja09(vk) - c.MK) - 0.05
ok = (vk > 3.5) & (vk < 6.5)
d = fe_ja[ok] - c.feh[ok]
print("\nJA09 on calibrators: N=%d median(JA09-spec)=%+.3f  scatter=%.3f  corr=%.2f" % (ok.sum(), np.median(d), 1.4826*np.median(np.abs(d-np.median(d))), np.corrcoef(fe_ja[ok], c.feh[ok])[0,1]))
vkT = T.Vmag - T.Kmag
print("target V-Ks=%.3f  JA09 MS M_Ks=%.3f  dM_Ks=%.3f  [Fe/H]_JA09=%+.2f  (bias-corrected %+.2f)" % (vkT, ja09(vkT), ja09(vkT)-T.MK, 0.56*(ja09(vkT)-T.MK)-0.05, 0.56*(ja09(vkT)-T.MK)-0.05-np.median(d)))
