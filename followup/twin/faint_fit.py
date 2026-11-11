import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
TID = 1651280857909230592
cal = pd.read_csv(OUT+"cal_used.csv"); cal = cal[cal.good]
f = pd.read_csv(OUT+"faint_ctrl.csv")
f = f[(f.Qfl == "AAA") & (f.IPDfmp < 3)].copy()
B = ["G","BP","RP","V","R","I","g","r","i","z","y","J","H","W1","W2"]
cm = {"G":"Gmag","BP":"BPmag","RP":"RPmag","V":"Vmag","R":"Rmag","I":"Imag","g":"gmag","r":"rmag","i":"imag","z":"zmag","y":"ymag","J":"Jmag","H":"Hmag","W1":"W1mag","W2":"W2mag"}
f["MK"] = f.Kmag + 5*np.log10(f.Plx/100.)
for b in B: f["c_"+b] = f[cm[b]] - f.Kmag
f = f.dropna(subset=["c_"+b for b in B])
def design(u, feh):
    u = np.atleast_1d(u); feh = np.broadcast_to(feh, u.shape)
    return np.vstack([np.ones_like(u), u, u**2, u**3, feh, feh*u, feh*u**2]).T
u = cal.MK.values - 7; fe = cal.feh.values; coef = {}; R = []
for b in B:
    y = cal["c_"+b].values; A = design(u, fe); cb, *_ = np.linalg.lstsq(A, y, rcond=None); coef[b] = cb; R.append(y - A @ cb)
Cm = np.cov(np.array(R))
em = {"G":0.003,"BP":0.01,"RP":0.0016,"V":0.0087,"R":0.0039,"I":0.0024,"g":0.0156,"r":0.0066,"i":0.0031,"z":0.0027,"y":0.0057,"J":0.025,"H":0.027,"W1":0.023,"W2":0.021}
Ci = np.linalg.inv(Cm + np.diag([em[b]**2 for b in B]) + 0.025**2)
fehg = np.round(np.arange(-1.0, 1.01, 0.01), 3)
def pred(MK):
    A = design(np.full(len(fehg), MK) - 7, fehg); return np.array([A @ coef[b] for b in B]).T
rows = []
for _, s in f.iterrows():
    obs = np.array([s["c_"+b] for b in B])
    r = obs - pred(s.MK); cs = np.einsum("ij,jk,ik->i", r, Ci, r)
    r = obs - pred(s.MK + 0.753); ct = np.einsum("ij,jk,ik->i", r, Ci, r)
    rows.append(dict(Source=s.Source, G=s.Gmag, bprp=s["BP-RP"], MK=s.MK, feh_s=fehg[cs.argmin()], chi2s=cs.min(), feh_t=fehg[ct.argmin()], chi2t=ct.min()))
v = pd.DataFrame(rows); v["dchi"] = v.chi2t - v.chi2s
v.to_csv(OUT+"faint_fit.csv", index=False)
print("N faint control =", len(v))
print("single-model [Fe/H]: median %+.3f, robust sigma %.3f, 16/84 pct %+.2f/%+.2f" % (v.feh_s.median(), 1.4826*np.median(np.abs(v.feh_s - v.feh_s.median())), *np.percentile(v.feh_s, [16, 84])))
print("chi2_single: median %.1f, 90pct %.1f" % (v.chi2s.median(), np.percentile(v.chi2s, 90)))
print("fraction preferring twin (dchi<0): %.3f ; dchi<-10: %.3f" % ((v.dchi < 0).mean(), (v.dchi < -10).mean()))
print("fraction with feh_s >= +0.29: %.3f ; with dchi >= 29.7: %.3f" % ((v.feh_s >= 0.29).mean(), (v.dchi >= 29.7).mean()))
# over-luminosity of target relative to this faint, colour-matched field sample
Tm = dict(MK=6.622, bprp=2.761, G=16.263, MG=16.263-5.832)
x = v.bprp.values; y = v.MK.values
A = np.vstack([np.ones_like(x), x-2.76]).T; cb, *_ = np.linalg.lstsq(A, y, rcond=None)
res = y - A @ cb; md = np.median(res)
print("faint field: M_Ks at BP-RP=2.761 (median) = %.3f ; target offset = %+.3f mag ; target percentile (brighter than) = %.1f%%" % (cb[0]+md, Tm["MK"] - (cb[0]+md), 100*(res < (Tm["MK"] - cb[0] - 0.01*0)).mean()))
print("  fraction of field stars with residual <= target residual: %.3f" % (res <= (Tm["MK"] - cb[0])).mean())
# among field stars as over-luminous as target (resid within +-0.1 of target), classification
tr = Tm["MK"] - cb[0]
sel = np.abs(res - tr) < 0.12
print("field stars with similar over-luminosity: N=%d, median feh_s %+.2f, frac twin-preferred %.2f, median dchi %.1f" % (sel.sum(), v.feh_s[sel].median(), (v.dchi[sel] < 0).mean(), v.dchi[sel].median()))
# expected binary sequence: stars ~0.75 above
sel2 = res < md - 0.55
print("field stars >0.55 mag above median sequence: N=%d, frac twin-preferred %.2f, median feh_s %+.2f" % (sel2.sum(), (v.dchi[sel2] < 0).mean(), v.feh_s[sel2].median()))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
ax[0].scatter(v.bprp, v.MK, s=5, c=np.clip(v.dchi, -30, 30), cmap="coolwarm_r"); ax[0].scatter([2.761], [6.622], marker="*", s=250, c="k"); ax[0].invert_yaxis(); ax[0].set_xlabel("BP-RP"); ax[0].set_ylabel("M_Ks"); ax[0].set_title("faint field (colour: dchi2 twin-single; blue=twin)")
ax[1].hist(v.feh_s, bins=40); ax[1].axvline(0.29, color="k"); ax[1].set_xlabel("[Fe/H] (single-star fit)")
ax[2].hist(np.clip(v.dchi, -60, 80), bins=60); ax[2].axvline(29.7, color="k"); ax[2].set_xlabel("chi2(twin) - chi2(single)")
plt.tight_layout(); plt.savefig(OUT+"faint_control.png", dpi=90)
