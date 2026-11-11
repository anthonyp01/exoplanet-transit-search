import os, json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, batman
OUT = os.path.dirname(os.path.abspath(__file__))
lc = np.loadtxt(os.path.join(OUT, "folded_binned_tars_le10min.csv"), delimiter=",", skiprows=1)
P = 10.046776
U = [0.2594, 0.3847]
def mdl(t, k, b, rho, exp=10/1440):
    aRs = (rho*1.41*6.674e-8*(P*86400)**2/(3*np.pi))**(1/3); inc = np.degrees(np.arccos(b/aRs))
    pm = batman.TransitParams(); pm.t0 = 0; pm.per = P; pm.rp = k; pm.a = aRs; pm.inc = inc; pm.ecc = 0; pm.w = 90; pm.u = U; pm.limb_dark = "quadratic"
    return batman.TransitModel(pm, t, supersample_factor=15, exp_time=exp).light_curve(pm)
tt = np.linspace(-0.25, 0.25, 1000)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
a = ax[0]
a.errorbar(lc[:, 0]*24, (lc[:, 1]-1)*1e3, lc[:, 2]*1e3, fmt="o", ms=3, color="k", lw=0.8, label="TARS 200-s+10-min, 68 transits, 10-min bins")
a.plot(tt*24, (mdl(tt, 0.0909, 0.62, 7.63)-1)*1e3, color="C0", lw=2, label="planet, catalogue density: k=0.091, b=0.62")
a.plot(tt*24, (mdl(tt, 0.2462, 1.10, 1.54)-1)*1e3, color="C3", lw=1.5, ls="--", label="grazing (V) solution: k=0.25, b=1.10 (dchi2=+0.4)")
a.set_xlabel("hours from mid-transit"); a.set_ylabel("flux - 1 [ppt]"); a.legend(fontsize=8, loc="lower left"); a.set_title("TIC 233212125: folded light curve used for TRICERATOPS")
s = json.load(open(os.path.join(OUT, "summary.json"))); sp = json.load(open(os.path.join(OUT, "summary_pooled.json")))
a = ax[1]
labs, vals, errs, cols = [], [], [], []
for v, name in [("a", "(a) as-is"), ("b", "(b) Gaia CC"), ("adc", "(a) dil.-corr."), ("bdc", "(b) dil.-corr.")]:
    if v not in s: continue
    labs += [name + "\nraw", name + "\nno nearby"]
    vals += [s[v]["raw"]["FPP_mean"], s[v]["no_nearby_all"]["FPP_mean"]]
    errs += [s[v]["raw"]["FPP_std"], s[v]["no_nearby_all"]["FPP_std"]]
    cols += ["0.6", "C0"]
if "twin_world" in s:
    labs += ["twin host\n(STP counted FP)", "twin host\nP(not planet)"]
    vals += [s["twin_world"]["FPP_triceratops_def"][0], s["twin_world"]["P_not_planet"][0]]
    errs += [s["twin_world"]["FPP_triceratops_def"][1], s["twin_world"]["P_not_planet"][1]]
    cols += ["C1", "C2"]
x = np.arange(len(vals))
a.bar(x, vals, yerr=errs, color=cols, capsize=3)
a.axhline(0.015, color="C3", ls="--", lw=1); a.text(len(vals)-0.5, 0.017, "FPP = 0.015", color="C3", ha="right", fontsize=8)
a.set_yscale("log"); a.set_ylim(3e-3, 1); a.set_xticks(x); a.set_xticklabels(labs, fontsize=7, rotation=0); a.set_ylabel("FPP (mean +/- std over MC repeats)")
a.set_title("TRICERATOPS FPP, N=1e6 per run")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "validation_summary.png"), dpi=130)
print("saved")
