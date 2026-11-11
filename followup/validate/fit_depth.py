import os, numpy as np, batman, pandas as pd, json
from scipy.optimize import least_squares
OUT = os.path.dirname(os.path.abspath(__file__))
P, TC = 10.046776, 3343.7340
import triceratops, pathlib
ld = pd.read_csv(pathlib.Path(triceratops.__file__).parent / "data/ldc_tess.csv")
ld0 = ld[(ld.Z == 0.0)]
row = ld0.iloc[np.argmin(np.abs(ld0.Teff - 3300)*1.0 + np.abs(ld0.logg - 5.0)*1000)]
U = [float(row.aLSM), float(row.bLSM)]
print("LD (Teff, logg, u1, u2):", row.Teff, row.logg, U)
r = np.load(os.path.join(OUT, "detrended_tars.npy"))
sec, ep, cad, dt, y, s = r.T
groups = {}
for lab, lo, hi, ss in [("200s", 0, 4, 3), ("10min", 4, 15, 7), ("30min", 15, 40, 15)]:
    m = (cad > lo) & (cad <= hi)
    groups[lab] = dict(m=m, ss=ss, exp=np.median(cad[m])/1440)
def model_group(theta, g, t):
    k, b, lrho, dtc = theta
    rho = 10**lrho
    aRs = (rho*1.41*6.674e-8*(P*86400)**2/(3*np.pi))**(1/3)  # rho in solar units (1.41 g/cc); a/Rs=(G rho P^2/3pi)^(1/3)
    if b >= aRs: return np.ones_like(t)
    inc = np.degrees(np.arccos(b/aRs))
    pm = batman.TransitParams(); pm.t0 = dtc; pm.per = P; pm.rp = k; pm.a = aRs; pm.inc = inc
    pm.ecc = 0.; pm.w = 90.; pm.u = U; pm.limb_dark = "quadratic"
    mm = batman.TransitModel(pm, t, supersample_factor=g["ss"], exp_time=g["exp"])
    return mm.light_curve(pm)
def resid(theta, use, rho_prior=None):
    out = []
    for lab in use:
        g = groups[lab]; m = g["m"]
        out.append((y[m] - model_group(theta, g, dt[m]))/s[m])
    res = np.concatenate(out)
    if rho_prior is not None:
        res = np.append(res, (10**theta[2] - rho_prior[0])/rho_prior[1])
    return res
rho_cat = 0.347/0.362**3
results = {}
for name, use, prior in [("all_free", ["200s","10min","30min"], None),
                         ("all_rhoprior", ["200s","10min","30min"], (rho_cat, 0.25*rho_cat)),
                         ("le10_free", ["200s","10min"], None),
                         ("le10_rhoprior", ["200s","10min"], (rho_cat, 0.25*rho_cat))]:
    best = None
    for b0 in [0.1, 0.4, 0.6, 0.8]:
        x0 = [0.09, b0, np.log10(rho_cat), 0.0]
        f = least_squares(resid, x0, args=(use, prior), bounds=([0.02, 0, -1, -0.02], [0.5, 1.2, 2.0, 0.02]), x_scale=[0.01, 0.1, 0.1, 0.001])
        if best is None or f.cost < best.cost: best = f
    J = best.jac; cov = np.linalg.pinv(J.T @ J)
    err = np.sqrt(np.diag(cov))
    k, b, lrho, dtc = best.x
    tt = np.linspace(-0.2, 0.2, 4001)
    g0 = dict(ss=1, exp=0.0001)
    d0 = 1 - model_group(best.x, g0, tt).min()
    # depth error by propagating through k (dominant)
    chi2 = 2*best.cost; npts = sum(groups[l]["m"].sum() for l in use)
    results[name] = dict(k=k, k_err=err[0], b=b, b_err=err[1], rho=10**lrho, rho_err=10**lrho*np.log(10)*err[2], dTc_min=dtc*1440, dTc_err_min=err[3]*1440,
                         depth_ppt=1e3*d0, depth_err_ppt=1e3*d0*2*err[0]/k, chi2=chi2, npts=int(npts), Rp_Re=k*0.362*109.08)
    print(name, {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in results[name].items()})
json.dump(results, open(os.path.join(OUT, "depth_fit.json"), "w"), indent=1)
# binned light curve for TRICERATOPS: <=10-min cadence data, inverse-variance weighted 10-min bins, re-centred on fitted Tc
best = results["le10_rhoprior"]
m = cad <= 15
t_c = dt[m] - best["dTc_min"]/1440
w = 1/s[m]**2
BW = 10/1440
edges = np.arange(-0.25, 0.25 + 1e-9, BW) - BW/2
rows = []
for a, bb in zip(edges[:-1], edges[1:]):
    mm = (t_c >= a) & (t_c < bb)
    if mm.sum() < 5: continue
    ww = w[mm]
    rows.append((np.sum(ww*t_c[mm])/ww.sum(), np.sum(ww*y[m][mm])/ww.sum(), 1/np.sqrt(ww.sum()), mm.sum()))
rows = np.array(rows)
# empirical check of the bin errors from out-of-transit bins
oot = np.abs(rows[:, 0]) > 0.07
print("binned: nbins", len(rows), "median formal err (ppt)", 1e3*np.median(rows[:, 2]), "OOT rms (ppt)", 1e3*np.std(rows[oot, 1]), "OOT mean-1 (ppt)", 1e3*(np.mean(rows[oot,1])-1))
np.savetxt(os.path.join(OUT, "folded_binned_tars_le10min.csv"), rows, delimiter=",", header="dt_days,flux,flux_err,npts", comments="")
# also a 30-min-inclusive fold for plotting only
