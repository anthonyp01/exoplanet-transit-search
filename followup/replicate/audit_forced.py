"""Why does forced photometry (deblend_lc.forced_photometry) inflate the neighbour's relative depth in the synthetic test?
Compare fitted median fluxes with the true ones, with the PSF width fitted (as the project does) and with the true width."""
import os, sys
import numpy as np
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_pixels.py")).read().split("# ---- synthetic tests on the S58 geometry")[0].split("for sec in (58, 60):")[0])
exec("\n".join(open(os.path.join(HERE, "audit_pixels.py")).read().split("# ---- synthetic tests on the S58 geometry")[1].split("\n")[:44]))
hh = hdu_with(synth(NB, 0.0234, 0))
d = hh[1].data; f = d["FLUX"].astype(float); okq = np.isfinite(d["TIME"]) & (d["QUALITY"] == 0) & np.all(np.isfinite(f), axis=(1, 2)); f = f[okq]
X_true = np.column_stack([pc.gauss(f.shape[1:], x, y, sig_psf).ravel() for x, y in spx[(spx[:, 0] > -1.5) & (spx[:, 0] < 11.5) & (spx[:, 1] > -1.5) & (spx[:, 1] < 11.5)]] + [np.ones(f.shape[1] * f.shape[2])])
tt, fs, fl, s = dl.forced_photometry(hh, fld)
ids = fs.ID.astype(int).values
ins = (spx[:, 0] > -1.5) & (spx[:, 0] < 11.5) & (spx[:, 1] > -1.5) & (spx[:, 1] < 11.5)
true_in = np.array([np.sum(psfs[i]) * flux0[i] for i in range(len(fld))])[ins]
beta_true = np.linalg.pinv(X_true) @ f.reshape(len(tt), -1).T
for tic in (TGT, NB):
    k = np.where(ids == tic)[0][0]
    y1 = fl[k]; y2 = beta_true[k]
    print(f"TIC {tic}: true in-cutout flux {true_in[k]:.1f} e/s | fitted median (project, sigma={s:.2f}) {np.median(y1):.1f} | with true sigma {np.median(y2):.1f}")
    for lab, y in (("project", y1), ("true sigma", y2)):
        yy = y / np.median(y) - 1
        print(f"    {lab}: box dip {dl.box(tt, yy, P, T0, DUR*0.8, 1.4826*np.median(np.abs(yy-np.median(yy))))[0]*1e3:.2f} ppt")
# --- debug: fit the noiseless median model image
ins_idx = np.where(ins)[0]
print("stars in model:", ins.sum(), " pixels:", f.shape[1] * f.shape[2])
clean = np.einsum("s,syx->yx", flux0, psfs) + 60.0
b_clean = np.linalg.pinv(X_true) @ clean.ravel()
for tic in (TGT, NB):
    k = np.where(fld.ID.values[ins] == tic)[0][0]
    print(f"noiseless, true sigma: TIC {tic} fitted {b_clean[k]:.1f} vs true {true_in[k]:.1f}")
sv = np.linalg.svd(X_true, compute_uv=False); print("condition number of X_true:", sv[0] / sv[-1])
close = []
P_ = spx[ins]
for i in range(len(P_)):
    for j in range(i + 1, len(P_)):
        dd = np.hypot(*(P_[i] - P_[j]))
        if dd < 0.3: close.append((fld.ID.values[ins][i], fld.ID.values[ins][j], round(dd, 3), fld.Tmag.values[ins][i], fld.Tmag.values[ins][j]))
print("pairs closer than 0.3 px:", close)
