import os, numpy as np, json
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fit_depth.py")).read().split("rho_cat = 0.347")[0])
from scipy.optimize import least_squares
rho_cat = 0.347/0.362**3
use = ["200s", "10min", "30min"]
out = []
for bfix in [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1]:
    def r2(th):
        return resid([th[0], bfix, th[1], th[2]], use, None)
    best = None
    for k0 in [0.08, 0.1, 0.13, 0.2]:
        f = least_squares(r2, [k0, np.log10(rho_cat), -0.003], bounds=([0.02, -1, -0.02], [0.6, 2.0, 0.02]), x_scale=[0.01, 0.1, 0.001])
        if best is None or f.cost < best.cost: best = f
    chi2 = 2*best.cost
    out.append((bfix, best.x[0], 10**best.x[1], chi2))
c0 = min(o[3] for o in out)
for o in out:
    print(f"b={o[0]:.2f}  k={o[1]:.4f}  rho={o[2]:6.2f} rho_sun  dchi2={o[3]-c0:6.2f}   (catalogue rho={rho_cat:.2f})")
