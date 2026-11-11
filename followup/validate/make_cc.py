"""Gaia-DR3-based pseudo contrast curve, converted from Delta G to Delta T for M-dwarf companions."""
import os, numpy as np, pandas as pd, pathlib, triceratops
OUT = os.path.dirname(os.path.abspath(__file__))
mj = pd.read_csv(pathlib.Path(triceratops.__file__).parent / "data/mamajek_dwarf_sequence.csv", comment="#")
mj = mj[["SpT", "Msun", "M_G", "BpRp"]].apply(pd.to_numeric, errors="ignore")
mj = mj.dropna(subset=["Msun", "M_G", "BpRp"])
mj = mj[(mj.Msun > 0.075) & (mj.Msun < 0.6)].sort_values("Msun")
def g2t(c):  # Stassun et al. 2019 (TIC-8) T-G relation for dwarfs
    return -0.00522555*c**3 + 0.0891337*c**2 - 0.633923*c + 0.0324473
mj["M_T"] = mj.M_G + g2t(np.clip(mj.BpRp, None, 3.6))
m1 = 0.347
MG1 = np.interp(m1, mj.Msun, mj.M_G); MT1 = np.interp(m1, mj.Msun, mj.M_T)
ms = np.linspace(0.08, m1, 400)
dG = np.interp(ms, mj.Msun, mj.M_G) - MG1
dT = np.interp(ms, mj.Msun, mj.M_T) - MT1
order = np.argsort(dG)
def dG_to_dT(x):
    return np.interp(x, dG[order], dT[order])
print("primary M_G, M_T:", round(MG1, 2), round(MT1, 2))
for x in [0.5, 1, 2, 3, 4, 4.4]:
    print(f"  companion dG={x:.1f} -> dT={dG_to_dT(x):.2f}")
# Gaia DR3 pseudo contrast curve in Delta G (assumptions; see report):
#  - no sensitivity below the ~0.15-0.18" minimum source separation (Fabricius+2021; IPD multi-peak limit)
#  - dG<~1 excluded beyond 0.2" : target has ipd_frac_multi_peak=0, ipd_gof_harmonic_amplitude=0.023, RUWE=1.02
#  - dG<~2 beyond 0.4-0.5" (EDR3 resolves almost no pairs below 0.4", ~0.5" for equal brightness)
#  - dG<~3 beyond 0.7-1.0" (EDR3 ~80% complete at 0.7", highly complete >1.5")
#  - dG<~4 beyond 1.5", saturating at the Gaia faint limit G~20.7 (dG=4.4) beyond 2.2" (TRICERATOPS default outer radius)
sepG = np.array([0.10, 0.15, 0.20, 0.40, 0.70, 1.00, 1.50, 2.20])
dGl = np.array([0.00, 0.00, 1.00, 2.00, 2.75, 3.00, 4.00, 4.40])
dTl = dG_to_dT(dGl)
dTl[0:2] = 0.0
np.savetxt(os.path.join(OUT, "gaia_cc_T.csv"), np.c_[sepG, dTl], delimiter=",", fmt="%.3f")
np.savetxt(os.path.join(OUT, "gaia_cc_G.csv"), np.c_[sepG, dGl], delimiter=",", fmt="%.3f")
print(pd.DataFrame(dict(sep=sepG, dG=dGl, dT=np.round(dTl, 2))).to_string(index=False))
