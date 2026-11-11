import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
TID = 1651280857909230592
g = pd.read_csv(OUT+"cal_gaia.csv")
sp = pd.read_csv(OUT+"cal_xm_syntphot.csv"); sp = sp[sp.Source == sp.Source2].drop_duplicates("Source")
tm = pd.read_csv(OUT+"cal_xm_2mass.csv").sort_values("angDist").drop_duplicates("Source")
aw = pd.read_csv(OUT+"cal_xm_allwise.csv").sort_values("angDist").drop_duplicates("Source")
m = pd.read_csv(OUT+"cal_matched.csv")
# --- metallicity scale harmonisation onto Mann+2015 scale
piv = m.pivot_table(index="Source", columns="src", values="feh", aggfunc="mean")
off = {"M15": 0.0}
for c in ["N14", "T15", "G14"]:
    both = piv[["M15", c]].dropna()
    d = both["M15"] - both[c]
    off[c] = np.median(d) if len(both) >= 8 else 0.0
    print(f"{c}: n_overlap_with_M15={len(both)}  median(M15-{c})={np.median(d):+.3f}  scatter={1.4826*np.median(np.abs(d-np.median(d))):.3f}")
# also T15 vs N14 check
b = piv[["N14","T15"]].dropna(); print("N14 vs T15 overlap", len(b), "median(N14-T15)", round(np.median(b.N14-b.T15),3))
m["feh_h"] = m.feh + m.src.map(off)
prio = {"M15": 0, "N14": 1, "T15": 2, "G14": 3}
m["prio"] = m.src.map(prio)
best = m.sort_values("prio").groupby("Source").agg(feh=("feh_h", "first"), fsrc=("src", "first"), feh_mean=("feh_h","mean"), nsrc=("src","size")).reset_index()
df = g.merge(best, on="Source", how="left")
df = df.merge(sp[["Source","Vmag","e_FV","FV","Rmag","FR","e_FR","Imag","FI","e_FI","gmag","Fg","e_Fg","rmag","Fr","e_Fr","imag","Fi","e_Fi","zmag","Fz","e_Fz","ymag","Fy","e_Fy","Bmag","FB","e_FB"]], on="Source", how="left")
df = df.merge(tm[["Source","Jmag","Hmag","Kmag","e_Jmag","e_Hmag","e_Kmag","Qfl"]], on="Source", how="left")
df = df.merge(aw[["Source","W1mag","W2mag","W3mag","e_W1mag","e_W2mag","e_W3mag","ccf","qph"]], on="Source", how="left")
# target values: use the direct VizieR/Gaia queries (identical sources) for safety
t2 = pd.read_csv(OUT+"viz_2MASS_0.csv").iloc[0]; tw = pd.read_csv(OUT+"viz_AllWISE_0.csv").iloc[0]; ts = pd.read_csv(OUT+"target_synthetic_photometry_gspc.csv").iloc[0]
it = df.index[df.Source == TID][0]
for k_df, v in [("Jmag", t2.Jmag), ("Hmag", t2.Hmag), ("Kmag", t2.Kmag), ("e_Jmag", t2.e_Jmag), ("e_Hmag", t2.e_Hmag), ("e_Kmag", t2.e_Kmag), ("Qfl", "AAA"),
                ("W1mag", tw.W1mag), ("W2mag", tw.W2mag), ("W3mag", tw.W3mag), ("e_W1mag", tw.e_W1mag), ("e_W2mag", tw.e_W2mag), ("e_W3mag", tw.e_W3mag), ("ccf","0000"), ("qph","AABU"),
                ("Vmag", ts.v_jkc_mag), ("FV", ts.v_jkc_flux), ("e_FV", ts.v_jkc_flux_error), ("Rmag", ts.r_jkc_mag), ("FR", ts.r_jkc_flux), ("e_FR", ts.r_jkc_flux_error),
                ("Imag", ts.i_jkc_mag), ("FI", ts.i_jkc_flux), ("e_FI", ts.i_jkc_flux_error), ("gmag", ts.g_sdss_mag), ("Fg", ts.g_sdss_flux), ("e_Fg", ts.g_sdss_flux_error),
                ("rmag", ts.r_sdss_mag), ("Fr", ts.r_sdss_flux), ("e_Fr", ts.r_sdss_flux_error), ("imag", ts.i_sdss_mag), ("Fi", ts.i_sdss_flux), ("e_Fi", ts.i_sdss_flux_error),
                ("zmag", ts.z_sdss_mag), ("Fz", ts.z_sdss_flux), ("e_Fz", ts.z_sdss_flux_error), ("ymag", ts.y_ps1_mag), ("Fy", ts.y_ps1_flux), ("e_Fy", ts.y_ps1_flux_error),
                ("Bmag", ts.b_jkc_mag), ("FB", ts.b_jkc_flux), ("e_FB", ts.b_jkc_flux_error)]:
    df.loc[it, k_df] = v
df.to_csv(OUT+"cal_master.csv", index=False)
print("master rows", len(df), "with feh", df.feh.notna().sum())
print(df.loc[it, ["Gmag","BPmag","RPmag","Vmag","Rmag","Imag","gmag","rmag","imag","zmag","ymag","Jmag","Hmag","Kmag","W1mag","W2mag","W3mag","Plx"]].to_string())
