import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from astroquery.gaia import Gaia
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
m = pd.read_csv(OUT+"cal_matched.csv")
ids = sorted(set(m.Source.astype(np.int64).tolist()) | {1651280857909230592})
out = []
for k in range(0, len(ids), 700):
    chunk = ids[k:k+700]
    q = f"""SELECT g.source_id, g.parallax, g.parallax_error, g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.bp_rp,
    g.phot_g_mean_flux_over_error, g.phot_bp_mean_flux_over_error, g.phot_rp_mean_flux_over_error, g.phot_bp_rp_excess_factor,
    g.ruwe, g.ipd_frac_multi_peak, g.ipd_gof_harmonic_amplitude, g.non_single_star, g.has_xp_continuous,
    sp.v_jkc_mag, sp.v_jkc_flux_error, sp.v_jkc_flux, sp.r_jkc_mag, sp.i_jkc_mag, sp.b_jkc_mag, sp.g_sdss_mag, sp.r_sdss_mag, sp.i_sdss_mag, sp.z_sdss_mag, sp.y_ps1_mag,
    sp.i_jkc_flux, sp.i_jkc_flux_error, sp.r_jkc_flux, sp.r_jkc_flux_error, sp.z_sdss_flux, sp.z_sdss_flux_error,
    tm.j_m, tm.h_m, tm.ks_m, tm.j_msigcom, tm.h_msigcom, tm.ks_msigcom, tm.ph_qual,
    aw.w1mpro, aw.w1mpro_error, aw.w2mpro, aw.w2mpro_error, aw.w3mpro, aw.w3mpro_error, aw.cc_flags, aw.ph_qual AS wise_ph_qual
    FROM gaiadr3.gaia_source AS g
    LEFT OUTER JOIN gaiadr3.synthetic_photometry_gspc AS sp ON sp.source_id = g.source_id
    LEFT OUTER JOIN gaiadr3.tmass_psc_xsc_best_neighbour AS xm ON xm.source_id = g.source_id
    LEFT OUTER JOIN gaiadr3.tmass_psc_xsc_join AS xj ON xj.clean_tmass_psc_xsc_oid = xm.clean_tmass_psc_xsc_oid
    LEFT OUTER JOIN gaiadr1.tmass_original_valid AS tm ON xj.original_psc_source_id = tm.designation
    LEFT OUTER JOIN gaiadr3.allwise_best_neighbour AS xa ON xa.source_id = g.source_id
    LEFT OUTER JOIN gaiadr1.allwise_original_valid AS aw ON aw.allwise_oid = xa.allwise_oid
    WHERE g.source_id IN ({",".join(str(i) for i in chunk)})"""
    t = Gaia.launch_job_async(q).get_results().to_pandas()
    print(k, len(t), flush=True)
    out.append(t)
t = pd.concat(out)
t.to_csv(OUT+"cal_phot.csv", index=False)
print("done", len(t))
