import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from astroquery.gaia import Gaia
import os; OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
q = """SELECT g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag,
g.bp_rp, g.ruwe, g.ipd_frac_multi_peak, g.ipd_gof_harmonic_amplitude, g.non_single_star, g.phot_bp_rp_excess_factor,
g.astrometric_excess_noise, g.b,
ap.classprob_dsc_specmod_binarystar, ap.classprob_dsc_combmod_binarystar, ap.teff_gspphot, ap.azero_gspphot, ap.mh_gspphot,
ap.teff_msc1, ap.teff_msc2, ap.distance_msc, ap.logposterior_msc, ap.logposterior_gspphot,
tm.j_m, tm.h_m, tm.ks_m, tm.j_msigcom, tm.h_msigcom, tm.ks_msigcom, tm.ph_qual
FROM gaiadr3.gaia_source AS g
JOIN gaiadr3.astrophysical_parameters AS ap USING (source_id)
JOIN gaiadr3.tmass_psc_xsc_best_neighbour AS xm USING (source_id)
JOIN gaiadr3.tmass_psc_xsc_join AS xj USING (clean_tmass_psc_xsc_oid)
JOIN gaiadr1.tmass_original_valid AS tm ON xj.original_psc_source_id = tm.designation
WHERE g.parallax > 8 AND g.parallax_over_error > 20 AND g.bp_rp BETWEEN 2.55 AND 2.97
AND g.phot_g_mean_mag < 17.65"""
j = Gaia.launch_job_async(q)
t = j.get_results().to_pandas()
t.to_csv(OUT+"field_ref.csv", index=False)
print(len(t))
