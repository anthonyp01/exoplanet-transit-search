import os, numpy as np
from astroquery.gaia import Gaia
OUT = os.path.dirname(os.path.abspath(__file__))
Gaia.ROW_LIMIT = -1
q1 = """SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe, ipd_frac_multi_peak, ipd_gof_harmonic_amplitude,
ipd_frac_odd_win, astrometric_excess_noise, astrometric_excess_noise_sig, duplicated_source, phot_bp_rp_excess_factor, visibility_periods_used,
astrometric_params_solved, non_single_star,
DISTANCE(POINT(ra,dec), POINT(266.959762, 71.930618))*3600 AS sep
FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE(266.959762, 71.930618, 60/3600.))"""
t = Gaia.launch_job(q1).get_results().to_pandas().sort_values("sep")
print(t.to_string()); t.to_csv(os.path.join(OUT, "gaia_field60.csv"), index=False)
q2 = """SELECT a.source_id AS sid1, a.phot_g_mean_mag AS g1, b.source_id AS sid2, b.phot_g_mean_mag AS g2, b.astrometric_params_solved AS aps2,
DISTANCE(POINT(a.ra,a.dec), POINT(b.ra,b.dec))*3600 AS sep
FROM gaiadr3.gaia_source AS a JOIN gaiadr3.gaia_source AS b
ON 1=CONTAINS(POINT(b.ra,b.dec), CIRCLE(a.ra,a.dec, 4.0/3600.))
WHERE 1=CONTAINS(POINT(a.ra,a.dec), CIRCLE(266.96, 71.93, 3.0)) AND a.phot_g_mean_mag BETWEEN 15.5 AND 17.0 AND a.source_id != b.source_id"""
j = Gaia.launch_job_async(q2)
p = j.get_results().to_pandas()
p.to_csv(os.path.join(OUT, "gaia_pairs.csv"), index=False)
print("pairs:", len(p))
