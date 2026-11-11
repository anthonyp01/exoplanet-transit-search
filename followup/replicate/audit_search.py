"""Part B audit: exercise the PROJECT search code (imported read-only) on
 (1) the real TARS data for this star (re-downloaded), (2) injection with known ephemeris into white noise
 with the real time sampling, (3) pure-noise nulls.  Checks phase/epoch conventions, depth bias, false alarms."""
import os, sys, json, time
import numpy as np
PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from load_tars import load_tars
os.environ["NUMBA_CACHE_DIR"] = os.path.join(HERE, "numba_cache")   # keep numba cache out of the read-only project dir
sys.path.insert(1, PROJ)
import tars_hunt as th
import batman
rows = load_tars()
t = np.concatenate([r[1] for r in rows]); f = np.concatenate([r[2] for r in rows])
s = np.concatenate([np.full(r[1].size, r[0]["sector"], np.int16) for r in rows])
rot = np.array([[r[0]["sector"], r[0]["per1"], r[0]["snr1"]] for r in rows], float)
exps = {r[0]["sector"]: r[0]["exptime"] for r in rows}
rho = 0.347 / 0.362 ** 3
def run(tt, ff, ss, label):
    t1 = time.time()
    d = th.prep(tt, ff, ss, rot=rot)
    Ts = max(np.ptp(d["t"][d["season"] == k]) for k in np.unique(d["season"]))
    periods = th.period_grid(Ts)
    peaks, spec, z = th.search_star(d, periods, rho=rho, prot=np.nan, n_peaks=3)
    p = peaks[0]
    print(f"[{label}] {time.time()-t1:.0f}s  top: P={p['P']:.6f} t0={p['t0']:.5f} dur={p['dur']*24:.2f}h depth={p['depth']*1e3:.2f}ppt "
          f"snr_coh={p['snr_coh']:.1f} z={p['z']:.1f} n_tr={p['n_tr']} oddeven={p['oddeven_sig']:.2f} sec_snr={p['sec_snr']:.2f}; "
          f"2nd: P={peaks[1]['P']:.4f} snr={peaks[1]['snr_coh']:.1f} z={peaks[1]['z']:.1f}", flush=True)
    return d, peaks
out = {}
# (1) real data through the project pipeline
d_real, pk = run(t, f, s, "real TARS data, project code")
out["real"] = pk[0]
# (2) injection: white noise with each sector's real point-to-point scatter + batman transit with known ephemeris
rng = np.random.default_rng(42)
Pinj, T0inj = 10.0468, 3343.7340
def inject(depth_scale=1.0, with_transit=True, seed=0):
    rng = np.random.default_rng(seed)
    fl = np.empty_like(f)
    for r in rows:
        m = s == r[0]["sector"]
        sig = 1.4826 * np.median(np.abs(np.diff(r[2]))) / np.sqrt(2)
        fl[m] = 1 + sig * rng.standard_normal(m.sum())
        if with_transit:
            p = batman.TransitParams()
            p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w, p.u, p.limb_dark = T0inj, Pinj, 0.0925 * np.sqrt(depth_scale), 38.0, np.degrees(np.arccos(0.61 / 38.0)), 0., 90., [0.2, 0.4], "quadratic"
            ex = r[0]["exptime"]
            mdl = batman.TransitModel(p, t[m], supersample_factor=max(1, int(ex // 60)), exp_time=ex / 86400)
            fl[m] *= mdl.light_curve(p)
    return fl
for seed in (1, 2):
    d, pk = run(t, inject(seed=seed), s, f"injected P={Pinj} T0={T0inj}, seed {seed}")
    p = pk[0]
    n = np.round((T0inj - p["t0"]) / p["P"])
    print(f"    -> recovered t0 propagated to injected epoch: {p['t0'] + n * p['P']:.5f} (injected {T0inj}; "
          f"diff {(p['t0'] + n * p['P'] - T0inj) * 1440:+.1f} min), dP={p['P']-Pinj:+.6f}", flush=True)
    out[f"inj{seed}"] = p
# (3) nulls
for seed in (11, 12, 13):
    d, pk = run(t, inject(with_transit=False, seed=seed), s, f"null (white noise), seed {seed}")
    out[f"null{seed}"] = pk[0]
json.dump(out, open(os.path.join(HERE, "audit_search.json"), "w"), indent=1, default=float)
