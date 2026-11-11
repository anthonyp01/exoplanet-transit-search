"""Catalogue cross-matches and diagnostic plots for candidate signals.

usage: python vet.py candidates.csv plot_dir [tic ...]
Writes <plot_dir>/TIC<id>_P<period>.png and prints catalogue matches for each candidate.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord

import tars_hunt as th

warnings.filterwarnings("ignore")

# name: (VizieR table, search radius in arcsec)
CATALOGS = {
    "VSX": ("B/vsx/vsx", 60),
    "Gaia DR3 eclipsing binaries": ("I/358/veb", 30),
    "Gaia DR3 variable classification": ("I/358/vclassre", 30),
    "ASAS-SN variables": ("II/366/catalog", 60),
    "ZTF periodic variables": ("J/ApJS/249/18/table2", 30),
    "TESS EBs (Prsa+ 2022)": ("J/ApJS/258/16/tess-ebs", 60),
}


def catalog_matches(ra, dec):
    from astroquery.vizier import Vizier
    c = SkyCoord(ra * u.deg, dec * u.deg)
    v = Vizier(columns=["**", "+_r"], row_limit=50)
    found = {}
    for name, (cat, rad) in CATALOGS.items():
        try:
            r = v.query_region(c, radius=rad * u.arcsec, catalog=cat)
            if len(r):
                found[name] = r[0].to_pandas()
        except Exception as e:
            found[name] = f"query failed: {e}"
    return found


def neighbours(ra, dec, tmag, radius=126):
    """TIC stars within `radius` arcsec (6 TESS pixels) that are bright enough to matter."""
    from astroquery.mast import Catalogs
    t = Catalogs.query_region(SkyCoord(ra * u.deg, dec * u.deg), radius=radius * u.arcsec, catalog="TIC").to_pandas()
    t = t[t.dstArcSec > 1].sort_values("dstArcSec")
    t["dT"] = t.Tmag - tmag
    return t[t.dT < 5][["ID", "Tmag", "dT", "dstArcSec", "Teff", "rad", "objType"]]


def blend_depth(depth, dT):
    """Eclipse depth a neighbour dT mag fainter would need to mimic `depth` on the target."""
    return depth * (1 + 10 ** (0.4 * dT))


def depth_at_ephemeris(tic, P, t0, dur, authors=("QLP", "SPOC", "TESS-SPOC", "TARS")):
    """Download another star's TESS light curves and measure the box depth (and S/N)
    at the candidate's ephemeris. Returns (depth, err, n_in_transit, products used)."""
    import lightkurve as lk
    from wotan import flatten
    sr = lk.search_lightcurve(f"TIC {tic}", mission="TESS")
    if len(sr) == 0:
        return np.nan, np.nan, 0, ""
    sr = sr[np.isin(sr.table["author"], authors)]
    if len(sr) == 0:
        return np.nan, np.nan, 0, ""
    # one product per sector, preferring the authors in the given order
    rank = {a: i for i, a in enumerate(authors)}
    tab = sr.table.to_pandas()
    tab["rank"] = tab.author.map(rank)
    tab["sector"] = tab.mission.str.extract(r"(\d+)").astype(float)
    best = tab.sort_values("rank").drop_duplicates("sector").index
    Y, Wt, used = [], [], set()
    for i in best:
        try:
            lc = sr[int(i)].download(quality_bitmask="default").remove_nans().normalize()
        except Exception:
            continue
        t = lc.time.value
        f = np.asarray(lc.flux.value, float)
        if t.size < 100:
            continue
        flat = flatten(t, f, method="biweight", window_length=0.5, break_tolerance=0.25, edge_cutoff=0.1)
        ok = np.isfinite(flat)
        t, y = t[ok], flat[ok] - 1
        sig = th.mad_std(y)
        ph = ((t - t0) / P + 0.5) % 1 - 0.5
        m = np.abs(ph * P) < dur / 2
        Y.append(y[m])
        Wt.append(np.full(m.sum(), sig ** -2))
        used.add(tab.loc[i, "author"])
    if not Y or sum(len(y) for y in Y) == 0:
        return np.nan, np.nan, 0, ",".join(sorted(used))
    y, w = np.concatenate(Y), np.concatenate(Wt)
    dd, ee = th.box_depth(y, w, np.ones(y.size, bool))
    return dd, ee, y.size, ",".join(sorted(used))


def main():
    cand_path, plot_dir = sys.argv[1:3]
    os.makedirs(plot_dir, exist_ok=True)
    c = pd.read_csv(cand_path)
    if len(sys.argv) > 3:
        c = c[c.tic.isin([int(x) for x in sys.argv[3:]])]
    for _, r in c.iterrows():
        print(f"\n=== TIC {r.tic}  P={r.P:.5f} d  depth={r.depth * 1e3:.2f} ppt  S/N={r.snr_coh:.1f}  "
              f"Rp~{r.Rp_earth:.1f} Re  Tmag={r.Tmag:.2f}")
        for name, m in catalog_matches(r.ra, r.dec).items():
            if isinstance(m, str):
                print(f"  {name}: {m}")
                continue
            keep = [k for k in m.columns if k.lower() in ("_r", "name", "type", "period", "freq", "per", "otype",
                                                        "source", "class", "best_class_name", "id", "vartype",
                                                        "p", "dr3", "ticid", "tic")]
            print(f"  {name}: {len(m)} match(es)\n" + m[keep].head(5).to_string(index=False).replace("\n", "\n    "))
        nb = neighbours(r.ra, r.dec, r.Tmag)
        if len(nb):
            nb["depth_needed"] = blend_depth(r.depth, nb.dT)
            print("  neighbours within 126\" and < 5 mag fainter:\n    " +
                  nb.head(8).to_string(index=False, float_format=lambda v: f"{v:.3g}").replace("\n", "\n    "))
            # could any of them be the real source? measure their brightness at our transit times
            suspects = nb[(nb.depth_needed < 0.5) & (nb.dstArcSec < 90)].sort_values("depth_needed").head(3)
            for _, s in suspects.iterrows():
                dd, ee, n, used = depth_at_ephemeris(int(s.ID), r.P, r.t0, r.dur)
                verdict = ("no data" if not np.isfinite(dd) else
                           "SHOWS THE DIP - likely the real source" if dd > 3 * ee and dd > 0.3 * s.depth_needed else
                           "ruled out" if dd + 3 * ee < 0.3 * s.depth_needed else "inconclusive")
                print(f"  neighbour TIC {int(s.ID)} ({s.dstArcSec:.0f}\", dT={s.dT:+.2f}): depth at our ephemeris "
                      f"{dd * 1e3:.2f} +/- {ee * 1e3:.2f} ppt from {n} pts [{used}]; would need "
                      f"{s.depth_needed * 1e3:.1f} ppt -> {verdict}")
        else:
            print("  no TIC neighbours within 126\" brighter than target+5 mag")
        z = np.load(f"{th.DATA_DIR}/prep/{r.tic}.npz")
        d = {k: z[k] for k in ("t", "y", "w", "sector", "season")}
        Ts = max(np.ptp(d["t"][d["season"] == s]) for s in np.unique(d["season"]))
        periods = th.period_grid(Ts)
        rho = r.mass / r.rad ** 3 if np.isfinite(r.mass) and np.isfinite(r.rad) else np.nan
        spec = th.semicoherent(d, periods, th.dur_coeff(rho))
        title = (f"TIC {r.tic}  T={r.Tmag:.2f}  Teff={r.Teff:.0f} K  R*={r.rad:.2f}  |  P={r.P:.5f} d  "
                 f"depth={r.depth * 1e3:.2f} ppt  dur={r.dur * 24:.2f} h  S/N={r.snr_coh:.1f}  Rp~{r.Rp_earth:.1f} Re")
        th.plot_candidate(d, r.P, r.t0, r.dur, title, f"{plot_dir}/TIC{r.tic}_P{r.P:.4f}.png", spec, periods)


if __name__ == "__main__":
    main()
