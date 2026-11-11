"""Rank search results and select transit candidates.

usage: python triage.py results.jsonl targets.csv toi.csv ctoi.csv out.csv
"""
import json
import sys

import numpy as np
import pandas as pd

# Signal cuts (a peak must pass all of these to be a candidate)
MIN_SNR = 7.5          # coherent box S/N
MIN_Z = 8.0            # height above the local periodogram noise
MAX_SINE = 0.3         # sinusoid explains < 30% of the box's chi-square gain
MAX_DUR_RATIO = 1.6    # duration vs. central transit for the catalogued density
MAX_SINGLE = 0.35      # no single event carries > 35% of the S/N^2
MIN_TRANSITS = 3


def load(path):
    rows = []
    for line in open(path):
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        base = {k: v for k, v in r.items() if k != "peaks"}
        for k, p in enumerate(r["peaks"]):
            rows.append(dict(base, rank=k, **p))
    return pd.DataFrame(rows).fillna(np.nan)


def harmonic(p1, p2, tol=0.003, nmax=30):
    """True if p1/p2 is close to n or 1/n for n = 1..nmax (a strong signal also shows
    up at integer fractions and multiples of its period)."""
    q = p1 / p2
    return any(abs(q / n - 1) < tol or abs(q * n - 1) < tol for n in range(1, nmax + 1))


def select(df):
    df = df.copy()
    # a strong equal-depth dip at phase 0.5 means the real period is half
    df["true_P_half"] = (df.sec_snr > 0.6 * df.snr) & (df.sec_snr > 5)
    ok = ((df.snr_coh >= MIN_SNR) & (df.z >= MIN_Z) & (df.sine_ratio < MAX_SINE)
          & (df.dur_ratio < MAX_DUR_RATIO) & (df.max_single_frac < MAX_SINGLE) & (df.n_tr >= MIN_TRANSITS))
    c = df[ok].sort_values("snr_coh", ascending=False)
    # one entry per star per harmonic family (keep the strongest)
    keep = []
    for tic, g in c.groupby("tic", sort=False):
        chosen = []
        for i, r in g.iterrows():
            if not any(harmonic(r.P, g.loc[j, "P"]) for j in chosen):
                chosen.append(i)
        keep += chosen
    c = c.loc[keep].copy()
    # eclipsing-binary signs: odd/even depths differ (significantly and by > 10%),
    # or a secondary eclipse (significant and > 5% of the primary depth)
    oe_rel = (c.depth_odd - c.depth_even).abs() / c.depth
    c["flag_eb"] = ((c.oddeven_sig > 3) & (oe_rel > 0.1)) | \
                   ((c.sec_snr > 3) & (c.sec_depth / c.depth > 0.05) & ~c.true_P_half)
    c["flag_seasons"] = c.season_min_snr < 0.5
    return c.sort_values("snr_coh", ascending=False)


def shared_ephemeris(c, all_peaks, ptol=5e-4):
    """For each candidate, other stars whose peaks share period and transit phase."""
    out = []
    for _, r in c.iterrows():
        o = all_peaks[(all_peaks.tic != r.tic) & (abs(all_peaks.P / r.P - 1) < ptol)]
        ph = ((o.t0 - r.t0) / r.P + 0.5) % 1 - 0.5
        o = o[np.abs(ph * r.P) < r.dur]
        out.append(",".join(str(t) for t in sorted(set(o.tic))))
    return out


def main():
    res, targets, toi_path, ctoi_path, out = sys.argv[1:6]
    df = load(res)
    tg = pd.read_csv(targets).rename(columns={"ID": "tic"})
    c = select(df)
    c = c.merge(tg[["tic", "ra", "dec", "Tmag", "Teff", "rad", "mass", "d", "contratio"]], on="tic", how="left")
    c["Rp_earth"] = np.sqrt(np.clip(c.depth, 0, None)) * c.rad * 109.1
    toi = pd.read_csv(toi_path)
    ctoi = pd.read_csv(ctoi_path)
    c["known_toi"] = c.tic.map(toi.groupby("TIC ID")["TOI"].apply(lambda s: ",".join(map(str, s))))
    c["known_ctoi"] = c.tic.map(ctoi.groupby("TIC ID")["CTOI"].apply(lambda s: ",".join(map(str, s))))
    c["shared_with"] = shared_ephemeris(c, df[df.snr_coh > 5])
    cols = ["tic", "Tmag", "Teff", "rad", "mass", "P", "t0", "dur", "depth", "Rp_earth", "snr_coh", "z", "n_tr",
            "sine_ratio", "dur_ratio", "oddeven_sig", "sec_snr", "true_P_half", "season_min_snr",
            "season_chi2_dof", "max_single_frac", "prot_tars", "rot_harmonic", "flag_eb", "flag_seasons",
            "contratio", "known_toi", "known_ctoi", "shared_with", "ra", "dec"]
    c[cols].to_csv(out, index=False)
    n_ok = df.tic.nunique()
    print(f"{n_ok} stars searched; {len(c)} candidate signals on {c.tic.nunique()} stars")
    pd.set_option("display.width", 250)
    show = ["tic", "Tmag", "P", "dur", "depth", "Rp_earth", "snr_coh", "z", "n_tr", "sine_ratio", "dur_ratio",
            "oddeven_sig", "sec_snr", "true_P_half", "season_min_snr", "flag_eb", "known_toi", "known_ctoi", "shared_with"]
    print(c[show].head(60).to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
