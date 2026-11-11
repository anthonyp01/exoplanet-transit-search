"""Top BLS peaks per detrending; cross-match; vet; null (bump) statistics."""
import pickle
import sys

import numpy as np

import mp

tags = sys.argv[1:] or ["tars_biweight_0.5", "tars_rspline_0.5", "tars_biweight_0.75", "qlp_biweight_0.5"]
R, D = {}, {}
for tg in tags:
    try:
        R[tg] = np.load(f"bls_{tg}.npz")
        D[tg] = pickle.load(open(f"prep_{tg}.pkl", "rb"))
    except FileNotFoundError:
        pass

summary = {}
for tg, r in R.items():
    P, snr, snrp = r["P"], r["snr"], r["snrp"]
    d = D[tg]
    wm = np.sum(d["w"] * d["y"]) / np.sum(d["w"])
    print(f"\n=== {tg}: N={d['t'].size}, weighted-mean resid {wm*1e3:+.3f} ppt; max dip S/N {snr.max():.2f}, max bump S/N {snrp.max():.2f}")
    for lo, hi in [(0.3, 1), (1, 3), (3, 10), (10, 30), (30, 150)]:
        m = (P >= lo) & (P < hi)
        print(f"   P {lo:>4}-{hi:<4}: max dip {snr[m].max():5.2f} (P={P[m][np.argmax(snr[m])]:.4f})  median {np.median(snr[m]):4.2f} | max bump {snrp[m].max():5.2f}")
    # z-normalised spectrum (local median/scatter in log P) for ranking
    z = mp.normalise(snr, P)
    zp = mp.normalise(snrp, P)
    print(f"   z-score: max dip {z.max():.2f}, max bump {zp.max():.2f}")
    pk = mp.top_peaks(snr, P, n=8, excl=0.002)
    rows = []
    for i in pk:
        v = mp.vet(d, P[i], r["tc"][i], r["dur"][i])
        rows.append(v)
        print(f"   P={P[i]:10.5f} S/N={snr[i]:5.2f} z={z[i]:4.1f} dur={r['dur'][i]*24:4.2f}h depth={v['depth_ppt']:5.2f}ppt "
              f"beta={v['beta']:.2f} ntr={v['n_tr']:4d} maxfrac={v.get('max_single_frac', np.nan):.2f} "
              f"o/e={v['oddeven_sig']:.1f}s sec={v['sec_snr']:+.1f}s seasChi2={v.get('season_chi2_dof', np.nan):.1f} "
              f"durRatio={v['dur_ratio']:.2f} {mp.alias_notes(P[i])}")
        print("        seasons:", [(int(s[0]), round(s[1], 2), round(s[2], 2)) for s in v["seasons"]])
    summary[tg] = rows

# cross-match top-20 peaks between detrendings (same period within 0.1% and same phase within 1 dur)
print("\n=== cross-match of top-20 peaks (S/N) between detrendings")
tops = {tg: [(R[tg]["P"][i], R[tg]["tc"][i], R[tg]["dur"][i], R[tg]["snr"][i]) for i in mp.top_peaks(R[tg]["snr"], R[tg]["P"], n=20)] for tg in R}
for tg in tops:
    for (P, tc, du, s) in tops[tg][:20]:
        hits = []
        for tg2 in tops:
            if tg2 == tg:
                continue
            r2 = R[tg2]
            j = np.argmin(np.abs(r2["P"] - P))
            win = np.abs(r2["P"] / P - 1) < 0.001
            if win.any():
                k = np.where(win)[0][np.argmax(r2["snr"][win])]
                dph = ((r2["tc"][k] - tc) / P + 0.5) % 1 - 0.5
                hits.append(f"{tg2}:{r2['snr'][k]:.1f}{'*' if abs(dph*P) < du else ''}")
        print(f"  {tg:18s} P={P:10.5f} S/N={s:5.2f}  -> " + " ".join(hits))
pickle.dump(summary, open("peaks_summary.pkl", "wb"))
