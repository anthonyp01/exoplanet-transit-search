"""Cross-match target single-event candidates with comparison stars (common-mode test),
and compare dip/bump tails target vs comparison stars."""
import glob
import pickle

import numpy as np

import mono

tgt = pickle.load(open("mono_target.pkl", "rb"))
comps = {f[5:-4]: pickle.load(open(f, "rb")) for f in sorted(glob.glob("mono_c*.pkl"))}
print("comparison stars:", list(comps))


def lookup(res, Dh, tc, kind="dip"):
    for D_, name, tcs, snrA, dep, snrB, depB, beta in res:
        if D_ == Dh and name == kind:
            j = np.argmin(np.abs(tcs - tc))
            if abs(tcs[j] - tc) < Dh / 24 / 3 and np.isfinite(snrA[j]):
                return snrA[j], snrB[j], dep[j] * 1e3
    return np.nan, np.nan, np.nan


# tails: counts above thresholds, per star, both signs, method A and B
print("\ncounts of distinct events above threshold  [A: local-quadratic on raw flux | B: biweight-1d box]")
print(f"{'star':>12s} {'dipA>6':>7s} {'bumpA>6':>8s} {'dipA>7':>7s} {'bumpA>7':>8s} {'dipB>6':>7s} {'bumpB>6':>8s} {'dipB>7':>7s} {'bumpB>7':>8s}  max dipA/B")
for name, m in [("target", tgt)] + list(comps.items()):
    row = []
    for meth in ("A", "B"):
        for thr in (6, 7):
            for kind in ("dip", "bump"):
                row.append(len(mono.events(m["res"], thr, kind, meth)))
    evA = mono.events(m["res"], 4, "dip", "A")
    evB = mono.events(m["res"], 4, "dip", "B")
    print(f"{name:>12s} {row[0]:7d} {row[1]:8d} {row[2]:7d} {row[3]:8d} {row[4]:7d} {row[5]:8d} {row[6]:7d} {row[7]:8d}  "
          f"{evA[0][2] if evA else np.nan:5.2f}/{evB[0][4] if evB else np.nan:5.2f}")

# target events, requiring both methods to agree (A>6 and B>4.5) or A>7
print("\ntarget dip events with S/N_A > 6: comparison-star S/N at the same epoch and duration")
evs = mono.events(tgt["res"], 6.0, "dip", "A")
for e in evs:
    tc, Dh, sA, dA, sB, dB = e
    cs = [lookup(c["res"], Dh, tc) for c in comps.values()]
    csA = np.array([c[0] for c in cs])
    ncomm = np.sum(csA > 3)
    sec = tgt["sector"][np.argmin(np.abs(tgt["t"] - tc))]
    # distance to nearest data gap > 0.2 d in the target data
    t = tgt["t"]
    gi = np.where(np.diff(t) > 0.2)[0]
    edges = np.r_[t[0], t[gi], t[gi + 1], t[-1]]
    dgap = np.min(np.abs(edges - tc))
    flag = "COMMON-MODE" if ncomm >= 2 else ""
    print(f"  tc={tc:9.3f} S{sec:<3d} D={Dh:4.1f}h  A={sA:5.2f} ({dA:5.1f} ppt)  B={sB:5.2f} ({dB:5.1f} ppt)  gap-dist={dgap:5.2f} d  "
          f"comps A: {' '.join(f'{x:5.1f}' for x in csA)}  n(>3)={ncomm} {flag}")
