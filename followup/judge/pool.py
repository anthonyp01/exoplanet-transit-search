import json, glob, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
def load(pattern):
    runs = [json.load(open(f)) for f in sorted(glob.glob(pattern))]
    labs = [f"{s}:{i}" for s, i in zip(runs[0]["scenario"], runs[0]["ID"])]
    L = np.array([r["lnZ"] for r in runs])
    return labs, L
labs, Ld = load(os.path.join(HERE, "..", "validate", "runs", "b_*.json"))
_, Lc = load(os.path.join(HERE, "runs", "bcirc_*.json"))
def pooled(L):
    mx = L.max()
    return np.log(np.mean(np.exp(L - mx), axis=0)) + mx
Zd, Zc = pooled(Ld), pooled(Lc)
print("%-22s %9s %9s %9s   (lnZ pooled; default %d runs, circular %d runs)" % ("scenario", "default", "circ", "diff", len(Ld), len(Lc)))
for l, a, b in zip(labs, Zd, Zc):
    print("%-22s %9.2f %9.2f %9.2f" % (l, a, b, b - a))
tgt = "233212125"
fp_sets = {}
def probs(lnZ, keep):
    z = np.exp(lnZ - lnZ[keep].max()); z[~keep] = 0
    return z / z.sum()
keep = np.array([not (l.startswith("N")) for l in labs])  # drop nearby-star scenarios (pixel localisation)
x2p = np.array([("x2P" in l) for l in labs])
planet = np.array([l.split(":")[0] in ("TP", "PTP", "DTP") for l in labs])
anyplanet = np.array([l.split(":")[0] in ("TP", "PTP", "DTP", "STP", "BTP") for l in labs])
out = {}
for fcirc in [1.0, 0.15, 0.05, 0.02]:
    lnZ = Zd.copy()
    lnZ[x2p] = Zc[x2p] + np.log(fcirc)     # x2P scenarios: only circular orbits are consistent with odd/even timing/depths
    p = probs(lnZ, keep)
    out[fcirc] = dict(zip(labs, p))
    print("\nf_circ=%.2f  FPP(TRICERATOPS def, no nearby)=%.4f  P(no planet anywhere)=%.4f" % (fcirc, 1 - p[planet].sum(), 1 - p[anyplanet].sum()))
    for i in np.argsort(-p)[:8]:
        print("   %-18s %.4f" % (labs[i], p[i]))
# SED twin constraint: EBx2P and PEBx2P need a q>=0.95 companion to the target => likelihood ratio <= 0.05
for fcirc in [0.15, 0.05]:
    for lr in [0.05, 0.2]:
        lnZ = Zd.copy(); lnZ[x2p] = Zc[x2p] + np.log(fcirc)
        for j, l in enumerate(labs):
            if l.split(":")[0] in ("EBx2P", "PEBx2P"): lnZ[j] += np.log(lr)
        p = probs(lnZ, keep)
        fps = [("%s %.4f" % (labs[i], p[i])) for i in np.argsort(-p) if not planet[i]][:4]
        print("f_circ=%.2f, SED LR(twin)=%.2f -> FPP=%.4f  P(no planet)=%.4f  top FP: %s" % (fcirc, lr, 1 - p[planet].sum(), 1 - p[anyplanet].sum(), ", ".join(fps)))
json.dump({str(k): v for k, v in out.items()}, open(os.path.join(HERE, "pooled_probs.json"), "w"), indent=1)
