import os, json, glob, numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))
NB = 233212124
FPS = ["EB","EBx2P","PEB","PEBx2P","STP","SEB","SEBx2P","DEB","DEBx2P","BTP","BEB","BEBx2P"]
def norm(lnZ):
    lnZ = np.asarray(lnZ, float); m = np.nanmax(lnZ[np.isfinite(lnZ)])
    z = np.exp(lnZ - m); z[~np.isfinite(z)] = 0; return z/z.sum()
def stats(r, drop_nb=False, drop_allN=False, mult=None, drop=()):
    sc = np.array(r["scenario"]); ids = np.array(r["ID"]); lnZ = np.array(r["lnZ"], float).copy()
    idx = np.arange(len(sc))
    keep = np.ones(len(sc), bool)
    isN = idx >= 15
    if drop_allN: keep &= ~isN
    if drop_nb: keep &= ~(isN & (ids == NB))
    for d in drop: keep &= (sc != d)
    if mult:
        for s, k in mult.items(): lnZ[sc == s] += np.log(k)
    lnZ[~keep] = -np.inf
    p = norm(lnZ)
    fpp = 1 - (p[0] + p[3] + p[9])
    nfpp = p[15:].sum()
    return fpp, nfpp, {s: float(p[sc == s][:1].sum() if s in sc[:15] else 0) for s in sc[:15]}, p
runs = {}
for f in sorted(glob.glob(os.path.join(OUT, "runs", "*.json"))):
    r = json.load(open(f)); runs.setdefault(os.path.basename(f).rsplit("_", 1)[0], []).append(r)
summary = {}
for v, rs in runs.items():
    out = {}
    for lab, kw in [("raw", {}), ("no_TIC233212124", dict(drop_nb=True)), ("no_nearby_all", dict(drop_allN=True))]:
        F = np.array([stats(r, **kw)[0] for r in rs]); NF = np.array([stats(r, **kw)[1] for r in rs])
        out[lab] = dict(FPP_mean=F.mean(), FPP_std=F.std(ddof=1) if len(F) > 1 else 0, NFPP_mean=NF.mean(), NFPP_std=NF.std(ddof=1) if len(NF) > 1 else 0, FPP_all=list(np.round(F, 5)), NFPP_all=list(np.round(NF, 5)))
    br = np.array([[stats(r, drop_allN=True)[2][s] for s in rs[0]["scenario"][:15]] for r in rs])
    out["breakdown_noN"] = {s: (float(br[:, i].mean()), float(br[:, i].std(ddof=1)) if len(rs) > 1 else 0.0) for i, s in enumerate(rs[0]["scenario"][:15])}
    # raw N-scenario breakdown by star
    Nb = {}
    for r in rs:
        p = norm(r["lnZ"])
        for i in range(15, len(p)):
            key = f'{r["scenario"][i]}_{r["ID"][i]}'; Nb.setdefault(key, []).append(p[i])
    out["raw_nearby_breakdown"] = {k: float(np.mean(v)) for k, v in Nb.items()}
    out["best_Rp_TP"] = float(np.mean([r["R_p"][0] for r in rs])); out["best_Rp_PTP"] = float(np.mean([r["R_p"][3] for r in rs])); out["best_Rp_STP"] = float(np.mean([r["R_p"][6] for r in rs]))
    out["runtime_s"] = float(np.mean([r["runtime_s"] for r in rs])); out["n_runs"] = len(rs)
    summary[v] = out
# (c1) STP-prior / companion-prior multipliers on variants a and b (all nearby scenarios removed)
for v in [x for x in ("a", "b") if x in runs]:
    rows = []
    for k in [1, 2, 3, 5, 10, 20, 30, 100]:
        f_stp = np.array([stats(r, drop_allN=True, mult={"STP": k})[0] for r in runs[v]])
        f_all = np.array([stats(r, drop_allN=True, mult={s: k for s in ["PTP","PEB","PEBx2P","STP","SEB","SEBx2P"]})[0] for r in runs[v]])
        rows.append(dict(k=k, FPP_STPx=f_stp.mean(), FPP_STPx_std=f_stp.std(ddof=1), FPP_allcompx=f_all.mean(), FPP_allcompx_std=f_all.std(ddof=1)))
    summary[v]["prior_multiplier_scan_noN"] = rows
# (c2) twin world: TP/EB/EBx2P impossible
if "twin" in runs:
    tw = []
    for r in runs["twin"]:
        fpp, nfpp, br, p = stats(r, drop_allN=True, drop=("TP", "EB", "EBx2P"))
        planet_either = br["PTP"] + br["STP"] + br["DTP"] + br["BTP"]
        tw.append((fpp, planet_either, 1 - planet_either, br["PTP"], br["STP"], br["PEB"] + br["PEBx2P"] + br["SEB"] + br["SEBx2P"]))
    tw = np.array(tw)
    summary["twin_world"] = dict(FPP_triceratops_def=(tw[:, 0].mean(), tw[:, 0].std(ddof=1)), P_planet_either_star=(tw[:, 1].mean(), tw[:, 1].std(ddof=1)),
                                 P_not_planet=(tw[:, 2].mean(), tw[:, 2].std(ddof=1)), PTP=(tw[:, 3].mean(),), STP=(tw[:, 4].mean(),), bound_EBs=(tw[:, 5].mean(),))
    # mixture with the single-star world (variant b), weighting worlds by prior p x evidence
    if "b" in runs:
        mix = []
        for p_tw in [0.05, 0.1, 0.25, 0.5, 0.75]:
            vals = []
            for rb, rt in zip(runs["b"], runs["twin"]):
                sc = np.array(rb["scenario"][:15])
                zb = np.exp(np.array(rb["lnZ"][:15]) - 0.0); zt = np.exp(np.array(rt["lnZ"][:15]) - 0.0)
                zt = np.where(np.isin(sc, ["TP", "EB", "EBx2P"]), 0.0, zt)
                zb = np.nan_to_num(zb); zt = np.nan_to_num(zt)
                Zb, Zt = zb.sum(), zt.sum()
                post_tw = p_tw*Zt/(p_tw*Zt + (1 - p_tw)*Zb)
                pb = zb/Zb; pt = zt/Zt
                comb = (1 - post_tw)*pb + post_tw*pt
                vals.append((1 - (comb[0] + comb[3] + comb[9]), post_tw, 1 - (comb[0] + comb[3] + comb[9] + comb[6] + comb[12])))
            vals = np.array(vals)
            mix.append(dict(p_twin_prior=p_tw, p_twin_post=vals[:, 1].mean(), FPP=vals[:, 0].mean(), FPP_std=vals[:, 0].std(ddof=1), P_not_planet=vals[:, 2].mean()))
        summary["mixture_b_twin_noN"] = mix
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
def pr(x): print(json.dumps(x, indent=1, default=lambda o: round(float(o), 5)))
for v in summary:
    print("=====", v)
    pr({k: val for k, val in summary[v].items()} if isinstance(summary[v], dict) else summary[v])
# pooled-evidence estimate (average Z over runs = one run with N x n_runs draws)
print("===== pooled evidences (all nearby scenarios removed / raw)")
pooled = {}
for v, rs in runs.items():
    L = np.array([r["lnZ"] for r in rs], float)
    m = np.nanmax(np.where(np.isfinite(L), L, -np.inf))
    Zm = np.nanmean(np.exp(L - m), axis=0)
    lnZp = np.log(np.where(Zm > 0, Zm, 1e-300)) + m
    rp = dict(rs[0]); rp["lnZ"] = list(lnZp)
    f_raw, nf_raw, _, _ = stats(rp)
    f0, _, br, _ = stats(rp, drop_allN=True)
    # bootstrap over runs for the pooled estimate
    bs = []
    rng = np.random.default_rng(0)
    for _ in range(300):
        ii = rng.integers(0, len(rs), len(rs))
        Zb = np.nanmean(np.exp(L[ii] - m), axis=0); rb = dict(rs[0]); rb["lnZ"] = list(np.log(np.where(Zb > 0, Zb, 1e-300)) + m)
        bs.append(stats(rb, drop_allN=True)[0])
    pooled[v] = dict(n_runs=len(rs), FPP_raw=f_raw, NFPP_raw=nf_raw, FPP_noN=f0, FPP_noN_boot16_84=list(np.percentile(bs, [16, 84])),
                     top=sorted([(k, round(x, 4)) for k, x in br.items() if x > 0.002], key=lambda z: -z[1]))
    print(v, json.dumps(pooled[v], default=float))
json.dump(pooled, open(os.path.join(OUT, "summary_pooled.json"), "w"), indent=1, default=float)
