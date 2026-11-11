import os, sys, json, pickle, time, numpy as np, warnings
warnings.filterwarnings("ignore")
OUT = os.path.dirname(os.path.abspath(__file__)); os.chdir(OUT)
variant, seed = sys.argv[1], int(sys.argv[2])
N = int(float(sys.argv[3])) if len(sys.argv) > 3 else 1000000
np.random.seed(seed)
import triceratops.marginal_likelihoods as ml
t = pickle.load(open("tri_target.pkl", "rb"))
lc = np.loadtxt("folded_binned_tars_le10min.csv", delimiter=",", skiprows=1)
time_, flux, ferr = lc[:, 0], lc[:, 1], float(np.median(lc[:, 2]))
cc = None
if variant in ("b", "twin"):
    cc = os.path.join(OUT, "gaia_cc_T.csv")
if variant == "twin":
    # host is an unresolved near-twin binary: each star ~0.27 Msun, 0.28 Rsun (M_K 0.75 mag fainter than combined);
    # companion certainly present (prior = 1) with q ~ U(0.85, 1.0)
    t.stars.loc[0, "mass"] = 0.27; t.stars.loc[0, "rad"] = 0.28
    ml.sample_q_companion = lambda x, M_s: 0.85 + 0.15*x
    ml.lnprior_bound_TP = lambda M_s, plx, seps: np.zeros(len(seps))
    ml.lnprior_bound_EB = lambda M_s, plx, seps: np.zeros(len(seps))
    cc = None
t0 = time.time()
t.calc_probs(time=time_, flux_0=flux, flux_err_0=ferr, P_orb=10.046776, contrast_curve_file=cc, filt="TESS",
             N=N, parallel=True, exptime=10/1440, nsamples=20, dilution_corrected=True, verbose=0)
res = dict(variant=variant, seed=seed, N=N, runtime_s=time.time() - t0, FPP=float(t.FPP), NFPP=float(t.NFPP),
           scenario=list(map(str, t.probs.scenario.values)), ID=list(map(int, t.probs.ID.values)),
           prob=list(map(float, t.probs.prob.values)), lnZ=list(map(float, t.lnZ)),
           R_p=list(map(float, t.probs.R_p.values)), b=list(map(float, t.probs.b.values)),
           M_s=list(map(float, t.probs.M_s.values)), R_s=list(map(float, t.probs.R_s.values)))
json.dump(res, open(os.path.join(OUT, "runs", f"{variant}dc_{seed}.json"), "w"), indent=0)
print(variant, seed, "FPP", t.FPP, "NFPP", t.NFPP, "time", round(time.time() - t0, 1), flush=True)
