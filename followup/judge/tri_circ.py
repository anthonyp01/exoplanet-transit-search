"""Re-run TRICERATOPS (validate lens setup, variant b) with binary orbits forced circular.
Rationale: TRICERATOPS' x2P scenarios model only the primary eclipse at 2P but draw eccentric
orbits; an eccentric 20.09-d EB would put its secondary off phase 0.5 and change its impact
parameter/depth, which the strictly periodic, equal-depth odd/even transits do not allow.
Output: lnZ per scenario with e_binary = 0, to compare with validate/runs/b_*.json."""
import os, sys, json, pickle, time, numpy as np, warnings
warnings.filterwarnings("ignore")
VAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "validate")
OUT = os.path.dirname(os.path.abspath(__file__))
seed = int(sys.argv[1]); N = int(float(sys.argv[2])) if len(sys.argv) > 2 else 1000000
np.random.seed(seed)
import triceratops.marginal_likelihoods as ml
_orig = ml.sample_ecc
def sample_ecc_circ(x, planet, P_orb):
    if planet:
        return _orig(x, planet, P_orb)
    return np.zeros(len(x))
ml.sample_ecc = sample_ecc_circ
os.chdir(VAL)
t = pickle.load(open("tri_target.pkl", "rb"))
lc = np.loadtxt("folded_binned_tars_le10min.csv", delimiter=",", skiprows=1)
time_, flux, ferr = lc[:, 0], lc[:, 1], float(np.median(lc[:, 2]))
cc = os.path.join(VAL, "gaia_cc_T.csv")
t0 = time.time()
t.calc_probs(time=time_, flux_0=flux, flux_err_0=ferr, P_orb=10.046776, contrast_curve_file=cc, filt="TESS",
             N=N, parallel=True, exptime=10/1440, nsamples=20, dilution_corrected=False, verbose=0)
res = dict(variant="b_circ", seed=seed, N=N, runtime_s=time.time() - t0, FPP=float(t.FPP), NFPP=float(t.NFPP),
           scenario=list(map(str, t.probs.scenario.values)), ID=list(map(int, t.probs.ID.values)),
           prob=list(map(float, t.probs.prob.values)), lnZ=list(map(float, t.lnZ)),
           R_p=list(map(float, t.probs.R_p.values)), b=list(map(float, t.probs.b.values)))
json.dump(res, open(os.path.join(OUT, "runs", f"bcirc_{seed}.json"), "w"), indent=0)
print("seed", seed, "FPP", t.FPP, "NFPP", t.NFPP, "time", round(time.time() - t0, 1), flush=True)
