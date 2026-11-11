import os, time
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
import numpy as np, mp
t0 = time.time()
secs = mp.load_tars()
print("sectors", len(secs), "raw points", sum(s[1].size for s in secs), f"{time.time()-t0:.1f}s")
t0 = time.time()
d_un = mp.prep(secs, window=0.5, mask_known=False)
print("prep unmasked", d_un["t"].size, f"{time.time()-t0:.1f}s")
T = np.ptp(d_un["t"])
print("baseline", T, "seasons", np.unique(d_un["season"]))
for s in np.unique(d_un["season"]):
    m = d_un["season"] == s
    print(" season", s, d_un["t"][m].min().round(1), d_un["t"][m].max().round(1), m.sum(), "sectors", np.unique(d_un["sector"][m]))
# narrow BLS around the known period to validate
per = np.linspace(10.03, 10.06, 3000)
t0 = time.time()
r = mp.run_bls(d_un, per)
print("narrow bls", f"{time.time()-t0:.1f}s (incl compile)")
i = np.argmax(r["snr"])
print("best", r["P"][i], r["snr"][i], r["dur"][i]*24, r["depth"][i]*1e3, r["tc"][i])
v = mp.vet(d_un, r["P"][i], r["tc"][i], r["dur"][i])
print({k: (round(v[k],3) if isinstance(v[k], float) else v[k]) for k in v if k != "seasons"})
# timing test of full grid on a subset
pg = mp.period_grid(T)
print("full grid size", pg.size)
sub = pg[::50]
t0 = time.time()
r = mp.run_bls(d_un, sub)
dt = time.time()-t0
print(f"subset {sub.size} periods: {dt:.1f}s -> full est {dt*50:.0f}s")
np.save("d_un_t.npy", d_un["t"])
