"""Blind astropy BoxLeastSquares search, 0.5-60 d, on my own detrended TARS light curve."""
import os, sys, time
import numpy as np
from multiprocessing import Pool
from astropy.timeseries import BoxLeastSquares
OUT = os.path.dirname(os.path.abspath(__file__))
tag = sys.argv[1] if len(sys.argv) > 1 else "tars"
src = sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUT, "tars_detrended.npz")
nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 4
z = np.load(src)
t, y, dy = z["t"], z["y"], z["dy"]
T = t.max() - t.min()
DUR = np.array([0.025, 0.035, 0.05, 0.065, 0.085, 0.11, 0.14, 0.18, 0.23])
# frequency grid: timing drift over the full baseline <= Dmin(P)/3, Dmin = 0.025 P^(1/3) d
fmin, fmax = 1 / 60.0, 1 / 0.5
f = [fmin]
while f[-1] < fmax:
    f.append(f[-1] + 0.025 * f[-1] ** (2 / 3) / (3 * T))
freq = np.array(f)
periods = np.sort(1 / freq)
print(f"{tag}: {t.size} points, baseline {T:.1f} d, {periods.size} trial periods", flush=True)

def run(chunk):
    bls = BoxLeastSquares(t, y, dy)
    r = bls.power(chunk, DUR, objective="likelihood", oversample=5)
    return np.array(r.power), np.array(r.depth), np.array(r.duration), np.array(r.transit_time), np.array(r.depth_snr)

if __name__ == "__main__":
    t0 = time.time()
    chunks = np.array_split(periods, 64)
    with Pool(nproc) as p:
        res = p.map(run, chunks)
    pw, dep, dur, tt, snr = [np.concatenate([r[i] for r in res]) for i in range(5)]
    print(f"BLS done in {time.time() - t0:.0f} s", flush=True)
    np.savez(os.path.join(OUT, f"bls_{tag}.npz"), periods=periods, power=pw, depth=dep, duration=dur, t0=tt, snr=snr)
