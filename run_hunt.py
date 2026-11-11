"""Run the TARS transit search over a target list.

usage: python run_hunt.py targets.csv results.jsonl [n_search_workers] [n_fetch_workers]
targets.csv needs a column `ID` (TIC ID); rows are processed in file order.
Downloads run in their own processes ahead of the search. Results are appended
one JSON line per star, so the run can be stopped and resumed.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd

import tars_hunt as th

POOL = None


def init():
    global POOL
    POOL = ThreadPoolExecutor(8)


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def prep_path(tic):
    return f"{th.DATA_DIR}/prep/{tic}.npz"


def work_fetch(task):
    tic, files = task
    if os.path.exists(prep_path(tic)):
        return tic, "ok"
    try:
        raw = th.fetch(files, POOL)
        if raw is None:
            return tic, "nodata"
        d = th.prep(*raw[:3], rot=raw[3])
        if d is None:
            return tic, "noprep"
        tmp = prep_path(tic) + ".tmp.npz"          # write then rename, so a stop never leaves half a file
        np.savez(tmp, **d, rot=raw[3])
        os.replace(tmp, prep_path(tic))
        return tic, "ok"
    except Exception as e:
        return tic, f"fetch error: {e!r}"


def rotation_period(rot, min_snr=50):
    """Median TARS rotation period over sectors with a clear periodogram peak, and the
    fraction of those sectors agreeing with it to 10%."""
    good = rot[np.isfinite(rot[:, 1]) & (rot[:, 2] > min_snr)] if rot.size else rot
    if len(good) == 0:
        return np.nan, 0.0
    prot = np.median(good[:, 1])
    return prot, np.mean(np.abs(good[:, 1] / prot - 1) < 0.1)


def work_search(task):
    tic, rho = task
    t0 = time.time()
    try:
        z = np.load(prep_path(tic))
        d = {k: z[k] for k in ("t", "y", "w", "sector", "season")}
        prot, prot_frac = rotation_period(z["rot"])
        Ts = max(np.ptp(d["t"][d["season"] == s]) for s in np.unique(d["season"]))
        periods = th.period_grid(Ts)
        peaks, _, _ = th.search_star(d, periods, rho=rho, prot=prot)
        sig_hr = np.median(d["w"] ** -0.5) * np.sqrt(th.BIN * 24)   # typical 1-hour noise
        return clean(dict(tic=tic, status="ok", n_sec=len(np.unique(d["sector"])), n_pts=d["t"].size,
                          noise_1hr_ppt=1e3 * sig_hr, prot_tars=prot, prot_frac=prot_frac, rho=rho,
                          t_search=time.time() - t0, peaks=peaks))
    except Exception as e:
        return dict(tic=tic, status=f"search error: {e!r}")


def main():
    targets, out = sys.argv[1], sys.argv[2]
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    nf = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    os.makedirs(f"{th.DATA_DIR}/prep", exist_ok=True)
    tg = pd.read_csv(targets)
    tics = [int(x) for x in tg["ID"]]
    rho = dict(zip(tg["ID"].astype(int), tg["rho"] if "rho" in tg else np.full(len(tg), np.nan)))
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["tic"])
                except json.JSONDecodeError:      # partial last line from an interrupted run
                    pass
    cov_path = f"{th.DATA_DIR}/coverage.json"
    cov = json.load(open(cov_path)) if os.path.exists(cov_path) else {}
    missing = [t for t in tics if str(t) not in cov]
    if missing:
        print(f"coverage query for {len(missing)} stars...", flush=True)
        new = th.coverage(missing)
        cov.update({str(k): v for k, v in new.items()})
        cov.update({str(t): [] for t in missing if t not in new})
        json.dump(cov, open(cov_path, "w"))
    tasks = [(t, cov[str(t)]) for t in tics if t not in done and cov.get(str(t))]
    n = len(tasks)
    print(f"{n} stars to search ({len(done)} already done)", flush=True)
    t0 = time.time()
    state = dict(i=0)
    f = open(out, "a")

    def record(r):
        f.write(json.dumps(r) + "\n")
        f.flush()
        state["i"] += 1
        i = state["i"]
        if i % 25 == 0 or i == n:
            el = time.time() - t0
            print(f"{i}/{n} searched, {el / 60:.1f} min elapsed, ~{el / i * (n - i) / 60:.0f} min left", flush=True)

    fetch_pool = Pool(nf, initializer=init)
    search_pool = Pool(nw)
    jobs = []
    for tic, status in fetch_pool.imap_unordered(work_fetch, tasks):
        if status == "ok":
            jobs.append(search_pool.apply_async(work_search, ((tic, rho[tic]),), callback=record))
        else:
            record(dict(tic=tic, status=status))
    fetch_pool.close()
    for j in jobs:
        j.wait()
    search_pool.close()
    search_pool.join()
    f.close()
    print("all done", flush=True)


if __name__ == "__main__":
    main()
