"""Injection-recovery: batman transits injected into raw TARS flux (before detrending),
then the same prep (known-planet mask, biweight 0.5 d) and coherent BLS in a +/-2% window.
usage: python inj.py <seed> <n_per_period> <out.npy>"""
import os
import sys
import time

import batman
import numpy as np

import mp

seed, nper, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng(seed)
secs = mp.load_tars()
Tbase = max(s[1].max() for s in secs) - min(s[1].min() for s in secs)
grid_all = mp.period_grid(Tbase)
U1, U2 = 0.18, 0.38
RE_RS = 6371.0 / (mp.RSTAR * 695700.0)


def make_inject(P, tc, rp, b):
    k = rp * RE_RS
    aR = 215.03 * (P / 365.25) ** (2 / 3) * mp.RHO ** (1 / 3)
    inc = np.degrees(np.arccos(b / aR))

    def f(t):
        cad = np.median(np.diff(t))
        pm = batman.TransitParams()
        pm.t0, pm.per, pm.rp, pm.a, pm.inc, pm.ecc, pm.w = tc, P, k, aR, inc, 0.0, 90.0
        pm.u, pm.limb_dark = [U1, U2], "quadratic"
        ss = max(1, int(round(cad / (2 / 1440))))
        m = batman.TransitModel(pm, t, supersample_factor=ss, exp_time=cad)
        return m.light_curve(pm)
    dur = P / np.pi * np.arcsin(np.sqrt(max((1 + k) ** 2 - b ** 2, 1e-6)) / (aR * np.sin(np.radians(inc))))
    return f, dur


rows = []
t_start = time.time()
for Pn in (1.0, 3.0, 10.0, 30.0):
    for j in range(nper):
        while True:
            P = Pn * np.exp(rng.uniform(-0.1, 0.1))
            # avoid the known planet and its low-order aliases
            if all(abs(P / (mp.P1 * r) - 1) > 0.02 for r in (1, 2, 3, 0.5, 1 / 3, 1.5, 2 / 3)):
                break
        rmin, rmax = {1.0: (0.9, 2.4), 3.0: (1.1, 2.9), 10.0: (1.4, 3.6), 30.0: (1.8, 4.6)}[Pn]
        rp = np.exp(rng.uniform(np.log(rmin), np.log(rmax)))
        b = rng.uniform(0, 0.9)
        tc = 3000.0 + rng.uniform(0, P)
        fn, dur = make_inject(P, tc, rp, b)
        d = mp.prep(secs, method="biweight", window=0.5, mask_known=True, inject=fn)
        g = grid_all[(grid_all > P * 0.98) & (grid_all < P * 1.02)]
        r = mp.run_bls(d, g)
        i = int(np.argmax(r["snr"]))
        dP = r["P"][i] / P - 1
        # phase offset of the recovered epoch vs injected (days)
        ph = ((r["tc"][i] - tc) / P + 0.5) % 1 - 0.5
        # S/N of the injected signal at the true ephemeris (box of injected duration)
        v = mp.vet(d, P, tc, max(dur, 0.4 / 24))
        rows.append((Pn, P, rp, b, tc, dur, r["snr"][i], r["P"][i], dP, ph * P, v["snr"], v["depth_ppt"]))
        print(f"{Pn:5.1f} P={P:8.4f} rp={rp:4.2f} b={b:4.2f} dur={dur*24:4.2f}h  bestSNR={r['snr'][i]:6.2f} dP={dP:+.5f} "
              f"dphase={ph*P*24:+6.2f}h trueSNR={v['snr']:6.2f}  [{time.time()-t_start:.0f}s]", flush=True)
        np.save(out, np.array(rows))
