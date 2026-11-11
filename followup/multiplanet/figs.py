"""Injection-recovery analysis + summary figures."""
import glob
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

import mono
import mp

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": "#c3c2b7",
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})

# ------------------------------------------------------------------ injection-recovery
a = np.vstack([np.load(f) for f in sorted(glob.glob("inj2_*.npy"))])
Pn, P, rp, b, tc, dur, sb, Pb, dP, dph, st, dt = a.T
THR = 7.5   # just above the highest noise peak (dip 7.00 / bump 7.04) of the full 0.3-150 d search
rec = (np.abs(dP) < 1e-3) & (np.abs(dph) < np.maximum(dur, 1 / 24)) & (sb >= THR)
rec70 = (np.abs(dP) < 1e-3) & (np.abs(dph) < np.maximum(dur, 1 / 24)) & (sb >= 7.0)


def logistic_fit(x, y):
    """P(rec) = 1/(1+exp(-(x-x0)/s)) in x = ln(rp); returns x0, s."""
    def nll(p):
        x0, ls = p
        pr = 1 / (1 + np.exp(-(x - x0) / np.exp(ls)))
        pr = np.clip(pr, 1e-6, 1 - 1e-6)
        return -np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr))
    r = minimize(nll, [np.median(x), np.log(0.1)], method="Nelder-Mead")
    return r.x[0], np.exp(r.x[1])


lim = {}
print(f"injection-recovery (v2, {len(a)} injections; recovered = right P (0.1%) & epoch & S/N >= {THR})")
for p in (1.0, 3.0, 10.0, 30.0):
    m = Pn == p
    x0, s = logistic_fit(np.log(rp[m]), rec[m].astype(float))
    x0b, sb_ = logistic_fit(np.log(rp[m]), rec70[m].astype(float))
    r50, r90 = np.exp(x0), np.exp(x0 + s * np.log(9))
    lim[p] = (r50, r90, np.exp(x0b), np.exp(x0b + sb_ * np.log(9)))
    # bootstrap uncertainty on r50
    rng = np.random.default_rng(0)
    bs = []
    idx = np.where(m)[0]
    for _ in range(200):
        j = rng.choice(idx, idx.size)
        if rec[j].all() or (~rec[j]).all():
            continue
        bs.append(np.exp(logistic_fit(np.log(rp[j]), rec[j].astype(float))[0]))
    k = rp[m] * mp.RSTAR * 695700 / 6371 / 1e2
    depth50 = (r50 / (mp.RSTAR * 695700 / 6371)) ** 2 * 1e3
    print(f"  P~{p:4.0f} d: n={m.sum():3d} recovered {rec[m].sum():3d}; 50% at Rp = {r50:.2f} Re "
          f"(bootstrap 16-84%: {np.percentile(bs,16):.2f}-{np.percentile(bs,84):.2f}), 90% at {r90:.2f} Re; "
          f"[S/N>=7.0: 50% {lim[p][2]:.2f}, 90% {lim[p][3]:.2f}]  ~depth(50%) {depth50:.2f} ppt")
    # also: correlation of recovered S/N with true-ephemeris S/N (sanity)
pickle.dump(lim, open("inj_limits.pkl", "wb"))

fig, ax = plt.subplots(1, 1, figsize=(6.4, 3.8))
xx = np.linspace(0.8, 4.8, 300)
for c, p in zip(C, (1.0, 3.0, 10.0, 30.0)):
    m = Pn == p
    x0, s = np.log(lim[p][0]), (np.log(lim[p][1]) - np.log(lim[p][0])) / np.log(9)
    ax.plot(xx, 1 / (1 + np.exp(-(np.log(xx) - x0) / s)), c=c, lw=2, label=f"P ≈ {p:g} d")
    jit = (np.random.default_rng(1).uniform(-0.03, 0.03, m.sum()))
    ax.plot(rp[m], rec[m] + jit + (0.06 if True else 0) * 0, "|", c=c, ms=8, alpha=0.7)
    ax.text(lim[p][0] * 1.02, 0.5 + {1.0: 0.18, 3.0: 0.06, 10.0: -0.06, 30.0: -0.18}[p], f"{p:g} d: {lim[p][0]:.1f} R⊕",
            color=INK2, fontsize=8)
ax.axhline(0.5, c=MUTED, lw=0.6, ls=":")
ax.axvline(3.65, c=INK2, lw=0.8, ls="--")
ax.text(3.68, 0.03, "known planet\n3.65 R⊕", fontsize=7, color=INK2)
ax.set_xlabel("injected planet radius (R⊕)")
ax.set_ylabel("fraction recovered")
ax.set_title("Injection-recovery on TIC 233212125 TARS light curve (biweight 0.5 d, S/N ≥ 7.5)", fontsize=9, loc="left")
ax.legend(loc="lower right", fontsize=8)
ax.set_xlim(0.8, 4.8)
ax.set_ylim(-0.08, 1.08)
fig.tight_layout()
fig.savefig("fig_injection_recovery.png", dpi=130)

# ------------------------------------------------------------------ BLS spectra
tags = [("tars_biweight_0.5", "TARS, biweight 0.5 d"), ("tars_biweight_0.75", "TARS, biweight 0.75 d"),
        ("tars_rspline_0.5", "TARS, robust spline 0.5 d"), ("qlp_biweight_0.5", "QLP (S40-86), biweight 0.5 d")]
fig, axs = plt.subplots(4, 1, figsize=(9, 8.5), sharex=True)
for axx, (tg, lab) in zip(axs, tags):
    r = np.load(f"bls_{tg}.npz")
    # decimate for plotting: max in log-P bins
    lp = np.log10(r["P"])
    e = np.linspace(lp.min(), lp.max(), 2500)
    ii = np.clip(np.digitize(lp, e) - 1, 0, e.size - 2)
    mx = np.full(e.size - 1, np.nan)
    mb = np.full(e.size - 1, np.nan)
    np.fmax.at(mx, ii, r["snr"])
    np.fmax.at(mb, ii, r["snrp"])
    xc = 10 ** (0.5 * (e[1:] + e[:-1]))
    axx.plot(xc, mx, c=C[0], lw=0.7, label="dips (transit search)")
    axx.plot(xc, -mb, c=C[1], lw=0.7, label="brightenings (null test, sign-flipped)")
    axx.axhline(r["snrp"].max(), c=C[1], lw=0.6, ls=":")
    axx.axhline(-r["snrp"].max(), c=C[1], lw=0.6, ls=":")
    i = np.argmax(r["snr"])
    axx.annotate(f"max {r['snr'][i]:.2f} @ {r['P'][i]:.2f} d", (r["P"][i], r["snr"][i]), xytext=(4, 2),
                 textcoords="offset points", fontsize=7, color=INK2)
    axx.text(0.005, 0.93, lab + f"   (max null {r['snrp'].max():.2f})", transform=axx.transAxes, fontsize=8, color=INK, va="top")
    axx.set_ylabel("S/N")
    axx.set_ylim(-10, 10)
    axx.set_xscale("log")
axs[0].legend(loc="lower right", fontsize=7, ncol=2)
axs[-1].set_xlabel("trial period (d)   [known 10.0468-d transits masked]")
axs[0].set_title("Coherent BLS 0.3-150 d, TIC 233212125: dips never exceed the brightening (noise) ceiling except the rejected rspline 79 d peak",
                 fontsize=8.5, loc="left")
fig.tight_layout()
fig.savefig("fig_bls_spectra.png", dpi=120)

# ------------------------------------------------------------------ 12.78-d fold: TARS vs QLP
d = pickle.load(open("prep_tars_biweight_0.5.pkl", "rb"))
dq = pickle.load(open("prep_qlp_biweight_0.5.pkl", "rb"))
r = np.load("bls_tars_biweight_0.5.npz")
i = np.argmax(r["snr"])
Pp, tcp, dup = r["P"][i], r["tc"][i], r["dur"][i]
m40 = d["sector"] >= 40
sets = [("TARS, all 40 sectors", d, None), ("TARS, sectors 40-86", d, m40), ("QLP, sectors 40-86", dq, None)]
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for axx, (lab, dd, msk) in zip(axs, sets):
    t, y, w = dd["t"], dd["y"], dd["w"]
    if msk is not None:
        t, y, w = t[msk], y[msk], w[msk]
    ph = (((t - tcp) / Pp + 0.5) % 1 - 0.5) * Pp * 24
    near = np.abs(ph) < 8
    bins = np.arange(-8, 8.01, 0.5)
    k = np.digitize(ph[near], bins) - 1
    bw = np.bincount(k, weights=w[near], minlength=bins.size)
    by = np.bincount(k, weights=w[near] * y[near], minlength=bins.size)
    ok = bw > 0
    bc = 0.5 * (bins[1:] + bins[:-1])
    val = (by[:-1] / np.where(bw[:-1] > 0, bw[:-1], 1)) * 1e3
    err = 1e3 / np.sqrt(np.where(bw[:-1] > 0, bw[:-1], np.inf))
    axx.errorbar(bc, val, err, fmt="o", ms=3, c=C[0], ecolor=MUTED, elinewidth=0.8)
    dsub = dict(t=t, y=y, w=w, sector=dd["sector"] if msk is None else dd["sector"][msk],
                cad=dd["cad"] if msk is None else dd["cad"][msk], season=dd["season"] if msk is None else dd["season"][msk])
    v = mp.vet(dsub, Pp, tcp, dup)
    axx.axvspan(-dup * 12, dup * 12, color=C[1], alpha=0.12, lw=0)
    axx.axhline(0, c=MUTED, lw=0.6)
    axx.set_title(f"{lab}\nbox depth {v['depth_ppt']:.2f} ± {v['err_ppt']:.2f} ppt (S/N {v['snr']:.1f})", fontsize=8, loc="left")
    axx.set_xlabel("hours from mid-event")
axs[0].set_ylabel("rel. flux (ppt)")
fig.suptitle(f"Best TARS peak P = {Pp:.5f} d (S/N 7.0): present in TARS, absent in QLP over the same sectors", fontsize=9, x=0.01, ha="left")
fig.tight_layout()
fig.savefig("fig_12p78d_check.png", dpi=130)

# ------------------------------------------------------------------ monotransit tails target vs comps
tgt = pickle.load(open("mono_target.pkl", "rb"))
comps = {f[5:-4]: pickle.load(open(f, "rb")) for f in sorted(glob.glob("mono_c*.pkl"))}
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
thr = np.linspace(4, 10, 61)
for axx, (kind, lab) in zip(axs, (("dip", "dips"), ("bump", "brightenings (null)"))):
    for nm, mm in comps.items():
        ev = mono.events([rr for rr in mm["res"] if rr[0] <= 6], 4, kind, "A")
        s = np.array([e[2] for e in ev])
        axx.plot(thr, [(s > x).sum() for x in thr], c=MUTED, lw=0.8, alpha=0.8)
    ev = mono.events([rr for rr in tgt["res"] if rr[0] <= 6], 4, kind, "A")
    s = np.array([e[2] for e in ev])
    axx.plot(thr, [(s > x).sum() for x in thr], c=C[0], lw=2, label="TIC 233212125")
    axx.plot([], [], c=MUTED, lw=0.8, label="8 comparison stars")
    axx.set_yscale("symlog", linthresh=1)
    axx.set_xlabel("single-event S/N threshold (local-quadratic fit, D = 1-6 h)")
    axx.set_title(f"number of isolated {lab} above threshold", fontsize=8.5, loc="left")
axs[0].set_ylabel("events")
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig_monotransit_tails.png", dpi=130)
print("figures written")
