"""End-to-end checks of the box search and the triage cuts on simulated light curves."""
import numpy as np
import pandas as pd

import tars_hunt as th
import triage

NOISE = 5e-3   # per-point scatter in relative flux


def simulate(dips=(), seed=1):
    """Two seasons a year apart, each seven 27-day sectors at the 20-minute cadence prep() returns.
    Each dip is (period, t0, duration, depths); successive events cycle through `depths`."""
    rng = np.random.default_rng(seed)
    # seasons longer than th.PMAX, as real ones near the ecliptic pole are; shorter ones flatten the long-period spectrum
    starts = [season + 28 * k for season in (0, 365) for k in range(7)]
    secs = [np.arange(start, start + 27, th.BIN) for start in starts]
    t = np.concatenate(secs)
    sector = np.repeat(np.arange(len(secs)), [s.size for s in secs])
    y = rng.normal(0, NOISE, t.size)
    for P, t0, dur, depths in dips:
        epoch = np.round((t - t0) / P).astype(int)
        intr = np.abs(t - t0 - epoch * P) < dur / 2
        y[intr] -= np.asarray(depths)[epoch[intr] % len(depths)]
    return dict(t=t, y=y, w=np.full(t.size, NOISE ** -2), sector=sector, season=th.seasons(t, sector))


def candidates(d):
    """Search one star and apply the triage cuts, the way run_hunt.py and triage.py do."""
    Ts = max(np.ptp(d["t"][d["season"] == s]) for s in np.unique(d["season"]))
    peaks, _, _ = th.search_star(d, th.period_grid(Ts))
    return triage.select(pd.DataFrame([dict(tic=1, rank=k, **p) for k, p in enumerate(peaks)]))


def test_period_grid_spans_search_range():
    grid = th.period_grid(365)
    assert th.PMIN <= grid.min() and grid.max() <= th.PMAX
    assert 75_000 < grid.size < 82_000   # the README's "about 80,000 trial periods"


def test_finds_injected_transit():
    c = candidates(simulate([(4.3, 1.1, 0.08, [3e-3])]))
    assert not c.empty, "no signal passed triage"
    best = c.iloc[0]
    assert abs(best.P / 4.3 - 1) < 1e-3
    assert abs(best.depth / 3e-3 - 1) < 0.3
    assert not best.flag_eb


def test_flags_eclipsing_binary():
    # a 5.8-day binary: 10 ppt primary and 3 ppt secondary eclipses, 2.9 days apart
    c = candidates(simulate([(2.9, 0.7, 0.08, [10e-3, 3e-3])]))
    assert not c.empty, "no signal passed triage"
    assert c.iloc[0].flag_eb


def test_noise_alone_gives_no_candidates():
    assert candidates(simulate()).empty
