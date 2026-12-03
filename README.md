# Exoplanet transit search

A Python pipeline that searches NASA TESS light curves for transiting planets, then works through false-positive checks on the best candidates.

## Results

The search covered 89,296 TARS light curves of 2,346 faint M dwarfs near the north ecliptic pole, from TESS sectors 14 to 86. A full run takes about 2 hours, downloads included. Triage passed 164 signals on 83 stars to vetting, which found the following:

- **4 known signals recovered.** These check that the search works: TOI-6387.01 on TIC 459982699, TOI-7249.01 on [TIC 219089784](plots/TIC219089784_P6.0388.png), the TOI-1253.01 signal that ExoFOP attributes to [TIC 233684823](plots/TIC233684823_P4.6757.png), and the catalogued eclipsing binary [TIC 229737478](plots/TIC229737478_P1.2940.png).
- **1 new planet candidate.** [TIC 233212125](plots/TIC233212125_P10.0468.png) shows a transit-like dip every 10.05 days. If a planet causes it, the planet is about 4 times the radius of Earth, close to the size of Neptune. ExoFOP lists no TOI or community TOI for this star (checked on 3 December 2026). The signal is not statistically validated, for the reasons in the next section.
- **1 new eclipsing binary.** [TIC 233087647](plots/deblend_TIC233087647.png) eclipses every 31.05 days. The search first found the eclipses in the light curve of [TIC 233087646](plots/TIC233087646_P31.0494.png), a neighbouring star whose TESS pixels also collect light from TIC 233087647. In September 2026 the binary was in none of the catalogues that `vet.py` checks, and not in the 2025 catalogue of 10,000 TESS eclipsing binaries (Kostov et al.).
- **2 errors in community TOIs on ExoFOP.** The dip in TIC 232612421.01 comes from the nearby eclipsing binary TIC 232612416 ([pixel test](plots/pixels_TIC232612421.png)). TIC 233058262.01 has a period of 26.278 days, not the listed 70.98 days ([diagnostic sheet](plots/TIC233058262_P26.278.png)).

![Diagnostic sheet for TIC 233212125 with the periodogram, full light curve, folded transit, odd and even transits, and phase 0.5](plots/TIC233212125_P10.0468.png)

The `vet.py` diagnostic sheet for TIC 233212125. The periodogram (top left) peaks at 10.05 days. Folded on that period, the dip is about 7 ppt deep (top right). The even and odd transits (right column) show dips of similar depth, and nothing dips at phase 0.5 (bottom centre). An eclipsing binary at twice the period usually fails one of those two checks.

### Why TIC 233212125 is a candidate, not a validated planet

TRICERATOPS (Giacalone et al. 2021) estimates the false-positive probability (FPP) of a transit signal. It also estimates the nearby false-positive probability (NFPP), the chance that the signal comes from another star. A planet counts as statistically validated when FPP < 0.015 and NFPP < 0.001.

A default TRICERATOPS run on the 10.05-day signal gives FPP ≈ 0.44 (`followup/validate/summary_pooled.json`). Most of that is NFPP ≈ 0.36, the chance that the dip comes from TIC 233212124, a star 35 arcseconds away. The pixel-level tests place the dip on TIC 233212125 instead ([pixel test](plots/pixels_TIC233212125.png)). Without the nearby-star scenarios, FPP falls to 0.06–0.13 across the five configurations in `followup/validate/`.

Most of what remains is an eclipsing binary with twice the period. An eccentric orbit would usually shift every second eclipse off schedule, but the odd and even transits are evenly spaced. With binary orbits forced circular (`followup/judge/`), FPP falls to about 0.015–0.03.

So the signal reaches the validation threshold only after this project's own adjustments, which no outside reviewer has checked. Confirming it needs telescope follow-up: a high-resolution image to rule out a close companion star, and a mass measurement. Until then it is a planet candidate.

## What it does

**Search (`run_hunt.py`, `tars_hunt.py`)** for every star in a target list (`targets_nep.csv`, 2,346 stars near the north ecliptic pole):

1. Queries MAST for every TESS sector of the star in the TARS light-curve collection and downloads them in parallel.
2. Normalises each sector, removes starspot modulation on fast rotators, flattens slow trends with a biweight filter (wotan), clips flares and noisy stretches, and bins to 20 minutes.
3. Runs a Numba-compiled box least squares search over 0.3–60 day periods (a grid of about 80,000 trial periods): per observing season first, then a fine search on all data around the five best peaks.
4. Measures each peak: depth and S/N, sinusoid-vs-box ratio, rotation harmonics, duration vs stellar density, odd/even depths, secondary eclipse, single-event dominance, and season-to-season consistency.
5. Appends one JSON line per star, so a stopped run resumes where it left off.

**Triage and vetting**

- `triage.py` filters and ranks candidates, flags likely eclipsing binaries, and cross-matches against the TOI and CTOI catalogues.
- `vet.py` writes a one-page diagnostic sheet per candidate (see `plots/`).
- `pixel_check.py`, `source_test.py` and `deblend_lc.py` use TESS full-frame-image cutouts to find which star a dip actually comes from.

**Follow-up on TIC 233212125** (`followup/`), the new planet candidate:

- `validate/`: TRICERATOPS false-positive probability, repeated across seeds and scenarios, with Gaia companion checks.
- `judge/`: timing and shape fits of the odd and even transits, and TRICERATOPS reruns with circular binary orbits.
- `multiplanet/`: search for additional planets and single transits, transit-timing variations, and injection-recovery tests.
- `replicate/`: an independent minimal pipeline that does not reuse project code, used to cross-check results.
- `twin/`: host-star properties from multi-survey photometry, calibrated against about 2,000 reference stars.

## Running it

Use Python 3.14. Some dependencies have no Python 3.15 packages yet.

```bash
pip install -r requirements.txt
pytest
python run_hunt.py targets_nep.csv results.jsonl 8 3
python triage.py results.jsonl targets_nep.csv toi.csv ctoi.csv candidates.csv
```

`pytest` runs the tests in `tests/`. They add transits and eclipses to simulated light curves, then check that the search and triage recover the transit, flag the eclipsing binary, and find nothing in pure noise. They need no downloads.

`toi.csv` and `ctoi.csv` are the TOI and CTOI tables from ExoFOP. Downloaded light curves are cached under `hunt_data/` (override with `HUNT_DATA`).

Downloaded survey data (FITS files, cached arrays, raw catalogue cross-matches) and run logs are not included in this repository; the scripts re-download what they need.

## Data

- TESS light curves: TARS (TESS All-Sky Rotation Survey) and QLP high-level science products, via MAST.
- Gaia DR3 and the TESS Input Catalog, via astroquery.
- Catalogue cross-matches via VizieR.
