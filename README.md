# Exoplanet transit search

A Python pipeline that searches NASA TESS light curves for transiting planets, then works through false-positive checks on the best candidates.

## What it does

**Search (`run_hunt.py`, `tars_hunt.py`)** for every star in a target list (`targets_nep.csv`, 2,346 stars near the north ecliptic pole):

1. Queries MAST for every TESS sector of the star in the TARS light-curve collection and downloads them in parallel.
2. Normalises each sector, removes starspot modulation on fast rotators, flattens slow trends with a biweight filter (wotan), clips flares and noisy stretches, and bins to 20 minutes.
3. Runs a Numba-compiled box least squares search over 0.3–60 day periods (about 775,000 trial periods per star): per observing season first, then a fine search on all data around the five best peaks.
4. Measures each peak: depth and S/N, sinusoid-vs-box ratio, rotation harmonics, duration vs stellar density, odd/even depths, secondary eclipse, single-event dominance, and season-to-season consistency.
5. Appends one JSON line per star, so a stopped run resumes where it left off.

**Triage and vetting**

- `triage.py` filters and ranks candidates, flags likely eclipsing binaries, and cross-matches against the TOI and CTOI catalogues.
- `vet.py` writes a one-page diagnostic sheet per candidate (see `plots/`).
- `pixel_check.py`, `source_test.py` and `deblend_lc.py` use TESS full-frame-image cutouts to find which star a dip actually comes from.

**Follow-up on TIC 233212125** (`followup/`), a star with a known 10.05-day planet:

- `validate/`: TRICERATOPS false-positive probability, repeated across seeds and scenarios, with Gaia companion checks.
- `multiplanet/`: search for additional planets and single transits, transit-timing variations, and injection-recovery tests.
- `replicate/`: an independent minimal pipeline that does not reuse project code, used to cross-check results.
- `twin/`: host-star properties from multi-survey photometry, calibrated against about 2,000 reference stars.

The validation runs give a false-positive probability of about 0.44, so the planet signal is **not** statistically validated by this work.

## Running it

```bash
pip install numpy pandas scipy numba astropy astroquery lightkurve wotan batman-package triceratops matplotlib requests
python run_hunt.py targets_nep.csv results.jsonl 8 3
python triage.py results.jsonl targets_nep.csv toi.csv ctoi.csv candidates.csv
```

`toi.csv` and `ctoi.csv` are the TOI and CTOI tables from ExoFOP. Downloaded light curves are cached under `hunt_data/` (override with `HUNT_DATA`).

Downloaded survey data (FITS files, cached arrays, raw catalogue cross-matches) and run logs are not included in this repository; the scripts re-download what they need.

## Data

- TESS light curves: TARS (TESS All-Sky Rotation Survey) and QLP high-level science products, via MAST.
- Gaia DR3 and the TESS Input Catalog, via astroquery.
- Catalogue cross-matches via VizieR.
