import os, sys, glob, pickle, numpy as np, warnings
warnings.filterwarnings("ignore")
OUT = os.path.dirname(os.path.abspath(__file__)); os.chdir(OUT)
from astropy.io import fits
import lightkurve
class _Cut:
    def __init__(self, f): self.hdu = fits.open(f)
class _Search:
    def __init__(self, sector): self.sector = sector
    def download_all(self, cutout_size=None):
        f = glob.glob(os.path.join(OUT, "tesscut", f"tess-s{self.sector:04d}-*astrocut.fits"))[0]
        return [_Cut(f)]
lightkurve.search_tesscut = lambda target=None, sector=None: _Search(int(sector))
import triceratops.triceratops as tr
sectors = np.array([16, 24, 50, 59, 81])
t = tr.target(ID=233212125, sectors=sectors, search_radius=10)
cols = ["ID","Tmag","GAIAmag","Kmag","mass","rad","Teff","plx","sep (arcsec)","disposition"]
print(t.stars[cols].head(12).to_string(), flush=True)
aps = []
for k in range(len(t.pix_coords)):
    c, r = t.pix_coords[k][0]
    cc, rr = np.meshgrid(t.col0s[k] + np.arange(t.N_pix), t.row0s[k] + np.arange(t.N_pix))
    m = np.hypot(cc - c, rr - r) <= 1.5
    aps.append(np.array([cc[m], rr[m]]).T)
    i_nb = np.where(t.stars.ID.astype(str).values == "233212124")[0][0]
    print("sector", sectors[k], "target pix", np.round([c, r], 2), "npix", m.sum(), "neighbour", np.round(t.pix_coords[k][i_nb], 2), flush=True)
t.all_ap_pixels = aps
t.calc_depths(tdepth=0.0090, all_ap_pixels=aps, dilution_corrected=False)
print(t.stars[["ID","Tmag","sep (arcsec)","fluxratio","tdepth"]].head(12).to_string(), flush=True)
pickle.dump(t, open(os.path.join(OUT, "tri_target.pkl"), "wb"))
print("saved", flush=True)
