import os, sys, pickle, numpy as np, warnings
warnings.filterwarnings("ignore")
OUT = os.path.dirname(os.path.abspath(__file__))
os.chdir(OUT)  # triceratops writes its gaia background csv into cwd
import lightkurve
import triceratops.triceratops as tr
sectors = np.array([16, 24, 50, 59, 81])
t = tr.target(ID=233212125, sectors=sectors, search_radius=10)
print("sectors used:", sectors, "n pix_coords:", len(t.pix_coords))
print("background file:", t.trilegal_fname)
cols = ["ID","Tmag","GAIAmag","Kmag","ra","dec","mass","rad","Teff","plx","sep (arcsec)","PA (E of N)","disposition"]
print(t.stars[cols].head(15).to_string())
aps = []
for k in range(len(t.pix_coords)):
    c, r = t.pix_coords[k][0]
    col0, row0 = t.col0s[k], t.row0s[k]
    n = t.N_pix
    cc, rr = np.meshgrid(col0 + np.arange(n), row0 + np.arange(n), indexing="xy")
    d = np.hypot(cc - c, rr - r)
    m = d <= 1.5
    ap = np.array([cc[m], rr[m]]).T
    aps.append(ap)
    # neighbour position
    nb = t.stars.index[t.stars.ID.astype(str) == "233212124"]
    nbxy = t.pix_coords[k][nb[0]] if len(nb) else None
    print("sector", sectors[k], "target pix", np.round([c, r], 2), "npix", m.sum(), "neighbour pix", None if nbxy is None else np.round(nbxy, 2))
t.all_ap_pixels = aps
with open(os.path.join(OUT, "tri_target.pkl"), "wb") as f:
    pickle.dump(t, f)
print("saved")
