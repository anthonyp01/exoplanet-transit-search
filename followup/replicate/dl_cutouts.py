"""Download TESScut FFI cutouts (11x11) for sectors with no TARS light curve (23, 83) plus S60 and S58 for validation."""
import os, sys, time
from astroquery.mast import Tesscut
from astropy.coordinates import SkyCoord
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "cutouts")
c = SkyCoord(266.959762, 71.930618, unit="deg")
secs = [int(s) for s in sys.argv[1:]] or [23, 83, 60, 58]
for sec in secs:
    fn = os.path.join(D, f"cut_s{sec}.fits")
    if os.path.exists(fn):
        continue
    for k in range(3):
        try:
            h = Tesscut.get_cutouts(coordinates=c, size=11, sector=sec)
            if len(h):
                h[0].writeto(fn, overwrite=True); print("got", sec, flush=True); break
            print("no cutout", sec, flush=True); break
        except Exception as e:
            print("fail", sec, e, flush=True); time.sleep(5)
