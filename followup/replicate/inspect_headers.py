import glob, os
from astropy.io import fits
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
fs = sorted(glob.glob(D + "/tars/*.fits"))
h = fits.open(fs[0])
h.info()
for k in ["TIMESYS", "TIMEREF", "TASSIGN", "TIMEUNIT", "BJDREFI", "BJDREFF", "TELAPSE", "TSTART", "TSTOP", "DATE-OBS", "TIMEPIXR", "TIERRELA", "INT_TIME", "EXPOSURE", "RA_OBJ", "DEC_OBJ"]:
    for i, hh in enumerate(h):
        if k in hh.header:
            print(i, k, "=", hh.header[k], "/", hh.header.comments[k])
print(repr(h[0].header)[:6000])
print("=====EXT1=====")
print(repr(h[1].header)[:8000])
