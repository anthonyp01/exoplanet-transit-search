"""Independent loader for the TARS HLSP files of TIC 233212125 (no project code)."""
import glob, os
import numpy as np
from astropy.io import fits
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def load_tars():
    rows = []
    for fn in sorted(glob.glob(D + "/tars/*_lc.fits")):
        with fits.open(fn) as h:
            sec = int(h[0].header["SECTOR"])
            t = np.array(h[1].data["TIME"], float)
            f = np.array(h[1].data["FLUX"], float)
            hd = dict(sector=sec, cam=h[0].header["CAMERA"], ccd=h[0].header["CCD"],
                      timesys=h[0].header.get("TIMESYS"), per1=h[1].header.get("PER1"), snr1=h[1].header.get("SNR1"),
                      exptime=h[0].header.get("EXPTIME"), aperture=h[1].header.get("APERTURE"),
                      tstart=h[0].header.get("TSTART"), tstop=h[0].header.get("TSTOP"), ttype1=h[1].header.comments["TTYPE1"])
        ok = np.isfinite(t) & np.isfinite(f)
        rows.append((hd, t[ok], f[ok], t.size))
    return rows

if __name__ == "__main__":
    rows = load_tars()
    tot = 0
    for hd, t, f, n0 in rows:
        dt = np.median(np.diff(t)) * 1440
        p2p = 1.4826 * np.median(np.abs(np.diff(f))) / np.sqrt(2)
        print(f"S{hd['sector']:>2} cam{hd['cam']} ccd{hd['ccd']} {hd['timesys']} exp={hd['exptime']:>5} ap={hd['aperture']} "
              f"n={t.size:>6}/{n0:<6} dt={dt:6.2f}min  t={t.min():.4f}-{t.max():.4f} (hdr {hd['tstart']:.4f}-{hd['tstop']:.4f}) "
              f"medF={np.median(f):.4f} p2p={p2p*1e3:.2f}ppt  PER1={hd['per1']:.3f} SNR1={hd['snr1']:.1f}  "
              f"dup_t={t.size - np.unique(t).size} nonmono={(np.diff(t) <= 0).sum()}")
        tot += t.size
    print("total points", tot)
    print("any sector where project remove_rotation() would trigger (PER1<5 and SNR1>100):",
          [hd['sector'] for hd, *_ in rows if hd['per1'] < 5 and hd['snr1'] > 100])
