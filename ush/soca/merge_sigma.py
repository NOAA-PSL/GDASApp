"""SFS9: replace the diagb T/S sigma by the calibrated scout-run climatological sigma.

The file written by gdas_soca_diagb (ocn.bkgerr_parametric_stddev.nc in staticb) is changed in
place: Temp and Salt are set to the monthly climatology, interpolated linearly in variance
between the 15th of consecutive months. Cells where the climatology has no valid estimate
(valid == 0, e.g. layers that vanish in some samples) or where diagb is 0 (land) keep the diagb
value. ave_ssh and h, and the ice file, are not touched. The original file is kept next to it
as *.diagb.nc.

Run v3 (2026-11-18), applied after the climatology merge, using marine_b/band_geom.nc (|lat| and
annual-mean climatological mid-layer depth zmid):
 1. tropical band (restores SFS7/SFS8's tropical sigma where it is smaller): within |lat| <= 10
    sigma -> min(clim, diagb) for Salt at all depths and for Temp below 300 m (linear in depth
    from 200 to 400 m); cosine taper of the band weight to 0 at |lat| = 20. Blended in variance.
    diagb is SFS8's private diagb with the tropical band, i.e. SFS8's sigma.
 3. deep cutoff: Temp and Salt sigma multiplied by a factor going linearly from 1 at 1800 m to 0 at
    2200 m (no corrections below ~2000 m, as in SFS8).

usage: python -I merge_sigma.py STDDEV_FILE SIGMA_DIR YYYYMMDDHH
"""
import os
import sys
import shutil
import datetime as dt
import numpy as np
import netCDF4 as nc

fn, sigdir, cdate = sys.argv[1:4]
t = dt.datetime.strptime(cdate, "%Y%m%d%H")

mid = dt.datetime(t.year, t.month, 15)
if t >= mid:
    m1, y1 = t.month, t.year
    m2, y2 = (1, t.year + 1) if t.month == 12 else (t.month + 1, t.year)
else:
    m2, y2 = t.month, t.year
    m1, y1 = (12, t.year - 1) if t.month == 1 else (t.month - 1, t.year)
a, b = dt.datetime(y1, m1, 15), dt.datetime(y2, m2, 15)
w2 = (t - a).total_seconds() / (b - a).total_seconds()
w1 = 1.0 - w2
print(f"merge_sigma: {cdate}: months {m1:02d} (w={w1:.3f}) and {m2:02d} (w={w2:.3f})")

with nc.Dataset(os.path.join(sigdir, f"sigma_m{m1:02d}.nc")) as r1, \
        nc.Dataset(os.path.join(sigdir, f"sigma_m{m2:02d}.nc")) as r2:
    valid = (np.asarray(r1["valid"][:]) > 0) & (np.asarray(r2["valid"][:]) > 0)
    new = {}
    for v in ("Temp", "Salt"):
        x1 = np.asarray(r1[v][:], dtype=np.float64)
        x2 = np.asarray(r2[v][:], dtype=np.float64)
        new[v] = np.sqrt(w1 * x1 ** 2 + w2 * x2 ** 2)
    desc = r1.getncattr("description") if "description" in r1.ncattrs() else ""

# run v3: tropical band weight (lat) and depth factors
with nc.Dataset(os.path.join(os.path.dirname(os.path.abspath(sigdir)), "band_geom.nc")) as gg:
    alat = np.asarray(gg["alat"][:], dtype=np.float64)
    zmid = np.asarray(gg["zmid"][:], dtype=np.float64)
LAT0, LAT1 = 10.0, 20.0
wlat = np.where(alat <= LAT0, 1.0,
                np.where(alat >= LAT1, 0.0, 0.5 * (1.0 + np.cos(np.pi * (alat - LAT0) / (LAT1 - LAT0)))))
wlat = np.broadcast_to(wlat[None], zmid.shape)
wz_T = np.clip((zmid - 200.0) / 200.0, 0.0, 1.0)        # Temp: band only below 200-400 m
deep = np.clip((2200.0 - zmid) / 400.0, 0.0, 1.0)       # 1 above 1800 m, 0 below 2200 m

orig = fn.replace(".nc", ".diagb.nc")
shutil.copy2(fn, orig)
with nc.Dataset(fn, "r+") as o:
    for v in ("Temp", "Salt"):
        old = np.asarray(o[v][0])
        use = valid & (old > 0)
        x = np.where(use, new[v], old)
        wb = wlat * (wz_T if v == "Temp" else 1.0)
        band = np.minimum(x, old)
        x = np.sqrt(wb * band ** 2 + (1.0 - wb) * x ** 2) * deep
        o[v][0] = np.where(old > 0, x, old)
        print(f"  {v}: replaced {use.sum()} of {(old > 0).sum()} wet points; "
              f"surface median old {np.median(old[0][old[0] > 0]):.4f} new "
              f"{np.median(o[v][0][0][old[0] > 0]):.4f}")
    o.setncattr("sfs9_merge", f"T/S from {sigdir} months {m1:02d}/{m2:02d} weights "
                f"{w1:.3f}/{w2:.3f}; run v3: tropical band min(clim,diagb) (S all z, T > 300 m, "
                f"|lat| 10-20 cosine taper), deep cutoff 1800-2200 m; {desc}")
print("merge_sigma: done")
