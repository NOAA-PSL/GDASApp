"""SFS9 run v3: static geometry for merge_sigma.py on the 720x540x75 analysis grid.
alat = |lat| from the SOCA gridspec; zmid = mid-layer depth (m) of the annual mean of the
12 monthly climatological mean h (h_mean in SFS9_bstats/data/clim/sigclim_mMM.nc).
usage: python -I make_band_geom.py GRIDSPEC CLIMDIR OUT.nc
"""
import sys
import numpy as np
import netCDF4 as nc
grid, climdir, out = sys.argv[1:4]
with nc.Dataset(grid) as g:
    alat = np.abs(np.squeeze(g["lat"][:]).astype(np.float64))
h = None
for m in range(1, 13):
    with nc.Dataset(f"{climdir}/sigclim_m{m:02d}.nc") as r:
        x = np.asarray(r["h_mean"][:], dtype=np.float64)
    h = x if h is None else h + x
h /= 12.0
h[~np.isfinite(h)] = 0.0
zmid = np.cumsum(h, axis=0) - 0.5 * h
with nc.Dataset(out, "w") as o:
    o.createDimension("z", zmid.shape[0]); o.createDimension("y", zmid.shape[1]); o.createDimension("x", zmid.shape[2])
    o.createVariable("alat", "f4", ("y", "x"), zlib=True)[:] = alat
    o.createVariable("zmid", "f4", ("z", "y", "x"), zlib=True)[:] = zmid
    o.description = "SFS9 v3 merge_sigma geometry: |lat| and annual-mean climatological mid-layer depth"
print("alat", alat.shape, "zmid max", float(zmid.max()), "zmid[:,270,360] sample", np.round(zmid[::10, 270, 360], 0))
