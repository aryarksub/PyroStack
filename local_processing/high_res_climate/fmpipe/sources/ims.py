"""IMS 4 km daily snow cover from NSIDC G02156, CONUS and AK.

One object = one daily NetCDF file, `ims{YYYY}{DOY}_4km_v1.x.nc.gz` (anonymous HTTPS).
The file for DOY is valid at 00Z on DOY and was made ~22Z on DOY - 1, so it describes
cell-local date DOY - 1 everywhere. `--start/--end` select local dates; the staging `time`
coordinate is that date (00:00), not a UTC time. Days with no file are skipped.

Classes: 0 outside coverage, 1 open water, 2 snow-free land, 3 sea/lake ice, 4 snow on
land. Snow fraction (%) = area of class 4 / area of classes 2 + 4; cells with no IMS land
are NaN.

Grid: 6144 x 6144 polar stereographic, 4 km, with the ellipsoid of the NetCDF files
(b = 6356257 m; the WGS84 ellipsoid of NSIDC's .gpd file is off by up to ~190 m). Each
file's projection and coordinates are checked against these constants.

Regridding (first-order conservative, as in nsrdb.py): each target cell is split into
SUB x SUB sub-cells, each sub-cell takes the IMS cell it falls in, and the fraction is
counted over the sub-cells.
"""

import gzip
import re
import time
from functools import cache
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import requests
import xarray as xr
from pyproj import Transformer
from scipy.ndimage import map_coordinates

from fmpipe.sources import rtma

PRODUCT_VERSION = ("NSIDC G02156 IMS 4 km, NetCDF (file v1.2 = IMS V2 to 2014-12-02, "
                   "v1.3 = IMS V3 from 2014-12-03)")
BASE = "https://noaadata.apps.nsidc.org/NOAA/G02156/netcdf/4km"
PROJ = "+proj=stere +lat_0=90 +lat_ts=60 +lon_0=-80 +k=1 +x_0=0 +y_0=0 +a=6378137 +b=6356257 +units=m +no_defs"
N = 6144
CELL = 4000.0
X0 = -12286000.0     # first cell centre, x and y (y ascending in the stored array)
SNOW, LAND = 4, 2
SUB = 4              # sub-cells per side of a target cell
RETRIES = 20         # the server often cuts streams; each retry resumes
SESSION = requests.Session()   # one kept-alive connection for every file


def _get(url, size=None):
    """Bytes of a URL over the kept-alive SESSION. A cut stream is resumed with an HTTP
    Range request (the file server supports it; a directory listing answers 200 and is
    re-read whole). With `size`, the result must have exactly that length."""
    data = b""
    for attempt in range(RETRIES):
        headers = {"Range": f"bytes={len(data)}-"} if data else {}
        try:
            with SESSION.get(url, headers=headers, timeout=120, stream=True) as r:
                r.raise_for_status()
                if r.status_code == 200:
                    data = b""
                for chunk in r.iter_content(1 << 16):
                    data += chunk
            if size is None or len(data) == size:
                return data
            print(f"ims: {url}: got {len(data)} of {size} bytes")
            data = b""
        except requests.RequestException as err:
            print(f"ims: {url}: {type(err).__name__}" + (f", resuming at {len(data)} bytes" if data else ""))
        time.sleep(min(2 ** attempt, 60))
    raise SystemExit(f"ims: could not fetch {url} after {RETRIES} attempts")


@cache
def _year_files(year):
    """{date of DOY: (file name, bytes)} from the NSIDC directory listing of a year."""
    html = _get(f"{BASE}/{year}/").decode()
    if "</html>" not in html:   # a cut listing would otherwise look like missing days
        raise SystemExit(f"ims: truncated listing for {year}")
    files = {}
    for name, size in re.findall(r'href="(ims\d{7}_4km_v1\.\d\.nc\.gz)">.*?</a>\s+\S+\s+\S+\s+(\d+)', html):
        doy = pd.Timestamp(year=int(name[3:7]), month=1, day=1) + pd.Timedelta(days=int(name[7:10]) - 1)
        files[doy] = (name, int(size))
    return files


@cache
def sub_index(region, window):
    """Flat IMS cell index of every sub-cell of the window's target cells: (ncell, SUB*SUB)."""
    grid = rtma.target_grid(region)
    r0, r1, c0, c1 = window
    off = (np.arange(SUB) + 0.5) / SUB - 0.5
    rr = (np.arange(r0, r1)[:, None, None, None] + off[None, None, :, None])
    cc = (np.arange(c0, c1)[None, :, None, None] + off[None, None, None, :])
    rr, cc = np.broadcast_arrays(rr, cc)
    lat = map_coordinates(grid.lat, [rr.ravel(), cc.ravel()], order=1, mode="nearest")
    lon = map_coordinates(grid.lon, [rr.ravel(), cc.ravel()], order=1, mode="nearest")
    x, y = Transformer.from_crs("EPSG:4326", PROJ, always_xy=True).transform((lon + 180) % 360 - 180, lat)
    i = np.floor((y - X0) / CELL + 0.5).astype("i4")
    j = np.floor((x - X0) / CELL + 0.5).astype("i4")
    if i.min() < 0 or j.min() < 0 or i.max() >= N or j.max() >= N:
        raise ValueError("target window falls outside the IMS grid")
    return (i * N + j).reshape(-1, SUB * SUB)


def list_objects(cfg, region, start, end):
    r0, r1, c0, c1 = rtma.window(cfg, region)
    objects = []
    for date in pd.date_range(start.normalize(), end.normalize(), freq="D"):
        doy = date + pd.Timedelta(days=1)          # file describing local date `date`
        hit = _year_files(doy.year).get(doy)
        if hit is None:
            print(f"ims: no file for local date {date:%Y-%m-%d} (DOY {doy:%Y%j}); skipped")
            continue
        name, size = hit
        objects.append({
            "source": "ims", "region": region, "date": date, "valid_utc": doy,
            "url": f"{BASE}/{doy.year}/{name}", "bytes": size,
            "staging_bytes": 4 * (r1 - r0) * (c1 - c0),
            "valid_start": date.isoformat(), "valid_end": date.isoformat(),
        })
    return objects


def fetch(obj, scratch):
    """Download the .nc.gz (~0.5 MB) to scratch, checking its length against the listing."""
    path = Path(scratch) / obj["url"].rsplit("/", 1)[1]
    path.write_bytes(_get(obj["url"], obj["bytes"]))
    return path


TIME_TOLERANCE = pd.Timedelta(hours=2)   # a file's time stamp may be off by an hour


def read_classes(path, valid_utc):
    """The 6144 x 6144 class array of a .nc.gz, after checking grid, projection and time."""
    with gzip.open(path) as f:
        d = netCDF4.Dataset("ims", memory=f.read())
    try:
        p = d["projection"]
        if (p.semi_major_axis, p.semi_minor_axis, p.straight_vertical_longitude_from_pole,
                p.standard_parallel) != (6378137.0, 6356257.0, -80.0, 60.0):
            raise ValueError(f"{path}: unexpected projection {p.proj4}")
        x, y = d["x"][:], d["y"][:]
        if len(x) != N or len(y) != N or x[0] != X0 or y[0] != X0 or x[1] - x[0] != CELL or y[1] - y[0] != CELL:
            raise ValueError(f"{path}: unexpected grid coordinates")
        t = pd.Timestamp(int(d["time"][0]), unit="s")
        if abs(t - valid_utc) > TIME_TOLERANCE:
            raise ValueError(f"{path}: valid time {t}, expected {valid_utc}")
        if t != valid_utc:     # e.g. ims2024309: 2024-11-04 01Z, the day after US DST ended
            print(f"ims: {Path(path).name} is stamped {t}, nominal {valid_utc}; same daily map, used")
        return np.asarray(d["IMS_Surface_Values"][0].filled(0)).ravel()
    finally:
        d.close()


def decode(path, obj, cfg, region):
    window = rtma.window(cfg, region)
    r0, r1, c0, c1 = window
    classes = read_classes(path, obj["valid_utc"])
    sub = classes[sub_index(region, window)]
    land = ((sub == LAND) | (sub == SNOW)).sum(axis=1)
    snow = (sub == SNOW).sum(axis=1)
    frac = np.where(land > 0, 100.0 * snow / np.maximum(land, 1), np.nan).astype("f4")
    ds = xr.Dataset({"snow_frac": (("time", "y", "x"), frac.reshape(1, r1 - r0, c1 - c0))},
                    coords={"time": [obj["date"]], "y": np.arange(r0, r1), "x": np.arange(c0, c1),
                            "ims_valid_utc": ("time", [obj["valid_utc"]])})
    ds.snow_frac.attrs.update(units="%", long_name="snow-covered fraction of IMS land "
                              "(class 4 / classes 2 + 4); NaN where no IMS land")
    ds.time.attrs["long_name"] = "cell-local LST date described by the map (date_lst)"
    ds.ims_valid_utc.attrs["long_name"] = "IMS nominal valid time (00Z of file DOY)"
    ds.y.attrs["long_name"] = "target grid row (south to north)"
    ds.x.attrs["long_name"] = "target grid column (west to east)"
    ds.attrs["fmpipe_grid_reference"] = rtma.target_grid(region).reference
    return ds
