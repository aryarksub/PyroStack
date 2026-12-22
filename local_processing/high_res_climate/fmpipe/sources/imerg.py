"""IMERG v07 half-hourly precipitation, Alaska: shared code of imerg_final (`best`) and
imerg_late (`ops`).

Access:
- Final is read from Earth Engine `NASA/GPM_L3/IMERG_V07` by default
  (`imerg_final_source: gee`), or from GES DISC OPeNDAP (`gesdisc`); the values are
  identical. Earth Engine images after 2025-09-30 are provisional and are refused.
- Late is read from GES DISC OPeNDAP, as DAP4 index-range subsets of `/Grid/precipitation`,
  with an Earthdata user token read from the file named in $EARTHDATA_TOKEN_FILE.
- Earth Engine needs $GOOGLE_APPLICATION_CREDENTIALS and $GEE_PROJECT, as in rtma_gee.

Only the IMERG cells under the target window are read: a box of 0.1° cells, in longitude
0-360 so that it can cross the dateline (AK reaches 159°E).

Time: a half-hourly file covers [S, S + 30 min) and holds a rate in mm h-1. The hour
ending at H is the mean of the files starting at H - 60 min and H - 30 min. If either
half-hour is missing or fill (-9999.9), the hour is NaN.

Regridding (first-order conservative, as in aorc.py): each target cell is split into
SUB x SUB sub-cells, each sub-cell takes the IMERG cell it falls in, and the value is the
mean over sub-cells with data.

One object = one UTC day of hours (48 half-hours).
"""

import concurrent.futures as cf
import io
import os
import threading
import time
import urllib.parse
from functools import cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests
import xarray as xr
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_matrix

from fmpipe.sources import rtma

RUNS = {   # run: (GES DISC short name, CMR collection id, file prefix)
    "final": ("GPM_3IMERGHH", "C2723754847-GES_DISC", "3B-HHR"),
    "late": ("GPM_3IMERGHHL", "C2723754845-GES_DISC", "3B-HHR-L"),
}
VERSION = "V07B"
GEE_COLLECTION = "NASA/GPM_L3/IMERG_V07"
GEE_FINAL_END = pd.Timestamp("2025-09-30T23:30")   # later Earth Engine images are provisional
OPENDAP = "https://opendap.earthdata.nasa.gov/collections/{cid}/granules/{sn}.07%3A{name}.dap.nc4"
GRANULE = "https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/{sn}.07/{t:%Y}/{t:%j}/{name}"
RES = 0.1            # degrees
SUB = 3              # sub-cells per side of a 3 km target cell (IMERG cells are ~5-11 km)
THREADS = {"gee": 8, "gesdisc": 3}   # Earthdata asks for at most 3 concurrent connections
RETRIES = 10         # backoff 2, 4, ... 60 s (~6 min in all)
HALF = pd.Timedelta(minutes=30)


def product_version(run, access):
    where = (f"Earth Engine {GEE_COLLECTION}" if access == "gee"
             else f"GES DISC {RUNS[run][0]} v07 via OPeNDAP")
    doi = {"final": "10.5067/GPM/IMERG/3B-HH/07", "late": "10.5067/GPM/IMERG/3B-HH-L/07"}[run]
    return f"NASA GPM IMERG {VERSION} {run.capitalize()} run, half-hourly 0.1°, doi:{doi}; {where}"


def access(cfg, run):
    if run == "late":
        return "gesdisc"
    src = cfg.get("imerg_final_source", "gee")
    if src not in ("gee", "gesdisc"):
        raise SystemExit(f"imerg_final_source must be gee or gesdisc, not {src!r}")
    return src


def granule(run, t):
    """GES DISC file name of the half-hour starting at t."""
    e = t + HALF - pd.Timedelta(seconds=1)
    return (f"{RUNS[run][2]}.MS.MRG.3IMERG.{t:%Y%m%d}-S{t:%H%M%S}-E{e:%H%M%S}."
            f"{t.hour * 60 + t.minute:04d}.{VERSION}.HDF5")


# --- box and weights ------------------------------------------------------------------

@cache
def _sub_cells(region, window):
    """IMERG (lat index j, lon-0..360 index k) of every sub-cell of the window's cells."""
    grid = rtma.target_grid(region)
    r0, r1, c0, c1 = window
    off = (np.arange(SUB) + 0.5) / SUB - 0.5
    rr = np.arange(r0, r1)[:, None, None, None] + off[None, None, :, None]
    cc = np.arange(c0, c1)[None, :, None, None] + off[None, None, None, :]
    rr, cc = np.broadcast_arrays(rr, cc)
    lat = map_coordinates(grid.lat, [rr.ravel(), cc.ravel()], order=1, mode="nearest")
    lon = map_coordinates(grid.lon, [rr.ravel(), cc.ravel()], order=1, mode="nearest")  # 0..360, AK does not cross 0
    j = np.floor((lat + 90) / RES).astype(int)
    k = np.floor((lon % 360) / RES).astype(int) % 3600
    return j, k


@cache
def box(region, window):
    """(j0, j1, k0, k1), end exclusive: IMERG rows (lat index from the south) and
    columns (lon index from 0°E, 0..3599) covering the window."""
    j, k = _sub_cells(region, window)
    return int(j.min()), int(j.max()) + 1, int(k.min()), int(k.max()) + 1


@cache
def weights(region, window):
    """Sparse (target cells x box cells) matrix: share of a cell's sub-cells in each IMERG cell."""
    r0, r1, c0, c1 = window
    j0, j1, k0, k1 = box(region, window)
    j, k = _sub_cells(region, window)
    cell = np.repeat(np.arange((r1 - r0) * (c1 - c0)), SUB * SUB)
    pairs, count = np.unique(np.stack([cell, (j - j0) * (k1 - k0) + (k - k0)]), axis=1, return_counts=True)
    return csr_matrix(((count / SUB ** 2).astype("f4"), (pairs[0], pairs[1])),
                      shape=((r1 - r0) * (c1 - c0), (j1 - j0) * (k1 - k0)))


# --- readers: each returns the box (lat rows from the south, lon columns from k0), NaN = missing

@cache
def _ee():
    import ee
    import google.auth
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/earthengine",
                                           "https://www.googleapis.com/auth/cloud-platform"])
    ee.Initialize(credentials=creds, project=os.environ["GEE_PROJECT"])
    return ee


@cache
def _ee_ids(year):
    """Earth Engine image ids (start time YYYYMMDDhhmmss) present in a year."""
    ee = _ee()
    coll = ee.ImageCollection(GEE_COLLECTION).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
    return frozenset(coll.aggregate_array("system:index").getInfo())


def _read_gee(t, b):
    ee = _ee()
    j0, j1, k0, k1 = b
    if f"{t:%Y%m%d%H%M%S}" not in _ee_ids(t.year):
        return None
    grid = {"dimensions": {"width": k1 - k0, "height": j1 - j0},
            "affineTransform": {"scaleX": RES, "shearX": 0, "translateX": k0 * RES,   # wraps past 180°
                                "shearY": 0, "scaleY": -RES, "translateY": j1 * RES - 90},
            "crsCode": "EPSG:4326"}
    image = ee.Image(f"{GEE_COLLECTION}/{t:%Y%m%d%H%M%S}").select("precipitation")
    a = _retry(f"ee {t}", lambda: ee.data.computePixels(
        {"expression": image, "fileFormat": "NUMPY_NDARRAY", "grid": grid}))["precipitation"]
    return np.asarray(a, "f4")[::-1]     # north-up -> south first


@cache
def _token():
    path = os.environ.get("EARTHDATA_TOKEN_FILE")
    if not path:
        raise SystemExit("imerg: set EARTHDATA_TOKEN_FILE to the file holding an Earthdata user token")
    return Path(path).read_text().strip()


_local = threading.local()


def _session():
    """One kept-alive HTTP connection per worker thread."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers["Authorization"] = f"Bearer {_token()}"
    return _local.session


def _retry(what, call):
    for attempt in range(RETRIES):
        try:
            return call()
        except requests.HTTPError as err:
            if err.response.status_code in (400, 401, 403, 404):
                raise
            last = err
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as err:
            last = err
        except Exception as err:          # Earth Engine raises its own exception types
            if not type(err).__module__.startswith("ee"):
                raise
            last = err
        print(f"imerg: {what}: {last!r}, retry {attempt + 1}")
        time.sleep(min(60, 2 ** (attempt + 1)))
    raise last


def _get(url):
    r = _session().get(url, timeout=120)
    r.raise_for_status()
    return r.content


def _read_gesdisc(run, t, b):
    sn, cid, _ = RUNS[run]
    j0, j1, k0, k1 = b
    native = (np.arange(k0, k1) + 1800) % 3600       # GES DISC lon index runs from 180°W
    runs = np.split(native, np.flatnonzero(np.diff(native) != 1) + 1)
    parts = []
    for r in runs:
        ce = f"/Grid/precipitation[0][{r[0]}:{r[-1]}][{j0}:{j1 - 1}]"
        url = OPENDAP.format(cid=cid, sn=sn, name=granule(run, t)) + "?dap4.ce=" + urllib.parse.quote(ce)
        try:
            blob = _retry(f"{run} {t}", lambda: _get(url))
        except requests.HTTPError as err:
            if err.response.status_code == 404:
                return None
            if err.response.status_code == 403:
                raise SystemExit(f"imerg: GES DISC refused the request (403): check the token and "
                                 f"that the Earthdata account approved the GES DISC app") from err
            raise
        with h5py.File(io.BytesIO(blob), "r") as f:
            names = []
            f.visit(lambda n: names.append(n) if n.endswith("precipitation") else None)
            parts.append(np.asarray(f[names[0]][0], "f4"))          # (lon, lat)
    a = np.concatenate(parts, axis=0).T                              # (lat from the south, lon)
    a[a < -9000] = np.nan                                            # fill -9999.9
    return a


# --- source interface -----------------------------------------------------------------

def list_objects(cfg, region, start, end, run):
    if region != "ak":
        raise SystemExit("imerg: AK only (CONUS precip is URMA/RTMA or AORC)")
    how = access(cfg, run)
    window = rtma.window(cfg, region)
    r0, r1, c0, c1 = window
    j0, j1, k0, k1 = box(region, window)
    hours = pd.date_range(start.ceil("h"), end.floor("h"), freq="h")
    objects = []
    for day, h in hours.to_series().groupby(hours.floor("D")):
        h = pd.DatetimeIndex(h)
        halves = pd.date_range(h[0] - 2 * HALF, h[-1] - HALF, freq="30min")
        if how == "gee" and halves[-1] > GEE_FINAL_END:
            raise SystemExit(f"imerg: Earth Engine has no Final after {GEE_FINAL_END} "
                             "(later images are provisional); use imerg_final_source: gesdisc")
        sn = RUNS[run][0]
        urls = ([f"ee://{GEE_COLLECTION}/{t:%Y%m%d%H%M%S}" for t in halves] if how == "gee"
                else [GRANULE.format(sn=sn, t=t, name=granule(run, t)) for t in halves])
        objects.append({
            "source": f"imerg_{run}", "run": run, "access": how, "region": region,
            "hours": h, "halves": halves, "window": window, "box": (j0, j1, k0, k1),
            "url": " ".join(urls), "bytes": 4 * len(halves) * (j1 - j0) * (k1 - k0),
            "staging_bytes": 4 * len(h) * (r1 - r0) * (c1 - c0),
            "valid_start": h[0].isoformat(), "valid_end": h[-1].isoformat(),
            "product_version": product_version(run, how),
        })
    return objects


def fetch(obj, scratch):
    """The box for every half-hour of the object, as one .npz in scratch."""
    b = obj["box"]
    read = (lambda t: _read_gee(t, b)) if obj["access"] == "gee" else (lambda t: _read_gesdisc(obj["run"], t, b))
    with cf.ThreadPoolExecutor(THREADS[obj["access"]]) as ex:
        got = list(ex.map(read, obj["halves"]))
    shape = (b[1] - b[0], b[3] - b[2])
    present = np.array([g is not None for g in got])
    values = np.stack([g if g is not None else np.full(shape, np.nan, "f4") for g in got])
    if not present.all():
        print(f"imerg_{obj['run']}: {(~present).sum()} half-hours not found: "
              f"{[str(t) for t in obj['halves'][~present]]}")
    path = Path(scratch) / f"imerg_{obj['run']}_{obj['region']}_{obj['hours'][0]:%Y%m%d%H}.npz"
    np.savez(path, values=values, halves=obj["halves"].values, present=present)
    return path


def decode(path, obj, cfg, region):
    r0, r1, c0, c1 = obj["window"]
    W = weights(region, obj["window"])
    with np.load(path) as z:
        values, halves = z["values"], pd.DatetimeIndex(z["halves"])
    index = {t: i for i, t in enumerate(halves)}
    out = np.full((len(obj["hours"]), (r1 - r0) * (c1 - c0)), np.nan, "f4")
    for n, h in enumerate(obj["hours"]):
        x = 0.5 * (values[index[h - 2 * HALF]] + values[index[h - HALF]]).ravel()   # NaN if either is
        valid = np.isfinite(x)
        total, weight = W @ np.where(valid, x, 0), W @ valid.astype("f4")
        out[n] = np.where(weight > 0, total / np.maximum(weight, 1e-12), np.nan)
    ds = xr.Dataset({"precip": (("time", "y", "x"), out.reshape(len(obj["hours"]), r1 - r0, c1 - c0))},
                    coords={"time": obj["hours"], "y": np.arange(r0, r1), "x": np.arange(c0, c1)})
    ds.precip.attrs.update(units="mm h-1", long_name=f"IMERG {VERSION} {obj['run']} run precipitation, mean "
                           "rate over the hour ending at time (two half-hours); NaN if either is missing")
    ds.y.attrs["long_name"] = "target grid row (south to north)"
    ds.x.attrs["long_name"] = "target grid column (west to east)"
    ds.attrs["fmpipe_grid_reference"] = rtma.target_grid(region).reference
    ds.attrs["fmpipe_imerg_access"] = obj["access"]
    ds.attrs["fmpipe_imerg_box"] = "lat index %d:%d, lon index from 0°E %d:%d (0.1° cells)" % obj["box"]
    return ds
