"""RTMA CONUS from Google Earth Engine `NOAA/NWS/RTMA`.

Used for 2011-10-01 to 2013-03-18, before RTMA on AWS starts, and for later hours missing in
both URMA and AWS RTMA. Values equal the AWS GRIB2 files cell for cell.

Pixels are read with ee.data.computePixels on each image's own grid, cut to the target
window, so nothing is resampled. GEE images are north-up: rows are flipped here to the
south-first order of the GRIB2 files. TMP and DPT are in degC in GEE.

Precip (ACPC01): GEE labels the 1 h accumulation by its start, so the hour ending at H is
image H-1. The labelling changes between 2021-12-31T18 and 2022-01-01T18; later hours are left
NaN. Cells outside the precip analysis are masked in GEE and become NaN here.

One object = one valid hour. Auth: a service-account key in $GOOGLE_APPLICATION_CREDENTIALS
and the Cloud project in $GEE_PROJECT.
"""

import os
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fmpipe.sources import rtma

PRODUCT_VERSION = "NCEP RTMA as ingested in Google Earth Engine NOAA/NWS/RTMA"
COLLECTION = "NOAA/NWS/RTMA"
BANDS = {"t2m": "TMP", "d2m": "DPT", "wspd": "WIND", "wdir": "WDIR", "gust": "GUST"}
PRECIP_LAST_IMAGE = pd.Timestamp("2021-12-31T18")
REFERENCE_IMAGE = "2013031900"   # on the target 2145x1377 grid
MAX_BANDS_PER_REQUEST = 2        # request limit 50,331,648 B incl. masks (~5 B per cell)


@cache
def _ee():
    import ee
    import google.auth
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/earthengine",
                                           "https://www.googleapis.com/auth/cloud-platform"])
    ee.Initialize(credentials=creds, project=os.environ["GEE_PROJECT"])
    return ee


@cache
def _reference_transform():
    ee = _ee()
    band = ee.Image(f"{COLLECTION}/{REFERENCE_IMAGE}").select("TMP").getInfo()["bands"][0]
    return band["crs_transform"]


def _ids(start, end):
    """Image ids (YYYYMMDDHH) present in [start, end], one request per year."""
    ee, ids = _ee(), []
    for y in range(start.year, end.year + 1):
        a, b = max(start, pd.Timestamp(f"{y}-01-01")), min(end, pd.Timestamp(f"{y}-12-31T23"))
        coll = ee.ImageCollection(COLLECTION).filterDate(a.isoformat(), (b + pd.Timedelta(hours=1)).isoformat())
        ids += coll.aggregate_array("system:index").getInfo()
    return set(ids)


def list_objects(cfg, region, start, end, hours=None):
    """One object per valid hour in start..end (only `hours`, if given) with a GEE image."""
    if region != "conus":
        raise SystemExit("rtma_gee covers CONUS only")
    names = rtma.MET + (["gust"] if cfg.get("download_gust") else []) + ["precip"]
    r0, r1, c0, c1 = rtma.window(cfg, region)
    ids = _ids(start - pd.Timedelta(hours=1), end)
    objects = []
    for t in pd.date_range(start, end, freq="h"):
        if hours is not None and t not in hours:
            continue
        met = f"{t:%Y%m%d%H}"
        image = t - pd.Timedelta(hours=1)
        pcp = f"{image:%Y%m%d%H}" if image <= PRECIP_LAST_IMAGE else None
        found = [i for i in (met, pcp) if i in ids]
        if not found:
            continue
        objects.append({
            "source": "rtma_gee", "region": region, "time": t, "vars": names,
            "window": (r0, r1, c0, c1),
            "met_image": met if met in ids else None,
            "precip_image": pcp if pcp in ids else None,
            "url": " ".join(f"ee://{COLLECTION}/{i}" for i in found),
            "bytes": 4 * len(names) * (r1 - r0) * (c1 - c0),
            "staging_bytes": 4 * len(names) * (r1 - r0) * (c1 - c0),
            "valid_start": t.isoformat(), "valid_end": t.isoformat(),
        })
    return objects


def _read(image_id, bands, window):
    """{band: north-up array} for the target window, read on the image's own grid.

    Bands absent from an image (1x1 placeholders in GEE, or missing from the band list,
    e.g. ACPC01 in some images) are skipped and stay NaN in staging.
    """
    ee = _ee()
    image = ee.Image(f"{COLLECTION}/{image_id}")
    info = {b["id"]: b for b in image.getInfo()["bands"]}
    ref = _reference_transform()
    dx = ref[0]
    r0, r1, c0, c1 = window
    ny = rtma.target_grid("conus").ny
    present = [b for b in bands if b in info and info[b]["dimensions"] != [1, 1]]
    if absent := [b for b in bands if b not in info]:
        print(f"rtma_gee {image_id}: no band {', '.join(absent)} in the image; left NaN", flush=True)
    out = {}
    for k in range(0, len(present), MAX_BANDS_PER_REQUEST):
        group = present[k:k + MAX_BANDS_PER_REQUEST]
        tr = info[group[0]]["crs_transform"]
        # Offsets of this image's grid relative to the target grid, in cells (0
        # for 2145x1377 images, 200 columns and 220 rows from the top for 2345x1597).
        dc, dk = (ref[2] - tr[2]) / dx, (tr[5] - ref[5]) / dx
        if max(abs(dc - round(dc)), abs(dk - round(dk))) > 0.05:
            raise ValueError(f"{image_id}: grid not aligned with the target ({dc}, {dk})")
        expr = image.select(group).toFloat()
        if group == ["ACPC01"]:
            expr = expr.addBands(image.select("ACPC01").mask().rename("mask").toFloat())
        grid = {"dimensions": {"width": c1 - c0, "height": r1 - r0},
                "affineTransform": {"scaleX": dx, "shearX": 0, "shearY": 0, "scaleY": -dx,
                                    "translateX": tr[2] + (c0 + round(dc)) * dx,
                                    "translateY": tr[5] - (ny - r1 + round(dk)) * dx},
                "crsWkt": info[group[0]]["crs"]}
        arr = ee.data.computePixels({"expression": expr, "fileFormat": "NUMPY_NDARRAY",
                                     "grid": grid})
        for name in arr.dtype.names:
            out[name] = np.asarray(arr[name], "f4")
    return out


def fetch(obj, scratch):
    """The hour's bands as GEE returns them (north-up, degC), saved as .npz in scratch."""
    arrays = {}
    if obj["met_image"]:
        bands = [BANDS[v] for v in obj["vars"] if v in BANDS]
        arrays.update(_read(obj["met_image"], bands, obj["window"]))
    if obj["precip_image"]:
        arrays.update(_read(obj["precip_image"], ["ACPC01"], obj["window"]))
    path = Path(scratch) / f"rtma_gee_conus_{obj['time']:%Y%m%d%H}.npz"
    np.savez(path, **arrays)
    return path


def decode(path, obj, cfg, region):
    r0, r1, c0, c1 = obj["window"]
    raw = dict(np.load(path))
    fields = {v: np.full((r1 - r0, c1 - c0), np.nan, "f4") for v in obj["vars"]}
    for v, band in BANDS.items():
        if v in fields and band in raw:
            fields[v] = raw[band][::-1] + (273.15 if v in ("t2m", "d2m") else 0)
    if "ACPC01" in raw:
        fields["precip"] = np.where(raw["mask"] > 0, raw["ACPC01"], np.nan)[::-1]
    ds = xr.Dataset({v: (("time", "y", "x"), f[None].astype("f4")) for v, f in fields.items()},
                    coords={"time": [obj["time"]], "y": np.arange(r0, r1), "x": np.arange(c0, c1)})
    for v in ds.data_vars:
        ds[v].attrs["units"] = rtma.UNITS[v]
    ds.y.attrs["long_name"] = "target grid row (south to north)"
    ds.x.attrs["long_name"] = "target grid column (west to east)"
    ds.attrs["fmpipe_grid_reference"] = rtma.target_grid(region).reference
    return ds
