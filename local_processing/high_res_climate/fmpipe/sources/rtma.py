"""RTMA analyses on AWS, CONUS and AK. urma.py reuses this module for the URMA buckets.

One object = one valid hour: TMP, DPT, WIND, WDIR (and GUST if the config sets
`download_gust: true`) from the analysis file by byte range, plus for CONUS the hourly precip
file. Missing files or fields come out as NaN.

Target grids are read from a reference GRIB2 message (REFERENCE): CONUS is the original NDFD
2145x1377 grid, and later, larger layouts are cropped to it by index; AK is the 3 km 1649x1105
grid, and the 5.95 km grid used before 2014-01-29 is refined 2x by bilinear interpolation.

WIND and WDIR are used as is (WDIR is earth-relative). Storage units: K, m s-1, degrees,
mm h-1 (precip is hour-ending at the valid hour).
"""

import re
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import eccodes
import numpy as np
import pandas as pd
import s3fs
import xarray as xr

PRODUCT_VERSION = "NCEP RTMA as archived in s3://noaa-rtma-pds"

PRODUCTS = {
    ("rtma", "conus"): ("noaa-rtma-pds", "rtma2p5"),
    ("rtma", "ak"): ("noaa-rtma-pds", "akrtma"),
    ("urma", "conus"): ("noaa-urma-pds", "urma2p5"),
    ("urma", "ak"): ("noaa-urma-pds", "akurma"),
}

# Hourly precip file for the hour ending at {ts} (RTMA from 2013-03-19, URMA 1 h from
# 2017-12-05 and renamed by 2018-12). AK has no hourly precip on AWS.
PRECIP_FILE = {
    "rtma": r"rtma2p5\.{ts}\.pcp\.184\.grb2",
    "urma": r"(pcpurma_g184\.{ts}\.01h|urma2p5\.{ts}\.pcp_01h\.wexp)\.grb2",
}

# Message that defines each target grid.
REFERENCE = {
    "conus": "noaa-rtma-pds/rtma2p5.20130319/rtma2p5.t00z.2dvaranl_ndfd.grb2",
    "ak": "noaa-rtma-pds/akrtma.20140129/akrtma.t00z.2dvaranl_ndfd_3p0.grb2",
}

# GRIB2 (discipline, parameterCategory, parameterNumber) and .idx names -> staging names.
PARAMS = {(0, 0, 0): "t2m", (0, 0, 6): "d2m", (0, 2, 0): "wdir", (0, 2, 1): "wspd",
          (0, 2, 22): "gust", (0, 1, 8): "precip"}
IDX_NAMES = {"TMP": "t2m", "DPT": "d2m", "WDIR": "wdir", "WIND": "wspd", "GUST": "gust",
             "APCP": "precip"}
UNITS = {"t2m": "K", "d2m": "K", "wspd": "m s-1", "wdir": "degree", "gust": "m s-1",
         "precip": "mm h-1"}
MET = ["t2m", "d2m", "wspd", "wdir"]


MAX_DOWNLOAD_THREADS = 32


@cache
def _fs():
    return s3fs.S3FileSystem(anon=True)


@cache
def _listing(directory):
    """{file name: size} of one day directory; empty if it does not exist."""
    try:
        return {Path(e["name"]).name: e["size"] for e in _fs().ls(directory, detail=True)}
    except FileNotFoundError:
        return {}


def _https(key):
    bucket, path = key.split("/", 1)
    return f"https://{bucket}.s3.amazonaws.com/{path}"


def _analysis(product, region, t):
    """(key, size) of the analysis file valid at t, or None.

    When several layouts exist for an hour, the newest is taken (_wexp > _ext > plain,
    _3p0 > 5.95 km); all of them crop to the target grid.
    """
    bucket, prefix = PRODUCTS[product, region]
    directory = f"{bucket}/{prefix}.{t:%Y%m%d}"
    pattern = re.compile(rf"{prefix}\.t{t:%H}z\.2dvaranl_ndfd(_3p0)?\.grb2(_ext|_wexp)?")
    names = [n for n in _listing(directory) if pattern.fullmatch(n)]
    if not names:
        return None
    name = max(names, key=lambda n: ("_wexp" in n, "_ext" in n, "_3p0" in n))
    return f"{directory}/{name}", _listing(directory)[name]


def _precip(product, t):
    """(key, size) of the CONUS hourly precip file for the hour ending at t, or None."""
    bucket, prefix = PRODUCTS[product, "conus"]
    pattern = re.compile(PRECIP_FILE[product].format(ts=f"{t:%Y%m%d%H}"))
    for day in sorted({t.date(), (t - pd.Timedelta(hours=1)).date()}):
        directory = f"{bucket}/{prefix}.{day:%Y%m%d}"
        for name, size in _listing(directory).items():
            if pattern.fullmatch(name):
                return f"{directory}/{name}", size
    return None


def message_index(key, size):
    """[(start, end, staging name or None)] for each GRIB2 message of a file.

    Uses the .idx inventory where it exists; otherwise reads the first 4 KB of each
    message and takes the parameter from section 4.
    """
    fs = _fs()
    try:
        lines = [l.split(":") for l in fs.cat(key + ".idx").decode().splitlines() if l]
        starts = [int(l[1]) for l in lines] + [size]
        return [(starts[k], starts[k + 1], IDX_NAMES.get(l[3])) for k, l in enumerate(lines)]
    except FileNotFoundError:
        pass
    out, pos = [], 0
    while pos < size:
        head = fs.cat_file(key, start=pos, end=min(pos + 4096, size))
        if head[:4] != b"GRIB" or head[7] != 2:
            raise ValueError(f"not a GRIB2 message at byte {pos} of {key}")
        length = int.from_bytes(head[8:16], "big")
        i, name = 16, None
        while i + 11 <= len(head):          # walk sections 1, 2, 3 to section 4
            section_length, number = int.from_bytes(head[i:i + 4], "big"), head[i + 4]
            if number == 4:
                name = PARAMS.get((head[6], head[i + 9], head[i + 10]))
                break
            i += section_length
        out.append((pos, pos + length, name))
        pos += length
    return out


def _get(h, key):
    return eccodes.codes_get(h, key)


def _field(h, key="values"):
    """A message's values (or latitudes/longitudes) as a south-first (ny, nx) array."""
    nx, ny = _get(h, "Nx"), _get(h, "Ny")
    v = eccodes.codes_get_array(h, key).reshape(ny, nx)
    if not _get(h, "jScansPositively"):
        v = v[::-1]
    # Missing cells come either from a bitmap (RTMA pcp.184) or from complex packing's
    # missing-value management (e.g. URMA pcp_01h.wexp 2018-2020); both decode to missingValue.
    if key == "values" and (_get(h, "bitmapPresent")
                            or (eccodes.codes_is_defined(h, "missingValueManagementUsed")
                                and _get(h, "missingValueManagementUsed"))):
        v = np.where(v == _get(h, "missingValue"), np.nan, v)
    return v


@cache
def target_grid(region):
    """Target grid read from the REFERENCE message: shape, Dx, lat/lon of the cell centres,
    and the projection as a PROJ string (ecCodes `projTargetString`; spherical earth)."""
    fs, key = _fs(), REFERENCE[region]
    length = int.from_bytes(fs.cat_file(key, start=8, end=16), "big")
    h = eccodes.codes_new_from_message(fs.cat_file(key, start=0, end=length))
    try:
        lat, lon = _field(h, "latitudes"), _field(h, "longitudes")
        return SimpleNamespace(ny=_get(h, "Ny"), nx=_get(h, "Nx"), dx=_get(h, "DxInMetres"),
                               lat=lat, lon=lon % 360, proj=_get(h, "projTargetString"),
                               reference=_https(key))
    finally:
        eccodes.codes_release(h)


def window(cfg, region):
    """(r0, r1, c0, c1) of the target grid to keep: the config `window` (row, col of the
    south-west cell and size, in target-grid indices), else the config bbox, else
    everything."""
    win = cfg.get("window")
    if win and region == cfg.get("region"):
        return win["row"], win["row"] + win["size"], win["col"], win["col"] + win["size"]
    grid = target_grid(region)
    box = cfg.get("bbox")
    if not box or region != cfg.get("region"):
        return 0, grid.ny, 0, grid.nx
    inside = ((grid.lat >= box["lat_min"]) & (grid.lat <= box["lat_max"])
              & (grid.lon >= box["lon_min"] % 360) & (grid.lon <= box["lon_max"] % 360))
    rows, cols = np.flatnonzero(inside.any(axis=1)), np.flatnonzero(inside.any(axis=0))
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def refine2(v, angle=False):
    """Bilinear 2x refinement onto a grid where every other node coincides.

    Directions are interpolated as unit vectors so 350° and 10° average to 0°, not 180°.
    """
    if angle:
        r = np.deg2rad(v)
        return np.rad2deg(np.arctan2(refine2(np.sin(r)), refine2(np.cos(r)))) % 360
    ny, nx = v.shape
    out = np.empty((2 * ny - 1, 2 * nx - 1), v.dtype)
    out[::2, ::2] = v
    out[::2, 1::2] = (v[:, :-1] + v[:, 1:]) / 2
    out[1::2] = (out[:-2:2] + out[2::2]) / 2
    return out


_OFFSETS = {}


def to_target(h, name, grid):
    """One message on the target grid: refine 5.95 -> 3 km if needed, then crop by index.

    The crop offset is where the target's first cell centre lies on the message grid
    (found from the message's own lat/lon, once per layout).
    """
    ratio = _get(h, "DxInMetres") / grid.dx
    if abs(ratio - round(ratio)) > 1e-3 or round(ratio) not in (1, 2):
        raise ValueError(f"unexpected grid spacing {_get(h, 'DxInMetres')} m")
    layout = tuple(_get(h, k) for k in ("Nx", "Ny", "latitudeOfFirstGridPointInDegrees",
                                        "longitudeOfFirstGridPointInDegrees", "DxInMetres"))
    if layout not in _OFFSETS:
        lat, lon = _field(h, "latitudes"), _field(h, "longitudes")
        d = np.hypot(lat - grid.lat[0, 0], (lon - grid.lon[0, 0] + 180) % 360 - 180)
        j, i = np.unravel_index(np.argmin(d), d.shape)
        if d[j, i] > 0.002:   # degrees; the 2015/16 earth-radius change moves cells <= 25 m
            raise ValueError(f"target grid origin is not a node of layout {layout}")
        _OFFSETS[layout] = (j * round(ratio), i * round(ratio))
    v = _field(h)
    if round(ratio) == 2:
        v = refine2(v, angle=name == "wdir")
    j, i = _OFFSETS[layout]
    v = v[j:j + grid.ny, i:i + grid.nx]
    if v.shape != (grid.ny, grid.nx):
        raise ValueError(f"layout {layout} does not cover the target grid")
    return v


def list_objects(cfg, region, start, end, product="rtma", analysis_hours=None):
    """One object per hour: the analysis messages (byte ranges) and, for CONUS, the
    hourly precip file. With `analysis_hours` (download --fill-for), the analysis is
    fetched only for those hours; precip is still fetched every hour."""
    names = MET + (["gust"] if cfg.get("download_gust") else []) + (["precip"] if region == "conus" else [])
    r0, r1, c0, c1 = window(cfg, region)
    objects = []
    for t in pd.date_range(start, end, freq="h"):
        analysis = _analysis(product, region, t) if analysis_hours is None or t in analysis_hours else None
        precip = _precip(product, t) if region == "conus" else None
        files = [f for f in (analysis, precip) if f]
        if not files:
            continue
        objects.append({
            "source": product, "region": region, "time": t, "vars": names,
            "analysis": analysis, "precip": precip,
            "url": " ".join(_https(k) for k, _ in files),
            "bytes": sum(s for _, s in files),   # whole files: an upper bound on byte ranges
            "staging_bytes": 4 * len(names) * (r1 - r0) * (c1 - c0),
            "valid_start": t.isoformat(), "valid_end": t.isoformat(),
        })
    return objects


def fetch(obj, scratch):
    """Needed analysis messages (byte ranges) + the precip file, concatenated in scratch."""
    keys, starts, ends = [], [], []
    if obj["analysis"]:
        key, size = obj["analysis"]
        for start, end, name in message_index(key, size):
            if name in obj["vars"]:
                keys.append(key); starts.append(start); ends.append(end)
    if obj["precip"]:
        key, size = obj["precip"]
        keys.append(key); starts.append(0); ends.append(size)
    blobs = _fs().cat_ranges(keys, starts, ends) if keys else []
    path = Path(scratch) / f"{obj['source']}_{obj['region']}_{obj['time']:%Y%m%d%H}.grb2"
    path.write_bytes(b"".join(blobs))
    return path


def decode(path, obj, cfg, region):
    grid = target_grid(region)
    r0, r1, c0, c1 = window(cfg, region)
    fields = {v: np.full((r1 - r0, c1 - c0), np.nan, "f4") for v in obj["vars"]}
    with open(path, "rb") as f:
        while (h := eccodes.codes_grib_new_from_file(f)) is not None:
            try:
                name = PARAMS.get((_get(h, "discipline"), _get(h, "parameterCategory"),
                                   _get(h, "parameterNumber")))
                if name in fields:
                    fields[name] = to_target(h, name, grid)[r0:r1, c0:c1].astype("f4")
            finally:
                eccodes.codes_release(h)
    ds = xr.Dataset({v: (("time", "y", "x"), f[None]) for v, f in fields.items()},
                    coords={"time": [obj["time"]], "y": np.arange(r0, r1), "x": np.arange(c0, c1)})
    for v in ds.data_vars:
        ds[v].attrs["units"] = UNITS[v]
    ds.y.attrs["long_name"] = "target grid row (south to north)"
    ds.x.attrs["long_name"] = "target grid column (west to east)"
    ds.attrs["fmpipe_grid_reference"] = grid.reference
    return ds
