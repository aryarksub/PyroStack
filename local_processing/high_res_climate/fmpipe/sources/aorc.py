"""AORC v1.1 hourly precipitation from s3://noaa-nws-aorc-v1-1-1km, CONUS (`best` variant).

Yearly Zarr v2 stores, `APCP_surface` int16 x 0.1 mm, fill -32767, chunks 144 h x 128 x
256 on a 1/120° lat/lon grid of cell centres (20-55°N, 130-60°W). Values are the total
for the hour ending at the time stamp.

One object = one 144 h time chunk of one year, clipped to --start/--end. `fetch` copies
the compressed chunks that cover the target window; `decode` decompresses and remaps them.

Regridding (first-order conservative, as in nsrdb.py): each target cell is split into
SUB x SUB sub-cells, each sub-cell takes the AORC cell it falls in, and the cell value is
the mean over sub-cells with data. Cells with no data (ocean, outside AORC, masked
hours such as 2024-06-18) are NaN. The weights are cached under {store}/static/aorc/.

The download log's product version includes the date the year's store was last written (S3
LastModified), since NOAA regenerates stores from time to time.
"""

import json
from functools import cache
from pathlib import Path

import numcodecs
import numpy as np
import pandas as pd
import s3fs
import xarray as xr
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_matrix

from fmpipe.common import save_atomic
from fmpipe.sources import rtma

PRODUCT_VERSION = "NOAA OWP AORC v1.1 1 km, s3://noaa-nws-aorc-v1-1-1km"
BUCKET = "noaa-nws-aorc-v1-1-1km"
VAR = "APCP_surface"
SUB = 4              # sub-cells per side of a target cell (AORC cells are ~0.7-0.9 km)


@cache
def _fs():
    return s3fs.S3FileSystem(anon=True)


@cache
def store(year):
    """Array layout of one year's APCP_surface, its grid, time stamps and write date."""
    root = f"{BUCKET}/{year}.zarr"
    meta = json.loads(_fs().cat(f"{root}/.zmetadata"))["metadata"]
    za = meta[f"{VAR}/.zarray"]
    attrs = meta[f"{VAR}/.zattrs"]
    if (za["dtype"], za["compressor"]["id"], za["order"], za.get("filters"), za.get("dimension_separator")) \
            != ("<i2", "zstd", "C", None, "."):
        raise ValueError(f"{root}: unexpected {VAR} encoding {za}")
    ds = xr.open_zarr(_fs().get_mapper(root), consolidated=True)
    lat, lon = ds.latitude.values, ds.longitude.values
    step = 1 / 120
    if abs(lat[0] - 20) > 1e-6 or abs(lon[0] + 130) > 1e-6 or np.abs(np.diff(lat) - step).max() > 1e-4 \
            or np.abs(np.diff(lon) - step).max() > 1e-4:
        raise ValueError(f"{root}: unexpected AORC grid")
    times = pd.DatetimeIndex(ds.time.values)
    if len(times) != za["shape"][0] or (np.diff(times.values) != np.timedelta64(1, "h")).any():
        raise ValueError(f"{root}: time axis is not complete and hourly")
    sizes = {Path(e["name"]).name: e["size"] for e in _fs().ls(f"{root}/{VAR}", detail=True)
             if e["type"] == "file"}
    modified = _fs().info(f"{root}/{VAR}/.zarray")["LastModified"]
    return {"root": root, "shape": za["shape"], "chunks": za["chunks"], "fill": za["fill_value"] if za["fill_value"] is not None else attrs["_FillValue"],
            "scale": float(attrs["scale_factor"]), "times": times, "sizes": sizes,
            "modified": f"{modified:%Y-%m-%d}", "nlat": len(lat), "nlon": len(lon)}


def _sub_lat_lon(region, window):
    """Lat/lon (lon in -180..180) of every sub-cell of the window's target cells."""
    grid = rtma.target_grid(region)
    r0, r1, c0, c1 = window
    off = (np.arange(SUB) + 0.5) / SUB - 0.5
    rr = np.arange(r0, r1)[:, None, None, None] + off[None, None, :, None]
    cc = np.arange(c0, c1)[None, :, None, None] + off[None, None, None, :]
    rr, cc = np.broadcast_arrays(rr, cc)
    lat = map_coordinates(grid.lat, [rr.ravel(), cc.ravel()], order=1, mode="nearest")
    lon = map_coordinates(grid.lon, [rr.ravel(), cc.ravel()], order=1, mode="nearest")
    return lat, (lon + 180) % 360 - 180


@cache
def chunk_box(region, window):
    """AORC chunk rows (i0, i1) and columns (j0, j1) covering the window (end exclusive)."""
    lat, lon = _sub_lat_lon(region, window)
    i = np.round((lat - 20) * 120).astype(int)
    j = np.round((lon + 130) * 120).astype(int)
    s = store(2020)   # the layout is the same every year (checked in store() per year)
    ok = (i >= 0) & (i < s["nlat"]) & (j >= 0) & (j < s["nlon"])
    if not ok.any():
        raise SystemExit("aorc: the target window lies outside the AORC grid")
    ci, cj = s["chunks"][1], s["chunks"][2]
    return i[ok].min() // ci, i[ok].max() // ci + 1, j[ok].min() // cj, j[ok].max() // cj + 1


def weights(region, window, cache_dir, write=False):
    """Sub-cell weights (fraction of a target cell's sub-cells in each AORC cell of
    chunk_box). Rows need not sum to 1: decode divides by the weight of cells with data."""
    r0, r1, c0, c1 = window
    path = Path(cache_dir) / f"weights_{region}_{r0}_{r1}_{c0}_{c1}.npz"
    if path.exists():
        with np.load(path) as z:
            return dict(z)
    ci0, ci1, cj0, cj1 = chunk_box(region, window)
    s = store(2020)
    ci, cj = s["chunks"][1], s["chunks"][2]
    lat, lon = _sub_lat_lon(region, window)
    i = np.round((lat - 20) * 120).astype(int) - ci0 * ci
    j = np.round((lon + 130) * 120).astype(int) - cj0 * cj
    ni, nj = (ci1 - ci0) * ci, (cj1 - cj0) * cj
    cell = np.repeat(np.arange((r1 - r0) * (c1 - c0)), SUB * SUB)
    ok = (i >= 0) & (i < ni) & (j >= 0) & (j < nj)
    pairs, count = np.unique(np.stack([cell[ok], i[ok] * nj + j[ok]]), axis=1, return_counts=True)
    w = {"rows": pairs[0], "cols": pairs[1], "w": (count / (SUB * SUB)).astype("f4"),
         "shape": np.array([(r1 - r0) * (c1 - c0), ni * nj])}
    if write:
        save_atomic(path, np.savez, **w)
    return w


def list_objects(cfg, region, start, end):
    if region != "conus":
        raise SystemExit("aorc: CONUS only (AK precip is IMERG)")
    window = rtma.window(cfg, region)
    r0, r1, c0, c1 = window
    ci0, ci1, cj0, cj1 = chunk_box(region, window)
    objects = []
    for year in range(start.year, end.year + 1):
        s = store(year)
        tc = s["chunks"][0]
        for k in range(-(-len(s["times"]) // tc)):
            block = s["times"][k * tc:(k + 1) * tc]
            hours = block[(block >= start) & (block <= end)]
            if hours.empty:
                continue
            keys = [f"{k}.{a}.{b}" for a in range(ci0, ci1) for b in range(cj0, cj1)]
            objects.append({
                "source": "aorc", "region": region, "year": year, "tchunk": k, "keys": keys,
                "hours": hours, "window": window, "cache": Path(cfg["paths"]["store"]) / "static" / "aorc",
                "url": f"https://{BUCKET}.s3.amazonaws.com/{year}.zarr/{VAR}",
                "bytes": sum(s["sizes"].get(key, 0) for key in keys),
                "staging_bytes": 4 * len(hours) * (r1 - r0) * (c1 - c0),
                "valid_start": hours[0].isoformat(), "valid_end": hours[-1].isoformat(),
                "product_version": f"{PRODUCT_VERSION}; {year}.zarr written {s['modified']}",
            })
    return objects


def fetch(obj, scratch):
    """The compressed chunks of this object, as one .npz in scratch (keys = chunk names)."""
    weights(obj["region"], obj["window"], obj["cache"], write=True)
    root = store(obj["year"])["root"]
    missing = [k for k in obj["keys"] if k not in store(obj["year"])["sizes"]]
    if missing:
        raise ValueError(f"aorc: chunks missing from {root}: {missing[:5]}")
    blobs = _fs().cat([f"{root}/{VAR}/{k}" for k in obj["keys"]])
    path = Path(scratch) / f"aorc_{obj['year']}_{obj['tchunk']:02d}.npz"
    np.savez(path, **{k: np.frombuffer(blobs[f"{root}/{VAR}/{k}"], "u1") for k in obj["keys"]})
    return path


@cache
def _per_chunk(region, window, cache_dir):
    """The weights split by AORC chunk: {(a, b): (target cells, csr from chunk cells)}."""
    w = weights(region, window, cache_dir)
    ci0, ci1, cj0, cj1 = chunk_box(region, window)
    ci, cj = store(2020)["chunks"][1:]
    nj = (cj1 - cj0) * cj
    i, j = np.divmod(w["cols"], nj)
    a, b = i // ci + ci0, j // cj + cj0
    local = (i % ci) * cj + j % cj
    out = {}
    for key in set(zip(a.tolist(), b.tolist())):
        sel = (a == key[0]) & (b == key[1])
        cells, row = np.unique(w["rows"][sel], return_inverse=True)
        out[key] = (cells, csr_matrix((w["w"][sel], (row, local[sel])), shape=(len(cells), ci * cj)))
    return out


def decode(path, obj, cfg, region):
    """Remap chunk by chunk."""
    s = store(obj["year"])
    tc, ci, cj = s["chunks"]
    steps = s["times"].get_indexer(obj["hours"]) - obj["tchunk"] * tc
    r0, r1, c0, c1 = obj["window"]
    total = np.zeros((len(steps), (r1 - r0) * (c1 - c0)), "f4")
    weight = np.zeros_like(total)
    zstd = numcodecs.Zstd()
    with np.load(path) as z:
        for (a, b), (cells, W) in _per_chunk(region, obj["window"], obj["cache"]).items():
            raw = zstd.decode(z[f"{obj['tchunk']}.{a}.{b}"].tobytes())
            values = np.frombuffer(raw, "<i2").reshape(tc, ci * cj)[steps]
            valid = values != s["fill"]
            x = np.where(valid, values * np.float32(s["scale"]), 0).astype("f4")
            total[:, cells] += (W @ x.T).T
            weight[:, cells] += (W @ valid.T.astype("f4")).T
    precip = np.where(weight > 0, total / np.maximum(weight, 1e-12), np.nan).astype("f4")
    ds = xr.Dataset({"precip": (("time", "y", "x"), precip.reshape(len(steps), r1 - r0, c1 - c0))},
                    coords={"time": obj["hours"], "y": np.arange(r0, r1), "x": np.arange(c0, c1)})
    ds.precip.attrs.update(units="mm h-1", long_name="AORC v1.1 precipitation, total for the hour "
                           "ending at time; NaN where AORC has no data")
    ds.y.attrs["long_name"] = "target grid row (south to north)"
    ds.x.attrs["long_name"] = "target grid column (west to east)"
    ds.attrs["fmpipe_grid_reference"] = rtma.target_grid(region).reference
    return ds
