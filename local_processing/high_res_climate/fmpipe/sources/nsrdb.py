"""NSRDB solar (GHI) from s3://nrel-pds-nsrdb, CONUS and AK.

CONUS: GOES aggregated v4.0.0 (0.04°, 30 min). AK: aggregated where the target cell centre
is south of 60°N, Polar v4.0.0 (hourly) north of it, no blending.

The yearly .h5 files hold every variable for every site (~1.6 TB); only `ghi` is read. Its
chunks (uncompressed) are located once per file from the HDF5 chunk index; then the needed
time rows of the needed site-chunks are read by S3 byte range.

Values are instantaneous at their UTC time stamp. The hour ending at H is the trapezoid over
(H-1, H]: weights 1/4, 1/2, 1/4 on H-1:00, H-0:30, H (aggregated) and 1/2, 1/2 on H-1, H
(Polar). A missing sample renormalizes the others and sets the staging coordinate
`ghi_complete` to False (fill flag 11).

Regridding: each target cell is split into 4 x 4 sub-cells, each sub-cell takes its nearest
NSRDB site (a site stands for the area around it), and the cell value is the mean over its
sub-cells, i.e. first-order conservative. Cells with no site within 6 km are NaN.

One object = 7 days of hours. Site coordinates, chunk offsets and remap weights are cached
under {store}/static/nsrdb/.
"""

from functools import cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import s3fs
import xarray as xr
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from fmpipe.common import save_atomic
from fmpipe.sources import rtma

PRODUCT_VERSION = "NSRDB v4.0.0 (GOES aggregated 4 km 30 min; Polar hourly), s3://nrel-pds-nsrdb"
PRODUCTS = {   # S3 key, minutes between samples
    "aggregated": ("nrel-pds-nsrdb/GOES/aggregated/v4.0.0/nsrdb_{year}.h5", 30),
    "polar": ("nrel-pds-nsrdb/polar/v4.0.0/nsrdb_polar_irradiance_{year}.h5", 60),
}
TRAPEZOID = {30: (0.25, 0.5, 0.25), 60: (0.5, 0.5)}   # weights on H-1 ... H
SPLIT_LAT = 60.0     # AK: aggregated south, Polar north
SUB = 4              # sub-cells per side for the area weights
MAX_KM = 6.0         # farther than this from every site: no value
OBJECT_DAYS = 7
REQUESTS_PER_BATCH = 256   # range GETs held in memory at once


@cache
def _fs():
    return s3fs.S3FileSystem(anon=True, default_block_size=2**21)


def _open(key):
    return h5py.File(_fs().open(key, "rb", cache_type="none"), "r")


def _https(key):
    bucket, path = key.split("/", 1)
    return f"https://{bucket}.s3.amazonaws.com/{path}"


_MEMORY = {}


def _cached(path, build, write):
    """Load a cache .npz, else build it (and save it when `write`)."""
    path = Path(path)
    if path not in _MEMORY:
        if path.exists():
            with np.load(path) as z:
                _MEMORY[path] = dict(z)
        else:
            _MEMORY[path] = build()
    if write and not path.exists():   # also when it was first built without writing (dry run)
        save_atomic(path, np.savez, **_MEMORY[path])
    return _MEMORY[path]


def site_coords(product, cache_dir, write=False):
    """Site latitude/longitude (identical in every year)."""
    def build():
        m = _open(PRODUCTS[product][0].format(year=2013))["meta"][:]
        return {"lat": m["latitude"].astype("f4"), "lon": m["longitude"].astype("f4")}
    return _cached(Path(cache_dir) / f"sites_{product}.npz", build, write)


def file_info(product, year, cache_dir, write=False):
    """Time stamps, chunk shape, byte offset of every `ghi` chunk, scale and version of a file."""
    key = PRODUCTS[product][0].format(year=year)

    def build():
        f = _open(key)
        d = f["ghi"]
        if d.compression or d.shuffle or d.dtype != np.dtype("<u2"):
            raise ValueError(f"{key}: ghi is not uncompressed little-endian uint16")
        tc, sc = d.chunks
        offsets = np.full((-(-d.shape[0] // tc), -(-d.shape[1] // sc)), -1, "i8")
        d.id.chunk_iter(lambda c: offsets.__setitem__((c.chunk_offset[0] // tc, c.chunk_offset[1] // sc),
                                                       c.byte_offset))
        times = pd.to_datetime(f["time_index"][:].astype(str), utc=True).tz_convert(None)
        return {"times": times.values.astype("datetime64[ns]"), "offsets": offsets,
                "chunks": np.array([tc, sc]), "scale": np.array(float(d.attrs.get("scale_factor", 1.0))),
                "version": np.array(str(f.attrs.get("version", "unknown")))}
    return _cached(Path(cache_dir) / f"chunks_{Path(key).stem}.npz", build, write)


def _parts(region):
    return ["aggregated"] if region == "conus" else ["aggregated", "polar"]


def _in_part(product, region, lat):
    if region == "conus":
        return np.ones(lat.shape, bool)
    return lat < SPLIT_LAT if product == "aggregated" else lat >= SPLIT_LAT


def _xyz(lat, lon):
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def weights(product, region, window, cache_dir, write=False):
    """Area weights from NSRDB sites to the target cells of `window` (sub-cell nearest site).

    Returns sites (global site index, sorted), and rows (cell index, row-major in the
    window), cols (position in sites), w: the entries of a row-normalized sparse matrix.
    """
    def build():
        grid = rtma.target_grid(region)
        r0, r1, c0, c1 = window
        part = _in_part(product, region, grid.lat[r0:r1, c0:c1]).ravel()
        cells = np.flatnonzero(part)
        rows, cols = np.divmod(cells, c1 - c0)
        rows, cols = rows + r0, cols + c0
        s = site_coords(product, cache_dir, write)
        lat_box = grid.lat[r0:r1, c0:c1][part.reshape(r1 - r0, c1 - c0)]
        lon_box = grid.lon[r0:r1, c0:c1][part.reshape(r1 - r0, c1 - c0)]
        near = np.flatnonzero((s["lat"] >= lat_box.min() - 0.5) & (s["lat"] <= lat_box.max() + 0.5)
                              & (s["lon"] % 360 >= lon_box.min() - 0.5) & (s["lon"] % 360 <= lon_box.max() + 0.5))
        tree = cKDTree(_xyz(s["lat"][near], s["lon"][near]))
        off = (np.arange(SUB) + 0.5) / SUB - 0.5
        pair_cell, pair_site = [], []
        for b in range(0, len(cells), 100_000):
            shape = (len(cells[b:b + 100_000]), SUB, SUB)
            rr = np.broadcast_to(rows[b:b + 100_000, None, None] + off[None, :, None], shape).ravel()
            cc = np.broadcast_to(cols[b:b + 100_000, None, None] + off[None, None, :], shape).ravel()
            lat = map_coordinates(grid.lat, [rr, cc], order=1, mode="nearest")
            lon = map_coordinates(grid.lon, [rr, cc], order=1, mode="nearest")
            d, i = tree.query(_xyz(lat, lon))
            ok = d * 6371.0 < MAX_KM
            pair_cell.append(np.repeat(cells[b:b + 100_000], SUB * SUB)[ok])
            pair_site.append(near[i[ok]])
        pair_cell, pair_site = np.concatenate(pair_cell), np.concatenate(pair_site)
        pairs, count = np.unique(np.stack([pair_cell, pair_site]), axis=1, return_counts=True)
        per_cell = np.bincount(pairs[0], weights=count, minlength=(r1 - r0) * (c1 - c0))
        sites, col = np.unique(pairs[1], return_inverse=True)
        return {"sites": sites, "rows": pairs[0], "cols": col,
                "w": (count / per_cell[pairs[0]]).astype("f4")}
    name = f"weights_{product}_{region}_{window[0]}_{window[1]}_{window[2]}_{window[3]}.npz"
    return _cached(Path(cache_dir) / name, build, write)


def _sample_times(hours, step):
    """Sample time stamps needed for the trapezoids of `hours` (each H needs H-1 ... H)."""
    n = len(TRAPEZOID[step])
    return pd.DatetimeIndex(sorted({h - pd.Timedelta(minutes=step * (n - 1 - j)) for h in hours for j in range(n)}))


def list_objects(cfg, region, start, end):
    cache_dir = Path(cfg["paths"]["store"]) / "static" / "nsrdb"
    window = rtma.window(cfg, region)
    grid = rtma.target_grid(region)
    r0, r1, c0, c1 = window
    lat, lon = grid.lat[r0:r1, c0:c1], grid.lon[r0:r1, c0:c1]
    site_chunks = {}
    for p in _parts(region):      # byte estimate: site-chunks touching the window's box
        s = site_coords(p, cache_dir)
        sel = _in_part(p, region, lat)
        box = ((s["lat"] >= lat[sel].min() - 0.05) & (s["lat"] <= lat[sel].max() + 0.05)
               & (s["lon"] % 360 >= lon[sel].min() - 0.05) & (s["lon"] % 360 <= lon[sel].max() + 0.05))
        site_chunks[p] = len(np.unique(np.flatnonzero(box) // 500))
    objects = []
    for block in pd.date_range(start.floor("h"), end, freq=f"{OBJECT_DAYS}D"):
        hours = pd.date_range(block, min(block + pd.Timedelta(days=OBJECT_DAYS) - pd.Timedelta(hours=1), end), freq="h")
        keys, raw = [], 0
        for p in _parts(region):
            times = _sample_times(hours, PRODUCTS[p][1])
            keys += [PRODUCTS[p][0].format(year=y) for y in sorted(set(times.year))]
            raw += len(times) * site_chunks[p] * 500 * 2
        objects.append({
            "source": "nsrdb", "region": region, "hours": hours, "window": window, "cache": cache_dir,
            "url": " ".join(_https(k) for k in keys), "bytes": raw,
            "staging_bytes": 4 * len(hours) * (r1 - r0) * (c1 - c0),
            "valid_start": hours[0].isoformat(), "valid_end": hours[-1].isoformat(),
        })
    return objects


def fetch(obj, scratch):
    """The needed samples of the needed sites, per product, saved as .npz in scratch."""
    arrays = {}
    for p in _parts(obj["region"]):
        site_coords(p, obj["cache"], write=True)   # read by list_objects; save it for later runs
        w = weights(p, obj["region"], obj["window"], obj["cache"], write=True)
        sites = w["sites"]
        times = _sample_times(obj["hours"], PRODUCTS[p][1])
        values = np.zeros((len(times), len(sites)), "u2")
        present = np.zeros(len(times), bool)
        versions = []
        for year in sorted(set(times.year)):
            key = PRODUCTS[p][0].format(year=year)
            info = file_info(p, year, obj["cache"], write=True)
            versions.append(f"{Path(key).name}={info['version']}")
            tc, sc = info["chunks"]
            want = np.flatnonzero(times.year == year)
            rows = np.searchsorted(info["times"], times[want].values)
            found = (rows < len(info["times"])) & (info["times"][np.minimum(rows, len(info["times"]) - 1)] == times[want].values)
            want, rows = want[found], rows[found]
            present[want] = True
            by_chunk = sites // sc
            requests = []   # (start, end, time positions, row offsets, site positions, columns)
            for t in np.unique(rows // tc):
                in_t = rows // tc == t
                lo, hi = rows[in_t].min(), rows[in_t].max() + 1
                for s in np.unique(by_chunk):
                    pos = np.flatnonzero(by_chunk == s)
                    base = info["offsets"][t, s] + (lo - t * tc) * sc * 2
                    requests.append((base, base + (hi - lo) * sc * 2, want[in_t], rows[in_t] - lo,
                                     pos, sites[pos] - s * sc))
            for b in range(0, len(requests), REQUESTS_PER_BATCH):
                batch = requests[b:b + REQUESTS_PER_BATCH]
                blobs = _fs().cat_ranges([key] * len(batch), [r[0] for r in batch], [r[1] for r in batch])
                for (start, end, tpos, roff, spos, scol), blob in zip(batch, blobs):
                    block = np.frombuffer(blob, "<u2").reshape(-1, sc)
                    values[np.ix_(tpos, spos)] = block[np.ix_(roff, scol)]
            scale = float(info["scale"])
        arrays.update({f"{p}_times": times.values, f"{p}_values": values, f"{p}_present": present,
                       f"{p}_scale": np.array(scale), f"{p}_versions": np.array(" ".join(versions))})
    path = Path(scratch) / f"nsrdb_{obj['region']}_{obj['hours'][0]:%Y%m%d%H}.npz"
    np.savez(path, **arrays)
    return path


def decode(path, obj, cfg, region):
    r0, r1, c0, c1 = obj["window"]
    n = (r1 - r0) * (c1 - c0)
    hours = obj["hours"]
    out = np.full((len(hours), n), np.nan, "f4")
    complete = np.ones(len(hours), bool)
    versions = []
    with np.load(path) as z:
        for p in _parts(region):
            step = PRODUCTS[p][1]
            w = weights(p, region, obj["window"], obj["cache"])
            W = csr_matrix((w["w"], (w["rows"], w["cols"])), shape=(n, len(w["sites"])))
            covered = np.flatnonzero(np.diff(W.indptr) > 0)
            index = {t: i for i, t in enumerate(pd.DatetimeIndex(z[f"{p}_times"]))}
            values, present = z[f"{p}_values"], z[f"{p}_present"]
            scale = float(z[f"{p}_scale"])
            versions.append(str(z[f"{p}_versions"]))
            tw = TRAPEZOID[step]
            for k, h in enumerate(hours):
                got = []
                for j, wt in enumerate(tw):
                    t = h - pd.Timedelta(minutes=step * (len(tw) - 1 - j))
                    if t in index and present[index[t]]:
                        got.append((wt, index[t]))
                complete[k] &= len(got) == len(tw)
                if got:
                    v = sum(wt * values[i].astype("f4") for wt, i in got) / (sum(wt for wt, _ in got) * scale)
                    out[k, covered] = (W @ v)[covered]
    ds = xr.Dataset({"ghi": (("time", "y", "x"), out.reshape(len(hours), r1 - r0, c1 - c0))},
                    coords={"time": hours, "y": np.arange(r0, r1), "x": np.arange(c0, c1),
                            "ghi_complete": ("time", complete)})
    ds.ghi.attrs["units"] = "W m-2"
    ds.ghi.attrs["long_name"] = "global horizontal irradiance, mean over the hour ending at time (trapezoid)"
    ds.ghi_complete.attrs["long_name"] = "all trapezoid samples present (False: fill flag 11)"
    ds.y.attrs["long_name"] = "target grid row (south to north)"
    ds.x.attrs["long_name"] = "target grid column (west to east)"
    ds.attrs["fmpipe_grid_reference"] = rtma.target_grid(region).reference
    ds.attrs["fmpipe_nsrdb_file_versions"] = " ".join(versions)
    return ds
