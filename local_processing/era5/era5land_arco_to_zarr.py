#!/usr/bin/env python3
"""
Retrieve ERA5-Land hourly (t2m, d2m, sp, tp) from ECMWF's ARCO Zarr mirror

Output layout
  t2m, d2m, sp, tp  float32 (time, latitude, longitude)
      inner chunk (1464 h, 8, 8)
      shard (whole period, 64, 128)
  time (int64, CF hours since 1950-01-01), latitude (south->north), longitude, land_mask

Regions: --region conus | alaska, or --bbox=W,S,E,N (degrees; W > E crosses the dateline, e.g. Alaska). The grid is expanded outward to whole ARCO source tiles.
"""
import argparse
import logging
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import BloscCodec

log = logging.getLogger("era5land-arco")

ARCO = "https://arco.datastores.ecmwf.int/cadl-arco-{kind}-{n}/arco/reanalysis_era5_land/{grp}/{kind}Chunked.zarr"
STORES = {"t2m": ("007", "sfc-2m-temperature"), "d2m": ("007", "sfc-2m-temperature"),
          "sp": ("009", "sfc-pressure-precipitation"), "tp": ("009", "sfc-pressure-precipitation")}

REGIONS = {  # W, S, E, N
    "conus": (-125.0, 24.0, -66.0, 50.0),
    "alaska": (172.0, 51.0, -129.0, 72.0),
}

# keepbits: max rounding error t2m/d2m <= 0.008 K, sp <= 2 Pa, tp <= 0.012 % relative
VARS = {
    "t2m": (14, {"units": "K", "long_name": "2 metre temperature"}),
    "d2m": (14, {"units": "K", "long_name": "2 metre dewpoint temperature"}),
    "sp": (14, {"units": "Pa", "long_name": "Surface pressure"}),
    "tp": (12, {"units": "m", "long_name": "Total precipitation, hourly amount",
                "comment": "De-accumulated to hourly by ECMWF (ARCO). Values at time t are the "
                           "amount for the hour ending at t. Negative de-accumulation noise "
                           "(|x| < 1e-7 m) clipped to 0."}),
}

CHUNK_T = 1464
CHUNK_XY = 8
SHARD_Y, SHARD_X = 64, 128
EPOCH = np.datetime64("1950-01-01T00", "h")
MISSING = -9999.0
ONE_HOUR = np.timedelta64(1, "h")


class Source:
    """Coordinates plus zarr arrays of the ARCO stores."""

    def __init__(self, times, lat, lon, geo, timechunked_t2m):
        self.times, self.lat, self.lon = times, lat, lon
        self.geo = geo                    # var -> array (time, lat, lon), geo-chunked
        self.tc_t2m = timechunked_t2m     # t2m array, time-chunked (for the land mask)


def cds_key():
    key = os.environ.get("CDSAPI_KEY")
    if key:
        return key
    with open(os.path.expanduser("~/.cdsapirc")) as f:
        for ln in f:
            if ln.strip().startswith("key:"):
                return ln.split(":", 1)[1].strip()
    sys.exit("No CDS key: set CDSAPI_KEY or add 'key:' to ~/.cdsapirc")


def open_source():
    import aiohttp
    import xarray as xr

    so = {"headers": {"Authorization": f"Bearer {cds_key()}"},
          "client_kwargs": {"timeout": aiohttp.ClientTimeout(total=1800, sock_read=600)}}

    def group(kind, n, grp):
        url = ARCO.format(kind=kind, n=n, grp=grp)
        store = zarr.storage.FsspecStore.from_url(url, storage_options=so, read_only=True)
        return url, zarr.open_group(store, mode="r", zarr_format=2, use_consolidated=True)

    geo, groups = {}, {}
    for v, (n, grp) in STORES.items():
        if (n, grp) not in groups:
            groups[(n, grp)] = group("geo", n, grp)
        geo[v] = groups[(n, grp)][1][v]

    url0 = next(iter(groups.values()))[0]
    ds = xr.open_zarr(url0, consolidated=True, storage_options=so, chunks=None)
    times = ds["time"].values.astype("datetime64[h]")
    lat, lon = ds["latitude"].values.astype("f8"), ds["longitude"].values.astype("f8")
    _, tc = group("time", *STORES["t2m"])
    return Source(times, lat, lon, geo, tc["t2m"])


def month_bounds(start, end):
    y0, m0 = map(int, start.split("-"))
    y1, m1 = map(int, end.split("-"))
    t0 = np.datetime64(f"{y0:04d}-{m0:02d}-01T00", "h")
    y1, m1 = (y1 + 1, 1) if m1 == 12 else (y1, m1 + 1)
    return t0, np.datetime64(f"{y1:04d}-{m1:02d}-01T00", "h")  # [t0, t1)


def plan_grid(src, bbox):
    """Snap bbox outward to whole source tiles. Returns lat slice, lon start index + width, coords."""
    W, S, E, N = bbox
    cy, cx = src.geo["t2m"].chunks[1:]
    nlon = len(src.lon)
    if nlon % cx:
        sys.exit("longitude size not a multiple of the source chunk; dateline wrap unsupported")
    lat = np.round(src.lat, 4)
    if not np.all(np.diff(lat) > 0):
        sys.exit("expected ascending latitude in the source")
    iy0 = (int(np.searchsorted(lat, S - 1e-6)) // cy) * cy
    iy1 = min(math.ceil(int(np.searchsorted(lat, N + 1e-6)) / cy) * cy, len(lat))

    def nearest_lon(x):
        return int(np.argmin(np.abs((src.lon - x + 180) % 360 - 180)))

    ix0, ix1 = nearest_lon(W), nearest_lon(E)
    width = (ix1 - ix0) % nlon + 1
    ix0a = (ix0 // cx) * cx
    width = min(math.ceil((width + ix0 - ix0a) / cx) * cx, nlon)

    out_lat = np.round(src.lat[iy0:iy1], 1)
    raw = src.lon[(ix0a + np.arange(width)) % nlon]
    steps = (np.diff(raw) + 180) % 360 - 180          # unwrap across the dateline
    out_lon = np.round(raw[0] + np.concatenate([[0.0], np.cumsum(steps)]), 1)
    return slice(iy0, iy1), ix0a, out_lat, out_lon


def read_region(arr, t, ys, x0, nx, nlon):
    """arr[t, ys, x0:x0+nx] with longitude wrap-around."""
    a = x0 % nlon
    if a + nx <= nlon:
        return arr[t, ys, a:a + nx]
    k = nlon - a
    return np.concatenate([arr[t, ys, a:nlon], arr[t, ys, 0:nx - k]], axis=-1)


def bitround_(a, keepbits):
    maskbits = 23 - keepbits
    if maskbits <= 0:
        return
    b = a.view(np.uint32)
    b += ((b >> np.uint32(maskbits)) & np.uint32(1)) + np.uint32((1 << (maskbits - 1)) - 1)
    b &= np.uint32((0xFFFFFFFF >> maskbits) << maskbits)


def clean_(v, a, ocean):
    a[a == MISSING] = np.nan
    a[:, ocean] = np.nan
    if v == "tp":
        a[a < 0] = 0.0
    nan = np.isnan(a)
    bitround_(a, VARS[v][0])
    a[nan] = np.nan


def retry(fn, what, attempts=6):
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == attempts:
                raise
            wait = min(30 * 2**i, 900)
            log.warning("%s failed (%s: %s); retry %d/%d in %d s", what, type(e).__name__, e,
                        i, attempts - 1, wait)
            time.sleep(wait)


def du(path):
    n = size = 0
    for dp, _, files in os.walk(path):
        for f in files:
            n += 1
            size += os.path.getsize(os.path.join(dp, f))
    return n, size


def create_store(path, out_lat, out_lon, hours_rel, land, config):
    """Create the full store (metadata + coordinates, no data) at `path` (node-local)."""
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    dot = {"name": "default", "separator": "."}  # flat c.0.i.j shard names, no nested dirs
    comp = BloscCodec(cname="zstd", clevel=5, shuffle="bitshuffle", typesize=4)
    ny, nx, nt = len(out_lat), len(out_lon), len(hours_rel)

    def coord(name, vals, dims, attrs, fill):
        a = root.create_array(name, shape=vals.shape, dtype=vals.dtype, chunks=vals.shape,
                              shards=vals.shape, fill_value=fill, dimension_names=dims,
                              chunk_key_encoding=dot)
        a[...] = vals
        a.attrs.update(attrs)

    coord("time", hours_rel.astype("i8"), ("time",),
          {"units": "hours since 1950-01-01 00:00:00", "calendar": "proleptic_gregorian",
           "standard_name": "time"}, -1)
    coord("latitude", out_lat.astype("f8"), ("latitude",),
          {"units": "degrees_north", "standard_name": "latitude"}, np.nan)
    coord("longitude", out_lon.astype("f8"), ("longitude",),
          {"units": "degrees_east", "standard_name": "longitude",
           "comment": "continuous across the dateline; may exceed 180"}, np.nan)
    coord("land_mask", land.astype("i1"), ("latitude", "longitude"),
          {"long_name": "1 = ERA5-Land land cell, 0 = ocean (no data)"}, -1)

    shard_t = math.ceil(nt / CHUNK_T) * CHUNK_T
    for v, (keepbits, attrs) in VARS.items():
        a = root.create_array(v, shape=(nt, ny, nx), dtype="f4",
                              chunks=(CHUNK_T, CHUNK_XY, CHUNK_XY),
                              shards=(shard_t, SHARD_Y, SHARD_X),
                              fill_value=np.nan, compressors=[comp], chunk_key_encoding=dot,
                              dimension_names=("time", "latitude", "longitude"))
        a.attrs.update({**attrs, "bitround_keepbits": keepbits, "missing": "NaN = ocean"})
    root.attrs.update(
        title=f"ERA5-Land hourly, {config['region']}, native 0.1 deg grid",
        source="Copernicus Climate Change Service (C3S), ERA5-Land, via ECMWF ARCO Zarr",
        config=config)
    zarr.consolidate_metadata(str(path))
    return root


def shard_key(arr, by, bx):
    return arr.metadata.encode_chunk_key((0, by, bx))


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="Zarr store path on the permanent filesystem")
    p.add_argument("--region", choices=sorted(REGIONS), default="conus")
    p.add_argument("--bbox", help="Override region: --bbox=W,S,E,N (use '=' because of minus signs)")
    p.add_argument("--start", default="2012-01", help="First month YYYY-MM (default 2012-01)")
    p.add_argument("--end", default="2024-12", help="Last month YYYY-MM (default 2024-12)")
    p.add_argument("--tmp", default=os.path.join(os.environ.get("TMPDIR", "/tmp"), "era5land_arco"),
                   help="Node-local scratch (default $TMPDIR/era5land_arco)")
    p.add_argument("--concurrency", type=int, default=64, help="Concurrent HTTP chunk reads (default 64)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    zarr.config.set({"async.concurrency": args.concurrency})

    region = "custom" if args.bbox else args.region
    bbox = tuple(float(x) for x in args.bbox.split(",")) if args.bbox else REGIONS[args.region]
    t_start, t_stop = month_bounds(args.start, args.end)
    out, tmp = Path(args.out), Path(args.tmp)
    stage = tmp / "staging.zarr"
    shutil.rmtree(stage, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)

    src = retry(open_source, "opening ARCO stores")

    # Time axis: exact, continuous hourly coverage required.
    i0 = int(np.searchsorted(src.times, t_start))
    nt = int((t_stop - t_start) / ONE_HOUR)
    sel = src.times[i0:i0 + nt]
    if len(sel) != nt or not np.array_equal(sel, t_start + np.arange(nt) * ONE_HOUR):
        sys.exit(f"ARCO time axis does not cover {t_start} .. {t_stop - ONE_HOUR} continuously "
                 f"(available {src.times[0]} .. {src.times[-1]})")
    tsl = slice(i0, i0 + nt)

    ysl, x0, out_lat, out_lon = plan_grid(src, bbox)
    ny, nx, nlon = len(out_lat), len(out_lon), len(src.lon)
    log.info("region %s bbox %s -> grid %d x %d (lat %.1f..%.1f, lon %.1f..%.1f), %d hours",
             region, bbox, ny, nx, out_lat[0], out_lat[-1], out_lon[0], out_lon[-1], nt)

    first = retry(lambda: read_region(src.tc_t2m, slice(i0, i0 + 1), ysl, x0, nx, nlon), "land mask")[0]
    ocean = ~np.isfinite(first) | (first == MISSING)
    log.info("land fraction %.1f%%", 100 * (~ocean).mean())

    config = {"region": region, "bbox_WSEN": list(bbox), "start": args.start, "end": args.end,
              "chunks": [CHUNK_T, CHUNK_XY, CHUNK_XY], "shards_yx": [SHARD_Y, SHARD_X],
              "grid_origin_index": [ysl.start, x0], "vars": list(VARS)}
    hours_rel = ((t_start - EPOCH) / ONE_HOUR) + np.arange(nt, dtype=np.int64)
    staged = create_store(stage, out_lat, out_lon, hours_rel, ~ocean, config)

    if out.exists():
        existing = zarr.open_group(str(out), mode="r")
        if dict(existing.attrs.get("config", {})) != config:
            sys.exit(f"{out} exists with a different config:\n {dict(existing.attrs.get('config', {}))}\n"
                     f"vs requested\n {config}")
        if not np.array_equal(existing["land_mask"][:], (~ocean).astype("i1")):
            sys.exit(f"{out}: land mask differs from the source; refusing to mix")
        log.info("resuming into %s", out)
    else:
        shutil.copytree(stage, out)  # metadata + one-shard coordinate arrays, written once
        log.info("created %s", out)

    nby, nbx = math.ceil(ny / SHARD_Y), math.ceil(nx / SHARD_X)
    todo = []
    for by in range(nby):
        for bx in range(nbx):
            ys, xs = slice(by * SHARD_Y, min((by + 1) * SHARD_Y, ny)), slice(bx * SHARD_X, min((bx + 1) * SHARD_X, nx))
            if ocean[ys, xs].all():
                continue
            if all((out / v / shard_key(staged[v], by, bx)).exists() for v in VARS):
                continue
            todo.append((by, bx, ys, xs))
    log.info("%d of %d blocks contain land; %d left to do", sum(
        not ocean[by * SHARD_Y:(by + 1) * SHARD_Y, bx * SHARD_X:(bx + 1) * SHARD_X].all()
        for by in range(nby) for bx in range(nbx)), nby * nbx, len(todo))

    def fetch(block):
        by, bx, ys, xs = block
        tic = time.time()
        ys_src = slice(ysl.start + ys.start, ysl.start + ys.stop)
        data = {}
        for v in VARS:
            data[v] = retry(lambda v=v: read_region(src.geo[v], tsl, ys_src, x0 + xs.start,
                                                    xs.stop - xs.start, nlon),
                            f"block ({by},{bx}) {v}")
        dt = time.time() - tic
        nbytes = sum(a.nbytes for a in data.values())
        log.info("fetched block (%d,%d): %.1f GB raw in %.1f min (%.0f MB/s)",
                 by, bx, nbytes / 1e9, dt / 60, nbytes / 1e6 / dt)
        return data

    t_run = time.time()
    with ThreadPoolExecutor(max_workers=1) as prefetch:
        fut = prefetch.submit(fetch, todo[0]) if todo else None
        for i, block in enumerate(todo):
            by, bx, ys, xs = block
            data = fut.result()
            if i + 1 < len(todo):
                fut = prefetch.submit(fetch, todo[i + 1])
            tic = time.time()
            for v in VARS:
                a = data.pop(v)
                if v == "tp":
                    neg = int((a < 0).sum())
                    if neg:
                        log.info("block (%d,%d) tp: clipped %d negatives (min %.3g)", by, bx, neg, np.nanmin(a))
                clean_(v, a, ocean[ys, xs])
                staged[v][:, ys, xs] = a
                del a
                key = shard_key(staged[v], by, bx)
                s, d = stage / v / key, out / v / key
                if s.exists():
                    part = d.with_name(d.name + ".part")
                    shutil.copyfile(s, part)
                    os.replace(part, d)
                    s.unlink()
            log.info("block %d/%d (%d,%d) written in %.1f min; elapsed %.2f h",
                     i + 1, len(todo), by, bx, (time.time() - tic) / 60, (time.time() - t_run) / 3600)

    shutil.rmtree(stage, ignore_errors=True)
    nfiles, nbytes = du(out)
    log.info("done: %s -> %d files, %.2f GB", out, nfiles, nbytes / 1e9)


if __name__ == "__main__":
    main()

