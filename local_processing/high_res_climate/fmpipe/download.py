"""Download: fetch each source, put it on the target grid, and store it as monthly Zarr.

For each source in --sources: list the objects covering --start..--end, check the disk cap
(configs/limits.yaml), then fetch each object to scratch, decode it onto the target grid,
append it to a working store, log it to {store}/logs/downloads_{source}.csv (URL, product
version, bytes, time), and delete the raw file. Once the run has covered a whole month, the
month is published to {staging}/{source}/{region}/{yyyy-mm}.zarr (Zarr v3, sharded); a month
only partly covered by --start/--end is not published.

  python -m fmpipe.download --config configs/hpc.yaml --sources urma --region conus \\
      --start 2020-07-01 --end 2020-07-31T23 [--dry-run]

Gaps in URMA are filled in two passes over the same months, after URMA is published:
  --sources rtma --fill-for urma           RTMA analyses for the hours URMA leaves land cells
                                           missing, and RTMA hourly precip for every hour
  --sources rtma_gee --fill-for urma rtma  Earth Engine RTMA for the hours both leave missing

Sources (fmpipe/sources/): urma, rtma, rtma_gee, nam, nsrdb, ims, aorc, imerg_final,
imerg_late.
"""

import argparse
import importlib
import math
import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import xarray as xr

from fmpipe.common import (check_disk, disk_cap, git_commit, load_config, log_download,
                           over_cap, scratch_dir)

BAND = 256           # rows per published shard, and the inner chunk's row/column size


def load_source(name):
    try:
        return importlib.import_module(f"fmpipe.sources.{name}")
    except ModuleNotFoundError as err:
        if err.name != f"fmpipe.sources.{name}":
            raise
        raise SystemExit(f"no source module '{name}' (fmpipe/sources/{name}.py)")


TIME_ENCODING = {"units": "hours since 1970-01-01", "dtype": "int64"}   # fixed, so appends agree


def write_working(ds, cfg, source, region, version, started):
    """Append a decoded dataset to the working store(s) of the month(s) it falls in.

    The first write of a month in this run removes any working copy left by an earlier
    run, so a month is never built from two runs (no duplicate hours).
    """
    root = Path(cfg["paths"]["staging_work"]) / source / region
    for month, part in ds.groupby(ds.time.dt.strftime("%Y-%m")):
        path = root / f"{month}.zarr"
        if month not in started:
            started.add(month)
            if path.exists():
                shutil.rmtree(path)
        part.attrs.update(fmpipe_source=source, fmpipe_product_version=version,
                          fmpipe_git_commit=git_commit(), fmpipe_config=cfg["text"])
        if path.exists():
            part.to_zarr(path, mode="a", append_dim="time", consolidated=False)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            part.to_zarr(path, mode="w", consolidated=False, zarr_format=3,
                         encoding={"time": TIME_ENCODING})


def publish(cfg, source, region, month, start, end):
    """Write a fully covered working month to staging as sharded Zarr, then drop the working copy."""
    work = Path(cfg["paths"]["staging_work"]) / source / region / f"{month}.zarr"
    if not work.exists():
        return
    ds = xr.open_zarr(work, consolidated=False).sortby("time")
    times = ds.indexes["time"]
    step = times[1] - times[0] if len(times) > 1 else pd.Timedelta(hours=1)   # 1 day for daily stores
    first = pd.Timestamp(f"{month}-01")
    last = first + pd.offsets.MonthBegin(1) - step
    if start > first or end < last:
        print(f"{source} {month}: only partly covered by this run; left in {work}, not published")
        return
    out = Path(cfg["paths"]["staging"]) / source / region / f"{month}.zarr"
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    nt, ny, nx = ds.sizes["time"], ds.sizes["y"], ds.sizes["x"]
    rows, cols = min(BAND, ny), min(BAND, nx)
    gridded = [v for v in ds.data_vars if ds[v].dims == ("time", "y", "x")]
    encoding = {"time": TIME_ENCODING}
    for v in gridded:
        encoding[v] = {"chunks": (nt, rows, cols), "shards": (nt, rows, cols * math.ceil(nx / cols))}
    for v in ds.variables:                  # small variables: one chunk each, written with the template
        if "y" not in ds[v].dims:
            ds[v] = ds[v].load()
            encoding.setdefault(v, {})["chunks"] = ds[v].shape
    # Template only: metadata and the small variables. compute=False writes no gridded data,
    # so the working store's chunking need not match the published chunks.
    ds.to_zarr(tmp, mode="w", compute=False, consolidated=False, zarr_format=3, encoding=encoding,
               safe_chunks=False)
    extra = [c for c in ds.coords if c not in ("time", "y", "x")]
    for r in range(0, ny, rows):            # one band = one shard per variable, written once
        band = ds[gridded].drop_vars(extra).isel(y=slice(r, r + rows)).load()
        band.to_zarr(tmp, mode="r+", consolidated=False,
                     region={"time": slice(None), "y": slice(r, r + rows), "x": slice(None)})
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    shutil.rmtree(work)
    print(f"{source} {month}: published to {out}")


def _under(path, directory):
    return Path(path).resolve().is_relative_to(Path(directory).resolve())


MET = ["t2m", "d2m", "wspd", "wdir"]


def hours_missing(cfg, source, region, start, end, variables=MET):
    """Hours in start..end where `source`'s published staging leaves any target land cell
    (domain mask) without one of `variables` (default t2m, d2m, wspd, wdir); every hour of
    a month not published."""
    import numpy as np
    from fmpipe.common import read_staging, staging_has
    from fmpipe.sources import rtma
    st = xr.open_zarr(Path(cfg["paths"]["store"]) / "static" / f"{region}.zarr", consolidated=False)
    r0, r1, c0, c1 = rtma.window(cfg, region)
    x = np.arange(c0, c1)
    need = set()
    for month in pd.period_range(start, end, freq="M"):
        times = pd.date_range(max(start, month.start_time), min(end, month.end_time.floor("h")), freq="h")
        if not all(staging_has(cfg, source, region, v, times) for v in variables):
            need |= set(times)
            continue
        miss = np.zeros(len(times), bool)
        for b in range(r0, r1, BAND):
            y = np.arange(b, min(b + BAND, r1))
            land = st[cfg.get("domain_mask", "us_land")].sel(y=y, x=x).values.astype(bool)
            if not land.any():
                continue
            for v in variables:
                a = read_staging(cfg, source, region, v, times, y, x)[0]
                miss |= np.isnan(a[:, land]).any(axis=1)
        need |= set(times[miss])
    return need


def download_source(cfg, name, region, start, end, args):
    src = load_source(name)
    if args.fill_for and name == "rtma":
        if len(args.fill_for) != 1:
            raise SystemExit("rtma --fill-for takes one source (urma)")
        hours = hours_missing(cfg, args.fill_for[0], region, start, end)
        print(f"{name}: analyses only for the {len(hours)} hours where {args.fill_for[0]} leaves "
              f"land cells missing; precip every hour")
        objects = src.list_objects(cfg, region, start, end, analysis_hours=hours)
    elif args.fill_for and name == "rtma_gee":
        # Hours that every listed source leaves missing, for met or for precip.
        met = set.intersection(*(hours_missing(cfg, s, region, start, end) for s in args.fill_for))
        pcp = set.intersection(*(hours_missing(cfg, s, region, start, end, ["precip"])
                                 for s in args.fill_for))
        print(f"{name}: {len(met)} met and {len(pcp)} precip hours missing in all of "
              f"{', '.join(args.fill_for)}")
        objects = src.list_objects(cfg, region, start, end, hours=met | pcp)
    elif args.fill_for:
        raise SystemExit("--fill-for is implemented for rtma and rtma_gee only")
    else:
        objects = src.list_objects(cfg, region, start, end)
    if args.skip_published:
        root = Path(cfg["paths"]["staging"]) / name / region
        done = {o["valid_start"][:7] for o in objects if (root / f"{o['valid_start'][:7]}.zarr").exists()}
        if done:
            print(f"{name}: skipping published month(s) {', '.join(sorted(done))}")
        objects = [o for o in objects if o["valid_start"][:7] not in done]
        if not objects:
            return
    # Objects are fetched in parallel, as many as the source allows, and decoded in order.
    allowed = getattr(src, "MAX_DOWNLOAD_THREADS", 1)
    threads = max(1, min(args.threads or int(cfg.get("download_threads", 1)), allowed))
    if (args.threads or 1) > allowed:
        print(f"{name}: --threads capped at {allowed} for this source")
    ahead = 1 if threads == 1 else 2 * threads      # raw files on disk at most
    raw = sum(o["bytes"] for o in objects)
    staged = sum(o.get("staging_bytes", 0) for o in objects)
    by_month = {}
    for o in objects:
        m = o["valid_start"][:7]
        by_month[m] = by_month.get(m, 0) + o.get("staging_bytes", 0)
    print(f"{name} {region} {start:%Y-%m-%dT%H} to {end:%Y-%m-%dT%H}: {len(objects)} objects, "
          f"{raw / 1e9:.2f} GB raw, {staged / 1e9:.2f} GB staging, {threads} fetch thread(s)")
    measure, _ = disk_cap(cfg, args.max_bytes)
    # Peak use of the measured directory: raw (one object, or all with --keep-raw), the
    # largest working month, and published staging if it lies under the directory.
    expected = (raw if args.keep_raw else ahead * max((o["bytes"] for o in objects), default=0)) \
        + (max(by_month.values(), default=0) if _under(cfg["paths"]["staging_work"], measure) else 0) \
        + (staged if _under(cfg["paths"]["staging"], measure) else 0)
    measure_dir, cap, _ = check_disk(cfg, expected, args.max_bytes)
    if args.dry_run:
        print(f"dry run: nothing downloaded (working store {cfg['paths']['staging_work']}, "
              f"published staging {cfg['paths']['staging']})")
        return

    scratch = scratch_dir(cfg)
    started, pending = set(), set()
    pool = ThreadPoolExecutor(threads)
    queue, todo = deque(), iter(objects)
    t0 = time.time()
    spent = {"waiting for fetch": 0.0, "decode": 0.0, "write": 0.0}
    fetched = 0

    def submit():
        obj = next(todo, None)
        if obj is not None:
            queue.append((obj, pool.submit(src.fetch, obj, scratch)))

    for _ in range(ahead):
        submit()
    for i in range(1, len(objects) + 1):
        obj, future = queue.popleft()
        t = time.time()
        path = Path(future.result())          # fetched in parallel; decoded and written in order
        submit()
        fetched += path.stat().st_size
        spent["waiting for fetch"] += time.time() - t
        t = time.time()
        ds = src.decode(path, obj, cfg, region)
        spent["decode"] += time.time() - t
        t = time.time()
        version = obj.get("product_version", src.PRODUCT_VERSION)   # a source may refine it per object
        write_working(ds, cfg, name, region, version, started)
        pending |= set(ds.time.dt.strftime("%Y-%m").values)
        log_download(cfg["paths"]["store"], name,
                     {"url": obj["url"], "product_version": version,
                      "bytes": path.stat().st_size, "valid_start": obj["valid_start"],
                      "valid_end": obj["valid_end"]})
        if not args.keep_raw:
            path.unlink()
        spent["write"] += time.time() - t
        # Objects are in time order: a month is finished once the next object starts after it.
        nxt = pd.Timestamp(objects[i]["valid_start"]) if i < len(objects) else None
        for m in sorted(pending):
            if nxt is None or pd.Timestamp(f"{m}-01") + pd.offsets.MonthBegin(1) <= nxt:
                publish(cfg, name, region, m, start, end)
                pending.discard(m)
        if i % 100 == 0:
            parts = ", ".join(f"{k} {v / i:.2f}" for k, v in spent.items())
            print(f"{name}: {i}/{len(objects)} objects, {(time.time() - t0) / i:.2f} s per object "
                  f"({parts}); {fetched / 1e6 / (time.time() - t0):.1f} MB/s fetched", flush=True)
        if over_cap(measure_dir, cap):
            pool.shutdown(wait=True, cancel_futures=True)
            raise SystemExit(f"stopped at the disk cap after {i}/{len(objects)} objects; "
                             f"last written: {obj['valid_end']}; unfinished months stay in "
                             f"{cfg['paths']['staging_work']}")
    pool.shutdown()
    print(f"{name}: {len(objects)} objects written in {(time.time() - t0) / 60:.1f} min")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--sources", nargs="+", required=True, help="source module names")
    parser.add_argument("--region", choices=["conus", "ak"], default="conus")
    parser.add_argument("--start", required=True, help="UTC, e.g. 2020-07-01 or 2020-07-01T06")
    parser.add_argument("--end", required=True, help="UTC, inclusive")
    parser.add_argument("--dry-run", action="store_true",
                        help="print object counts, bytes and the cap check; download nothing")
    parser.add_argument("--max-bytes", type=float, help="lower the disk cap (never raises it)")
    parser.add_argument("--keep-raw", action="store_true", help="keep raw files in scratch")
    parser.add_argument("--skip-published", action="store_true",
                        help="do not fetch months already published to staging (resubmitting "
                             "an array redoes only the months that failed)")
    parser.add_argument("--threads", type=int,
                        help="objects fetched in parallel (default: config download_threads, "
                             "else 1; capped per source)")
    parser.add_argument("--fill-for", metavar="SOURCE", nargs="+",
                        help="rtma: fetch analyses only for hours where SOURCE's published "
                             "staging leaves land cells missing; "
                             "rtma_gee: only hours missing in every SOURCE, e.g. urma rtma")
    args = parser.parse_args()

    cfg = load_config(args.config)
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if end < start:
        raise SystemExit("--end is before --start")
    for name in args.sources:
        download_source(cfg, name, args.region, start, end, args)


if __name__ == "__main__":
    main()
