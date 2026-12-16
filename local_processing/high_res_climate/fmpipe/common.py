"""Small helpers shared by the entry points: config, paths, disk cap, download log."""

import csv
import functools
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
LIMITS = REPO / "configs" / "limits.yaml"

LOG_COLUMNS = ["url", "source", "product_version", "bytes", "downloaded_utc",
               "valid_start", "valid_end"]


def _expand(value):
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, str):
        return os.path.expanduser(os.path.expandvars(value))
    return value


def load_config(path):
    """Read a YAML config into a dict, expanding ~ and $VARS in every string."""
    with open(path) as f:
        cfg = _expand(yaml.safe_load(f))
    cfg["name"] = Path(path).stem
    cfg["text"] = Path(path).read_text()   # copied into store attributes
    for key, p in cfg.get("paths", {}).items():
        if not Path(p).is_absolute():   # e.g. $TMPDIR unset outside a SLURM job
            raise SystemExit(f"paths.{key} must be absolute after expansion: {p} "
                             f"(is the variable set in this shell?)")
    return cfg


def scratch_dir(cfg):
    """Scratch directory for raw downloads ($TMPDIR on HPC nodes), created if needed."""
    path = Path(cfg["paths"]["scratch"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def dir_bytes(path):
    """Total size of the regular files under path (symlinks not followed)."""
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            p = os.path.join(root, name)
            if not os.path.islink(p):
                total += os.path.getsize(p)
    return total


def disk_cap(cfg, max_bytes=None):
    """(measure_dir, cap in bytes) for this config from configs/limits.yaml.

    --max-bytes may lower the cap, never raise it.
    """
    if not LIMITS.exists():
        raise SystemExit(f"{LIMITS} is missing")
    limits = _expand(yaml.safe_load(LIMITS.read_text()))
    if cfg["name"] not in limits:
        raise SystemExit(f"no entry for config '{cfg['name']}' in {LIMITS}")
    entry = limits[cfg["name"]]
    if not Path(entry["measure_dir"]).is_absolute():
        raise SystemExit(f"measure_dir for '{cfg['name']}' in {LIMITS} is not absolute after "
                         f"expansion: {entry['measure_dir']} (is the variable set in this shell?)")
    cap = int(entry["max_bytes"])
    if max_bytes is not None:
        cap = min(cap, int(max_bytes))
    return Path(entry["measure_dir"]), cap


def check_disk(cfg, expected_bytes, max_bytes=None):
    """Refuse to start if current size of measure_dir + expected_bytes exceeds the cap.

    Returns (measure_dir, cap, used) so the caller can print it and re-check later.
    """
    measure_dir, cap = disk_cap(cfg, max_bytes)
    used = dir_bytes(measure_dir)
    print(f"disk: {measure_dir} uses {used / 1e9:.2f} GB, job expects "
          f"{expected_bytes / 1e9:.2f} GB, cap {cap / 1e9:.2f} GB")
    if used + expected_bytes > cap:
        raise SystemExit(f"refusing: {(used + expected_bytes) / 1e9:.2f} GB would exceed "
                         f"the {cap / 1e9:.2f} GB cap")
    return measure_dir, cap, used


def over_cap(measure_dir, cap):
    """Re-measure during a run; True once the cap is reached."""
    return dir_bytes(measure_dir) >= cap


def save_atomic(path, save, *args, **kwargs):
    """save(tmp, ...) then rename onto path, so jobs running at the same time (e.g. a SLURM
    array of months) never read a half-written cache file. tmp keeps path's suffix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    save(tmp, *args, **kwargs)
    os.replace(tmp, path)


def log_download(store, source, row):
    """Append one fetched object to {store}/logs/downloads_{source}.csv.
    The header is written once even when several jobs start the log at the same time."""
    path = Path(store) / "logs" / f"downloads_{source}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        try:
            with open(path, "x", newline="") as f:
                csv.DictWriter(f, fieldnames=LOG_COLUMNS).writeheader()
        except FileExistsError:
            pass
    row = {"source": source,
           "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **row}
    with open(path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=LOG_COLUMNS).writerow(row)


@functools.cache
def git_commit():
    """Current commit hash, with '-dirty' if the tree has uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                              text=True).stdout.strip()
    commit = git("rev-parse", "HEAD") or "unknown"
    return commit + ("-dirty" if git("status", "--porcelain") else "")


# --- Staging reads and final stores --------------------------------------------------------

# Storage encodings: dtype, scale, offset, units. The dtype maximum is the _FillValue.
ENCODINGS = {
    "t2m": ("int16", 0.01, 273.15, "K"),
    "d2m": ("int16", 0.01, 273.15, "K"),
    "wspd": ("uint16", 0.01, 0.0, "m s-1"),
    "wdir": ("uint16", 0.01, 0.0, "degree"),
    "precip": ("uint16", 0.01, 0.0, "mm h-1"),
    "ghi": ("uint16", 0.1, 0.0, "W m-2"),
    "snow_frac": ("uint8", 1.0, 0.0, "%"),
    "fm1": ("uint16", 0.01, 0.0, "%"),
    "fm10": ("uint16", 0.01, 0.0, "%"),
    "fm100": ("uint16", 0.01, 0.0, "%"),
    "herb": ("uint16", 0.01, 0.0, "%"),
    "woody": ("uint16", 0.01, 0.0, "%"),
    "gsi": ("uint16", 1e-4, 0.0, "1"),
}


def _cover(have, want, path):
    """Slice of the index array `have` holding the contiguous indices `want`."""
    i0 = int(want[0]) - int(have[0])
    if i0 < 0 or i0 + len(want) > len(have) or not (have[i0:i0 + len(want)] == want).all():
        raise SystemExit(f"{path}: staged window (indices {have[0]}-{have[-1]}) does not cover "
                         f"{want[0]}-{want[-1]}")
    return slice(i0, i0 + len(want))


def read_staging(cfg, source, region, var, times, y=None, x=None):
    """var from the published staging months of `source`, on the time axis `times`
    (hourly or daily pandas DatetimeIndex): float32 (time, y, x), NaN where a month or
    hour is absent. y, x: contiguous target-grid row and column indices to read (e.g.
    one tile, or a crop of full-domain staging); default the window of the first month.
    Only those cells are read from disk. Returns (array, y, x); y/x are None if no month
    has var."""
    import numpy as np
    import pandas as pd
    import xarray as xr
    root = Path(cfg["paths"]["staging"]) / source / region
    out = None
    for month in pd.period_range(times[0], times[-1], freq="M"):
        path = root / f"{month}.zarr"
        if not path.exists():
            continue
        ds = xr.open_zarr(path, consolidated=False)
        if var not in ds:
            continue
        if y is None:
            y, x = ds.y.values, ds.x.values
        if out is None:
            out = np.full((len(times), len(y), len(x)), np.nan, np.float32)
        rows, cols = _cover(ds.y.values, y, path), _cover(ds.x.values, x, path)
        idx = pd.DatetimeIndex(ds.time.values)
        keep = idx.isin(times)
        if not keep.any():
            continue
        if ds[var].dims == ("time",):   # one value per hour (e.g. NAM nam_lead): every cell
            out[times.get_indexer(idx[keep])] = ds[var].values[keep][:, None, None]
        else:
            out[times.get_indexer(idx[keep])] = ds[var].isel(
                time=np.flatnonzero(keep), y=rows, x=cols).values
    return (out, y, x) if out is not None else (None, None, None)


def staging_has(cfg, source, region, var, times):
    """True if any published staging month of `source` within `times` holds var."""
    import pandas as pd
    import xarray as xr
    root = Path(cfg["paths"]["staging"]) / source / region
    for month in pd.period_range(times[0], times[-1], freq="M"):
        path = root / f"{month}.zarr"
        if path.exists() and var in xr.open_zarr(path, consolidated=False):
            return True
    return False


def lazy(shape, dtype=None):
    """A dask placeholder of `shape` for create_store (metadata only, nothing computed)."""
    import dask.array as da
    import numpy as np
    return da.zeros(shape, dtype=dtype or np.float32, chunks=-1)


def store_attrs(cfg, sources, **extra):
    """CF and traceability attributes for a final store."""
    import json
    return {"Conventions": "CF-1.10", "fmpipe_sources": json.dumps(sources),
            "fmpipe_git_commit": git_commit(), "fmpipe_config": cfg["text"], **extra}


def create_store(path, ds, tile, resume=False):
    """Write the metadata of a final store (Zarr v3, sharded per tile x all times,
    inner chunks 32 x 32 x 744 steps) under a temporary name. Data
    variables are written later, tile by tile, with write_tile(). Returns the temp path.
    resume: keep an existing temp store with the same variables, sizes and coordinates
    (an interrupted run); otherwise it is replaced."""
    import shutil
    import numpy as np
    import xarray as xr
    tmp = Path(str(path) + ".tmp")
    if tmp.exists() and resume:
        try:
            old = xr.open_zarr(tmp, consolidated=False)
            same = (set(old.data_vars) == set(ds.data_vars) and dict(old.sizes) == dict(ds.sizes)
                    and all(np.array_equal(old[c].values, ds[c].values) for c in ds.coords))
        except Exception:
            same = False
        if same:
            return tmp
        print(f"  {tmp} does not match this run's layout: starting it anew", flush=True)
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    enc = {}
    if tile % 32:
        raise SystemExit(f"tile_size {tile} must be a multiple of 32 (inner chunk)")
    for v, da in ds.data_vars.items():
        nt = da.shape[0]
        ct = min(744, nt)
        # A shard holds whole inner chunks; edge shards may extend past the array.
        shard = (-(-nt // ct) * ct, tile, tile)
        chunk = (ct, 32, 32)
        enc[v] = {"chunks": chunk, "shards": shard}
        name = v.removesuffix("_fill")
        if v.endswith("_fill") or v in ("fm_skipped", "snow_flag"):
            enc[v]["dtype"] = "uint8"
        elif name in ENCODINGS:
            dtype, scale, offset, units = ENCODINGS[name]
            enc[v].update(dtype=dtype, scale_factor=scale, add_offset=offset,
                          _FillValue=np.iinfo(dtype).max)
            da.attrs["units"] = units
    for c in ds.coords:
        enc[c] = {"chunks": ds[c].shape}
    ds.to_zarr(tmp, mode="w", compute=False, consolidated=False, zarr_format=3, encoding=enc)
    return tmp


def write_tile(tmp, ds):
    """Write one tile (a Dataset with the store's variables, sliced in y/x) into the
    store; y/x must be target-grid indices present in the store."""
    import xarray as xr
    store = xr.open_zarr(tmp, consolidated=False)
    r0 = int(store.indexes["y"].get_loc(int(ds.y[0])))
    c0 = int(store.indexes["x"].get_loc(int(ds.x[0])))
    ds = ds.drop_vars([c for c in ds.coords if c not in ds.dims], errors="ignore")
    region = {d: slice(None) for d in ds.dims if d not in ("y", "x")}
    region |= {"y": slice(r0, r0 + ds.sizes["y"]), "x": slice(c0, c0 + ds.sizes["x"])}
    ds.drop_vars([d for d in ds.dims if d in ds.coords]).to_zarr(
        tmp, mode="r+", consolidated=False, region=region)


def finish_store(tmp, path):
    """Rename a completed temporary store over the final path (reruns overwrite)."""
    import shutil
    if Path(path).exists():
        shutil.rmtree(path)
    Path(tmp).rename(path)
