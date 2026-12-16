"""NAM 12 km (grid 218) from NCEI `namanl` files: last-resort CONUS fill for hours missing in
every RTMA source before 2013-03-19.

NCEI delivers tars (`namanl_218_YYYYMMDDHH.g2.tar`, ordered from dataset NAMANL218 through
https://www.ncei.noaa.gov/has/HAS.FileAppRouter?datasetname=NAMANL218&subqueryby=STATION&applname=&outdest=FILE)
holding one or more cycles as `nam_218_YYYYMMDD_HH00_FFF.grb2`, FFF = 000, 001, 002, 003,
006. `slim` copies only the needed GRIB2 messages of each member, byte for byte, to a
`.grb2` of the same name in `paths.nam` and records every original member (size, SHA-256)
in `paths.nam/manifest.csv`:

  python -m fmpipe.sources.nam slim --config configs/hpc.yaml

One object = one cycle C, supplying the valid hours C..C+5 (and C+6 when the next cycle is
not on disk):
  T2m, Td2m, wind: f000 (analysis), f001-f003 and f006 (forecasts); C+4 and C+5 linear in
  time between f003 and f006 (wind as earth-relative u, v).
  Precip, hour ending C+k: the 0-1 h total, then differences of the 0-2 and 0-3 h totals,
  then the 3-6 h total split evenly over its three hours (negatives -> 0). The hour
  ending C takes its share of the previous cycle's 3-6 h total, if that cycle is present.
Missing or truncated members leave the affected hours NaN.

Both grids use the same Lambert conformal projection (read from the GRIB2 headers), so
fields are interpolated bilinearly by grid index onto the target cells. NAM 10 m u, v are
grid-relative; they are rotated to earth-relative by n (lon - LoV), n = sin(Latin1), then
turned into speed and meteorological direction. Storage units as in rtma.py.
"""

import argparse
import csv
import hashlib
import re
import tarfile
from functools import cache
from pathlib import Path

import eccodes
import numpy as np
import pandas as pd
import pyproj
import xarray as xr
from scipy.ndimage import map_coordinates

from fmpipe.common import load_config
from fmpipe.sources import rtma

PRODUCT_VERSION = "NCEP NAM 12 km grid 218 analyses and 1-6 h forecasts (NCEI NAMANL218)"
MEMBER = re.compile(r"nam_218_(\d{8})_(\d{2})00_(\d{3})\.grb2")
STEPS = (0, 1, 2, 3, 6)
# (shortName, level) of the messages kept; U and V share one two-field message.
FIELDS = {("2t", 2): "t2m", ("2d", 2): "d2m", ("10u", 10): "u", ("10v", 10): "v", ("tp", 0): "tp"}
ROTATION_SIGN = 1   # checked against RTMA WDIR
MANIFEST_COLUMNS = ["tar", "member", "member_bytes", "member_sha256", "messages", "truncated",
                    "kept", "slim_bytes"]


def needed_messages(buf):
    """(complete messages whose first field is in FIELDS, message count, truncated count)."""
    keep, n, bad, pos = [], 0, 0, 0
    while (pos := buf.find(b"GRIB", pos)) >= 0:
        length = int.from_bytes(buf[pos + 8:pos + 16], "big")
        msg = buf[pos:pos + length]
        n += 1
        if len(msg) < length or msg[-4:] != b"7777":
            bad += 1
            pos += 4
            continue
        h = eccodes.codes_new_from_message(msg)
        key = (eccodes.codes_get(h, "shortName"), eccodes.codes_get(h, "level"))
        eccodes.codes_release(h)
        if key in FIELDS:
            keep.append(msg)
        pos += length
    return keep, n, bad


def slim(directory):
    """Write the needed messages of every tar member to `directory`/<member> and a manifest.

    When a member appears in several tars, the copy with more kept messages wins.
    """
    directory = Path(directory)
    rows, best = [], {}
    for tpath in sorted(directory.glob("*.tar")):
        with tarfile.open(tpath) as tar:
            for m in tar.getmembers():
                name = Path(m.name).name
                if not (m.isfile() and MEMBER.fullmatch(name)):
                    continue
                buf = tar.extractfile(m).read()
                keep, n, bad = needed_messages(buf)
                data = b"".join(keep)
                rows.append({"tar": tpath.name, "member": name, "member_bytes": m.size,
                             "member_sha256": hashlib.sha256(buf).hexdigest(), "messages": n,
                             "truncated": bad, "kept": len(keep), "slim_bytes": len(data)})
                if name not in best or len(keep) > best[name]:
                    (directory / name).write_bytes(data)
                    best[name] = len(keep)
    with open(directory / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} members from {len({r['tar'] for r in rows})} tars -> {len(best)} files, "
          f"{sum(r['slim_bytes'] for r in rows) / 1e6:.0f} MB kept of "
          f"{sum(r['member_bytes'] for r in rows) / 1e9:.2f} GB")


def _members(directory):
    """{(cycle, step): (path, size)} of the slimmed member files."""
    out = {}
    for p in sorted(Path(directory).glob("nam_218_*.grb2")):
        hit = MEMBER.fullmatch(p.name)
        if hit:
            out[pd.Timestamp(f"{hit[1]}T{hit[2]}"), int(hit[3])] = (p, p.stat().st_size)
    return out


def list_objects(cfg, region, start, end):
    if region != "conus":
        raise SystemExit("nam covers CONUS only")
    members = _members(cfg["paths"]["nam"])
    r0, r1, c0, c1 = rtma.window(cfg, region)
    six = pd.Timedelta(hours=6)
    objects = []
    for cycle in sorted({c for c, _ in members}):
        n = 7 if (cycle + six, 0) not in members else 6
        hours = [t for t in pd.date_range(cycle, periods=n, freq="h") if start <= t <= end]
        if not hours:
            continue
        files = {s: members[cycle, s] for s in STEPS if (cycle, s) in members}
        if (cycle - six, 6) in members:
            files["previous 6"] = members[cycle - six, 6]
        objects.append({
            "source": "nam", "region": region, "cycle": cycle, "hours": hours, "files": files,
            "url": " ".join(f"file://{p}" for p, _ in files.values()),
            "bytes": sum(size for _, size in files.values()),
            "staging_bytes": 4 * 5 * len(hours) * (r1 - r0) * (c1 - c0),
            "valid_start": hours[0].isoformat(), "valid_end": hours[-1].isoformat(),
        })
    return objects


def fetch(obj, scratch):
    """The cycle's slimmed members (and the previous cycle's f006), concatenated in scratch."""
    path = Path(scratch) / f"nam_conus_{obj['cycle']:%Y%m%d%H}.grb2"
    path.write_bytes(b"".join(p.read_bytes() for p, _ in obj["files"].values()))
    return path


def read_cycle(path):
    """{(name, step range, cycle): values on the NAM grid (south-first)}, and the grid."""
    fields, grid = {}, None
    eccodes.codes_grib_multi_support_on()
    try:
        with open(path, "rb") as f:
            while (h := eccodes.codes_grib_new_from_file(f)) is not None:
                try:
                    g = lambda k: eccodes.codes_get(h, k)
                    name = FIELDS.get((g("shortName"), g("level")))
                    if name is None:
                        continue
                    step = g("stepRange")
                    if name == "tp" and step not in ("0-1", "0-2", "0-3", "3-6"):
                        continue
                    cycle = pd.Timestamp(f"{g('dataDate')}T{g('dataTime'):04d}")
                    fields[name, step, cycle] = rtma._field(h)
                    if grid is None:
                        grid = {k: g(k) for k in ("Nx", "Ny", "DxInMetres", "DyInMetres", "LoVInDegrees",
                                                  "Latin1InDegrees", "Latin2InDegrees", "LaDInDegrees", "radius",
                                                  "latitudeOfFirstGridPointInDegrees",
                                                  "longitudeOfFirstGridPointInDegrees")}
                finally:
                    eccodes.codes_release(h)
    finally:
        eccodes.codes_grib_multi_support_off()
    return fields, grid


@cache
def _target_index(key, region, window):
    """Fractional (row, col) of each target cell centre on the NAM grid, and its longitude."""
    grid = dict(key)
    proj = pyproj.Proj(proj="lcc", lat_1=grid["Latin1InDegrees"], lat_2=grid["Latin2InDegrees"],
                       lat_0=grid["LaDInDegrees"], lon_0=grid["LoVInDegrees"], R=grid["radius"])
    x0, y0 = proj(grid["longitudeOfFirstGridPointInDegrees"], grid["latitudeOfFirstGridPointInDegrees"])
    target = rtma.target_grid(region)
    r0, r1, c0, c1 = window
    lat, lon = target.lat[r0:r1, c0:c1], target.lon[r0:r1, c0:c1]
    x, y = proj(lon, lat)
    return (y - y0) / grid["DyInMetres"], (x - x0) / grid["DxInMetres"], lon


def regrid(v, index):
    rows, cols, _ = index
    return map_coordinates(v, [rows, cols], order=1, mode="constant", cval=np.nan)


def wind(u, v, lon, grid):
    """Grid-relative u, v -> earth-relative speed and meteorological direction."""
    a = ROTATION_SIGN * np.deg2rad(np.sin(np.deg2rad(grid["Latin1InDegrees"]))
                                   * (((lon - grid["LoVInDegrees"]) + 180) % 360 - 180))
    ue, ve = np.cos(a) * u + np.sin(a) * v, -np.sin(a) * u + np.cos(a) * v
    return np.hypot(ue, ve), np.rad2deg(np.arctan2(-ue, -ve)) % 360


def decode(path, obj, cfg, region):
    fields, grid = read_cycle(path)
    window = rtma.window(cfg, region)
    shape = (window[1] - window[0], window[3] - window[2])
    if grid is None:
        nan = np.full((len(obj["hours"]), *shape), np.nan, "f4")
        return _dataset({v: nan for v in ("t2m", "d2m", "wspd", "wdir", "precip")}, obj, window)
    index = _target_index(tuple(sorted(grid.items())), region, window)

    def at(name, step, cycle=obj["cycle"]):
        key = (name, step, cycle)
        return regrid(fields[key], index) if key in fields else np.full(shape, np.nan)

    # instantaneous fields at C+k: forecast step k, or linear between steps 3 and 6
    def inst(name, k):
        if k in (0, 1, 2, 3, 6):
            return at(name, str(k))
        w = (k - 3) / 3
        return (1 - w) * at(name, "3") + w * at(name, "6")

    # 1 h precip ending C+k
    def precip(k):
        if k == 0:
            p = at("tp", "3-6", obj["cycle"] - pd.Timedelta(hours=6)) / 3
        elif k == 1:
            p = at("tp", "0-1")
        elif k in (2, 3):
            p = at("tp", f"0-{k}") - at("tp", f"0-{k - 1}")
        else:
            p = at("tp", "3-6") / 3
        return np.maximum(p, 0)

    out = {v: [] for v in ("t2m", "d2m", "wspd", "wdir", "precip")}
    for t in obj["hours"]:
        k = int((t - obj["cycle"]) / pd.Timedelta(hours=1))
        out["t2m"].append(inst("t2m", k))
        out["d2m"].append(inst("d2m", k))
        speed, direction = wind(inst("u", k), inst("v", k), index[2], grid)
        out["wspd"].append(speed)
        out["wdir"].append(direction)
        out["precip"].append(precip(k))
    return _dataset({v: np.array(a, "f4") for v, a in out.items()}, obj, window)


def _dataset(arrays, obj, window):
    r0, r1, c0, c1 = window
    lead = [int((t - obj["cycle"]) / pd.Timedelta(hours=1)) for t in obj["hours"]]
    ds = xr.Dataset({v: (("time", "y", "x"), a) for v, a in arrays.items()},
                    coords={"time": obj["hours"], "y": np.arange(r0, r1), "x": np.arange(c0, c1),
                            "nam_lead": ("time", np.array(lead, "i1"))})
    for v in ds.data_vars:
        ds[v].attrs["units"] = rtma.UNITS[v]
    ds.nam_lead.attrs["long_name"] = ("hours since the NAM cycle: met is direct at 0-3 and 6, "
                                      "time-interpolated at 4-5; precip direct at 1-3, split at 0, 4-6")
    ds.y.attrs["long_name"] = "target grid row (south to north)"
    ds.x.attrs["long_name"] = "target grid column (west to east)"
    ds.attrs["fmpipe_grid_reference"] = rtma.target_grid("conus").reference
    ds.attrs["fmpipe_nam_cycle"] = obj["cycle"].isoformat()
    return ds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Slim NCEI NAM tars to the needed messages.")
    parser.add_argument("command", choices=["slim"])
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    slim(load_config(args.config)["paths"]["nam"])
