"""Build inputs: fill gaps, flag every filled value, and write staging to yearly stores.

  met     store/met/{region}/{year}.zarr: t2m, d2m, wspd, wdir, ghi (hourly, UTC,
          hour-ending for ghi), snow_frac and snow_flag (daily, cell-local date
          `date_lst`), each with a uint8 {var}_fill flag.
  precip  store/precip/{variant}/{region}/{year}.zarr: precip and precip_fill.
          `ops`: CONUS URMA, then RTMA, RTMA from Earth Engine, NAM, per cell and hour;
          AK IMERG Late. `best`: CONUS AORC, AK IMERG Final, with missing hours taken
          from `ops` (so build `ops` first).

Primary analysis for T, Td and wind, per hour: URMA from its start (CONUS 2014-01-28, AK
2016-01-06), RTMA before (CONUS before 2013-03-19: RTMA from Earth Engine).

Fill flags ({var}_fill):
    0  original value from the primary source
    1  linear interpolation in time across a gap of <= 3 h (two 6 h exceptions, LONG_INTERP)
    2  from the sibling analysis (URMA <-> RTMA)
    3  solar set to 0: sun below the horizon for the whole hour
    4  `best` precip filled from `ops`
    8  snow carried forward from the last observed day (<= 3 days)
    9  RTMA-AK refined from its 5.95 km grid to 3 km (before 2014-01-28)
   10  from RTMA in Earth Engine, where URMA and RTMA on AWS are both missing
   11  hourly solar from an incomplete set of samples
   12  from NAM: analysis or a 1, 2, 3 or 6 h forecast
   13  from NAM, interpolated between the 3 and 6 h forecasts (precip: 3-6 h total split evenly)
   14  d2m set to t2m where it exceeded t2m; applied last, replaces any earlier code
   15  snow fraction of the nearest cell with IMS land (<= 10 km)
   16  MaxGSI of the nearest cell with a Daymet value (gsi_max_fill in the static store)
  255  still missing

The store covers the config window (default: the whole grid) and is built tile by tile
(config tile_size).

  python -m fmpipe.build_inputs met --config configs/hpc.yaml --region conus --year 2020
  python -m fmpipe.build_inputs precip --config configs/hpc.yaml --region conus --year 2020 --variant ops
  python -m fmpipe.build_inputs precip --config configs/hpc.yaml --region conus --year 2020 --variant best
"""

import argparse
import math
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from fmpipe.common import (REPO, create_store, finish_store, lazy, load_config, read_staging,
                           staging_has, store_attrs, write_tile)

URMA_START = {"conus": "2014-01-28", "ak": "2016-01-06"}
URMA_PRECIP_START = "2017-12-05"                          # CONUS URMA 1 h precip
RTMA_AK_FINE = "2014-01-28"     # RTMA-AK on 5.95 km before this, refined to 3 km (flag 9)
RTMA_AK_START = "2013-03-19"   # AK inputs start here
RTMA_AWS_START = "2013-03-19"  # CONUS AWS RTMA start: before it RTMA-GEE is the primary (flag 0)
# Two 6 h outages that no other source covers: interpolated although longer than MAX_GAP_H
LONG_INTERP = {"conus": [("2012-08-07T12", "2012-08-07T17", 6)],
               "ak": [("2015-08-04T12", "2015-08-04T17", 6)]}
MAX_GAP_H = 3
SNOW_CARRY_DAYS = 3
MISSING = 255
MET_VARS = ["t2m", "d2m", "wspd", "wdir"]


# --------------------------------------------------------------------------- helpers

def spinup_start(cfg, region):
    """period.{region}_spinup_start (e.g. ak_spinup_start) if set, else period.spinup_start."""
    p, key = cfg["period"], f"{region}_spinup_start"
    return pd.Timestamp(p[key] if key in p else p["spinup_start"])


def period_hours(cfg, year, region):
    """Hourly UTC axis of `year` clipped to [spinup_start(cfg, region), period.end]."""
    p = cfg["period"]
    t0 = max(spinup_start(cfg, region), pd.Timestamp(f"{year}-01-01T00"))
    t1 = min(pd.Timestamp(p["end"]), pd.Timestamp(f"{year}-12-31T23"))
    if t1 < t0:
        raise SystemExit(f"{year} is outside the config period")
    return pd.date_range(t0, t1, freq="h")


def store_path(cfg, *parts):
    return Path(cfg["paths"]["store"]).joinpath(*parts)


def fill_from(value, flag, source, code):
    """Fill NaN cells of value from source (where valid) with flag code. In place."""
    take = np.isnan(value) & ~np.isnan(source)
    value[take] = source[take]
    flag[take] = code


def interp_short(a, flag, times, region, angle=False):
    """Time-linear interpolation across NaN runs of <= 3 h bounded by valid values
    (flag 1), or the LONG_INTERP exceptions. Directions are interpolated as unit vectors."""
    if angle:
        r = np.deg2rad(a)
        s, c = np.sin(r), np.cos(r)
        f1, f2 = flag.copy(), flag.copy()
        interp_short(s, f1, times, region)
        interp_short(c, f2, times, region)
        done = (f1 == 1) & np.isnan(a)
        a[done] = np.rad2deg(np.arctan2(s[done], c[done])) % 360
        flag[done] = 1
        return
    nt = a.shape[0]
    t = np.arange(nt)[:, None, None]
    valid = ~np.isnan(a)
    prev = np.where(valid, t, -1)
    prev = np.maximum.accumulate(prev, axis=0)
    nxt = np.where(valid, t, nt)
    nxt = np.minimum.accumulate(nxt[::-1], axis=0)[::-1]
    gap = nxt - prev - 1
    limit = np.full(nt, MAX_GAP_H)
    for g0, g1, hours in LONG_INTERP.get(region, []):
        limit[(times >= g0) & (times <= g1)] = hours
    ok = (~valid) & (prev >= 0) & (nxt < nt) & (gap <= limit[:, None, None])
    if not ok.any():
        return
    p, n = np.clip(prev, 0, nt - 1), np.clip(nxt, 0, nt - 1)
    ap = np.take_along_axis(a, p, 0)
    an = np.take_along_axis(a, n, 0)
    w = (t - prev) / np.maximum(nxt - prev, 1)
    a[ok] = (ap + (an - ap) * w)[ok]
    flag[ok] = 1


def sun_down_all_hour(times, lat, lon):
    """True where the sun is below the horizon at H-1, H-0:30 and H (NOAA solar
    position), i.e. for the whole hour ending at H. times: hour-ending UTC."""
    down = np.ones((len(times),) + lat.shape, bool)
    phi = np.deg2rad(lat)
    for back in (1.0, 0.5, 0.0):
        tt = times - pd.to_timedelta(back, "h")
        hour = (tt.hour + tt.minute / 60).to_numpy()[:, None, None]
        g = (2 * np.pi / 365 * (tt.day_of_year.to_numpy() - 1)[:, None, None]
             + 2 * np.pi / 365 * (hour - 12) / 24)
        eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                        - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
        decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
                - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
                - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
        ha = np.deg2rad((hour * 60 + eqt + 4 * lon) / 4 - 180)
        cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
        down &= cosz < 0
    return down


def window_latlon(region, y, x):
    from fmpipe.sources import rtma
    g = rtma.target_grid(region)
    lat = g.lat[np.ix_(y, x)]
    lon = (g.lon[np.ix_(y, x)] + 180) % 360 - 180
    return lat, lon, g


def build_window(cfg, region):
    """Target-grid row and column indices of the store: the config window."""
    from fmpipe.sources import rtma
    r0, r1, c0, c1 = rtma.window(cfg, region)
    return np.arange(r0, r1), np.arange(c0, c1)


def tiles(ny, nx, size):
    for r in range(0, ny, size):
        for c in range(0, nx, size):
            yield slice(r, r + size), slice(c, c + size)


def staged(cfg, source, region, var, times, y, x):
    """One source variable on (times, y, x) from staging; None if never staged."""
    return read_staging(cfg, source, region, var, times, y, x)[0]


PRECIP_RANGE = (0.0, 300.0)   # mm h-1; outside it a value is an artifact
BLOB_MM = 1.0                 # blob: 8-connected cells above this, or out of range
BLOB_HALO = 48                # cells read around a tile so blobs crossing its edge are seen
# Hours dropped whole: corrupt across the domain (out-of-range values in many places).
BAD_HOURS = {"aorc": [("2024-06-10T13", "2024-06-10T23"), ("2024-06-12T00", "2024-06-12T12")]}
rejected = {}                 # source -> rejected cells (tile interiors), printed per build


def out_of_range(p):
    """True where precip is outside PRECIP_RANGE (NaN is not)."""
    with np.errstate(invalid="ignore"):
        return (p < PRECIP_RANGE[0]) | (p > PRECIP_RANGE[1])


def artifact_blobs(a):
    """One hourly field (y, x): True on every blob (8-connected cells
    above BLOB_MM or out of range) that holds an out-of-range value."""
    from scipy import ndimage
    bad = out_of_range(a)
    with np.errstate(invalid="ignore"):
        lab, _ = ndimage.label((a > BLOB_MM) | bad, structure=np.ones((3, 3)))
    return np.isin(lab, np.unique(lab[bad]))


def staged_precip(cfg, source, region, times, y, x):
    """`staged` for hourly precip, with artifacts removed: BAD_HOURS of the source are set
    to NaN whole; then in each hour holding a value outside PRECIP_RANGE, every blob
    containing one is set to NaN (then filled by the next source of the chain, or flag 255). Read with a BLOB_HALO-cell halo (clipped
    to the window) so a blob crossing the tile edge is judged whole; a rejected blob
    reaching the halo edge may extend further and is reported."""
    wy, wx = build_window(cfg, region)
    hy = np.arange(max(wy[0], y[0] - BLOB_HALO), min(wy[-1], y[-1] + BLOB_HALO) + 1)
    hx = np.arange(max(wx[0], x[0] - BLOB_HALO), min(wx[-1], x[-1] + BLOB_HALO) + 1)
    p = staged(cfg, source, region, "precip", times, hy, hx)
    if p is None:
        return None
    iy = slice(y[0] - hy[0], y[0] - hy[0] + len(y))
    ix = slice(x[0] - hx[0], x[0] - hx[0] + len(x))
    for h0, h1 in BAD_HOURS.get(source, []):
        whole = np.asarray((times >= h0) & (times <= h1))
        if whole.any():
            with LOCK:
                rejected[source] = rejected.get(source, 0) + int(np.isfinite(p[whole][:, iy, ix]).sum())
            p[whole] = np.nan
    for k in np.nonzero(out_of_range(p).any(axis=(1, 2)))[0]:
        drop = artifact_blobs(p[k])
        open_sides = [(drop[0], hy[0] > wy[0]), (drop[-1], hy[-1] < wy[-1]),
                      (drop[:, 0], hx[0] > wx[0]), (drop[:, -1], hx[-1] < wx[-1])]
        if drop[iy, ix].any() and any(s.any() and o for s, o in open_sides):
            print(f"{source} {times[k]:%Y-%m-%d %H}Z: a rejected precip blob reaches the "
                  f"{BLOB_HALO}-cell halo of tile y{y[0]} x{x[0]}; it may extend further")
        with LOCK:
            rejected[source] = rejected.get(source, 0) + int(drop[iy, ix].sum())
        p[k][drop] = np.nan
    return p[:, iy, ix]


def nam_codes(cfg, region, times, y, x):
    """NAM fill flags from staging nam_lead: 12 for analysis/1,2,3,6 h, 13 for 4, 5 h."""
    lead = staged(cfg, "nam", region, "nam_lead", times, y, x)
    if lead is None:
        return None
    return np.where(np.isin(lead, [4, 5]), 13, 12).astype(np.uint8)


SNOW_NEAREST_KM = 10.0


def nearest_ims_land(cfg, region, snow, sf, y, x):
    """Domain cells with no IMS land (NaN on every date: lake shores, coasts)
    take each day's snow_frac of the nearest cell that has IMS land, within
    SNOW_NEAREST_KM (flag 15). In place, on cells y, x (a tile plus a halo of at least
    SNOW_NEAREST_KM, so the result does not depend on tiling). Returns (filled, left):
    masks of domain cells without IMS land that were filled / are farther than the limit."""
    from scipy import ndimage
    st = xr.open_zarr(Path(cfg["paths"]["store"]) / "static" / f"{region}.zarr", consolidated=False)
    domain = st[cfg.get("domain_mask", "us_land")].sel(y=y, x=x).values.astype(bool)
    no_land = np.isnan(snow).all(axis=0)
    none = np.zeros_like(no_land)
    if no_land.all() or not (no_land & domain).any():
        return none, none
    from fmpipe.sources import rtma
    dist, (iy, ix) = ndimage.distance_transform_edt(no_land, return_indices=True)
    take = no_land & domain & (dist * rtma.target_grid(region).dx / 1000 <= SNOW_NEAREST_KM)
    snow[:, take] = snow[:, iy[take], ix[take]]
    sf[:, take] = np.where(np.isnan(snow[:, take]), MISSING, 15)
    return take, no_land & domain & ~take


# ------------------------------------------------------------------------------- met

def met_var(cfg, region, v, times, is_urma, y, x, nam_flag):
    """One met variable on a tile: primary analysis per hour (URMA from its start, RTMA
    before), short-gap interpolation, then sibling, GEE RTMA and NAM fills."""
    shape = (len(times), len(y), len(x))
    u = staged(cfg, "urma", region, v, times, y, x)
    r = staged(cfg, "rtma", region, v, times, y, x)
    nan = np.full(shape, np.nan, np.float32)
    u = nan if u is None else u
    r = nan if r is None else r
    gee = staged(cfg, "rtma_gee", region, v, times, y, x) if region == "conus" else None
    if gee is not None:   # before AWS RTMA exists, GEE RTMA is the primary analysis (flag 0)
        r = np.where(np.asarray(times < RTMA_AWS_START)[:, None, None], gee, r)
    use_u = is_urma[:, None, None]
    a, sibling = np.where(use_u, u, r), np.where(use_u, r, u)
    del u, r, nan
    f = np.where(np.isnan(a), MISSING, 0).astype(np.uint8)
    if region == "ak":
        f[((times < RTMA_AK_FINE) & ~is_urma)[:, None, None] & (f == 0)] = 9
    interp_short(a, f, times, region, angle=(v == "wdir"))
    fill_from(a, f, sibling, 2)
    del sibling
    if region == "conus":
        if gee is not None:
            fill_from(a, f, gee, 10)
        del gee
        nam = staged(cfg, "nam", region, v, times, y, x)
        if nam is not None:
            take = np.isnan(a) & ~np.isnan(nam)
            a[take], f[take] = nam[take], nam_flag[take]
    f[np.isnan(a)] = MISSING
    return a, f


def build_met(cfg, region, year):
    times = period_hours(cfg, year, region)
    if region == "ak" and times[0] < pd.Timestamp(RTMA_AK_START):
        raise SystemExit(f"AK inputs start at the RTMA-AK start {RTMA_AK_START}: "
                         f"set period.ak_spinup_start to {RTMA_AK_START}T00")
    y, x = build_window(cfg, region)
    is_urma = np.asarray(times >= pd.Timestamp(URMA_START[region]))
    aws = np.asarray(times >= pd.Timestamp(RTMA_AWS_START)) | (region != "conus")
    need = [("urma", times[is_urma]), ("rtma", times[~is_urma & aws]), ("rtma_gee", times[~aws])]
    for src, hours in need:
        if len(hours) and not staging_has(cfg, src, region, "t2m", hours):
            raise SystemExit(f"no {src} staging for {region} {year}")
    dates = pd.date_range(times[0].normalize() - pd.Timedelta(days=1), times[-1].normalize(), freq="D")
    if not staging_has(cfg, "nsrdb", region, "ghi", times):
        raise SystemExit(f"no nsrdb staging for {region} {year}")
    if not staging_has(cfg, "ims", region, "snow_frac", dates):
        raise SystemExit(f"no ims staging for {region} {year}")
    candidates = ["urma", "rtma"] + (["rtma_gee", "nam"] if region == "conus" else [])
    used = {s for s in candidates if staging_has(cfg, s, region, "t2m", times)} | {"nsrdb", "ims"}
    complete = read_complete(cfg, region, times)
    thr = yaml.safe_load((REPO / "configs" / "nfdrs4_params.yaml").read_text())["driver"]["snow_frac_threshold"]
    from fmpipe.sources import rtma
    halo = math.ceil(SNOW_NEAREST_KM * 1000 / rtma.target_grid(region).dx)
    snow_counts = {"filled": 0, "left": 0}

    def tile(ys, xs):
        ty, tx = y[ys], x[xs]
        arrays, flags = {}, {}
        nam_flag = nam_codes(cfg, region, times, ty, tx) if region == "conus" else None
        for v in MET_VARS:
            arrays[v], flags[v] = met_var(cfg, region, v, times, is_urma, ty, tx, nam_flag)
        del nam_flag
        # d2m capped at t2m, applied last, replaces any earlier code
        over = arrays["d2m"] > arrays["t2m"]
        arrays["d2m"][over] = arrays["t2m"][over]
        flags["d2m"][over] = 14
        del over

        # GHI: incomplete trapezoid 11; night 0 (3); short gaps 1
        lat, lon, _ = window_latlon(region, ty, tx)
        ghi = staged(cfg, "nsrdb", region, "ghi", times, ty, tx)
        ghi = np.full((len(times), len(ty), len(tx)), np.nan, np.float32) if ghi is None else ghi
        gf = np.where(np.isnan(ghi), MISSING, 0).astype(np.uint8)
        gf[(~complete)[:, None, None] & (gf == 0)] = 11
        night = np.isnan(ghi) & sun_down_all_hour(times, lat, lon)
        ghi[night], gf[night] = 0.0, 3
        del night
        interp_short(ghi, gf, times, region)
        gf[np.isnan(ghi)] = MISSING
        arrays["ghi"], flags["ghi"] = ghi, gf

        # Snow (daily, date_lst): nearest IMS land on the tile plus a halo, then carry
        # forward <= 3 days (8); flag at the threshold
        hy = slice(max(0, ys.start - halo), min(len(y), ys.stop + halo))
        hx = slice(max(0, xs.start - halo), min(len(x), xs.stop + halo))
        snow = staged(cfg, "ims", region, "snow_frac", dates, y[hy], x[hx])
        snow = np.full((len(dates), len(y[hy]), len(x[hx])), np.nan, np.float32) if snow is None else snow
        sf = np.where(np.isnan(snow), MISSING, 0).astype(np.uint8)
        inner = (slice(ys.start - hy.start, ys.start - hy.start + len(ty)),
                 slice(xs.start - hx.start, xs.start - hx.start + len(tx)))
        filled, left = nearest_ims_land(cfg, region, snow, sf, y[hy], x[hx])
        with LOCK:
            snow_counts["filled"] += int(filled[inner].sum())
            snow_counts["left"] += int(left[inner].sum())
        snow, sf = snow[(slice(None),) + inner], sf[(slice(None),) + inner]
        last, age = np.full(snow.shape[1:], np.nan, np.float32), np.zeros(snow.shape[1:], int)
        for d in range(len(dates)):
            have = ~np.isnan(snow[d])
            carry = ~have & ~np.isnan(last) & (age < SNOW_CARRY_DAYS)
            snow[d][carry] = last[carry]
            sf[d][carry] = 8
            age = np.where(have, 0, age + 1)
            last = np.where(have, snow[d], last)
        flag = (snow >= 100 * thr).astype(np.uint8)   # missing -> 0 (SnowDay false)

        data = {v: (("time", "y", "x"), arrays[v]) for v in MET_VARS + ["ghi"]}
        data |= {f"{v}_fill": (("time", "y", "x"), flags[v]) for v in MET_VARS + ["ghi"]}
        data |= {"snow_frac": (("date_lst", "y", "x"), snow),
                 "snow_fill": (("date_lst", "y", "x"), sf),
                 "snow_flag": (("date_lst", "y", "x"), flag)}
        return xr.Dataset(data, coords={"time": times, "date_lst": dates, "y": ty, "x": tx})

    hourly, daily = (len(times), len(y), len(x)), (len(dates), len(y), len(x))
    template = {v: (("time", "y", "x"), lazy(hourly)) for v in MET_VARS + ["ghi"]}
    template |= {f"{v}_fill": (("time", "y", "x"), lazy(hourly, np.uint8)) for v in MET_VARS + ["ghi"]}
    template |= {"snow_frac": (("date_lst", "y", "x"), lazy(daily)),
                 "snow_fill": (("date_lst", "y", "x"), lazy(daily, np.uint8)),
                 "snow_flag": (("date_lst", "y", "x"), lazy(daily, np.uint8))}
    template = xr.Dataset(template, coords={"time": times, "date_lst": dates, "y": y, "x": x})
    write(cfg, template, tile, store_path(cfg, "met", region, f"{year}.zarr"), sorted(used), region,
          kind="met", snow_source="ims", snow_frac_threshold=thr)
    print(f"snow: {snow_counts['filled']} domain cells without IMS land filled from the nearest "
          f"IMS-land cell (flag 15); {snow_counts['left']} farther than {SNOW_NEAREST_KM:g} km "
          f"left missing")


def read_complete(cfg, region, times):
    """nsrdb ghi_complete on the time axis (False where absent)."""
    root = Path(cfg["paths"]["staging"]) / "nsrdb" / region
    out = np.zeros(len(times), bool)
    for month in pd.period_range(times[0], times[-1], freq="M"):
        p = root / f"{month}.zarr"
        if p.exists():
            ds = xr.open_zarr(p, consolidated=False)
            idx = pd.DatetimeIndex(ds.time.values)
            keep = idx.isin(times)
            out[times.get_indexer(idx[keep])] = ds["ghi_complete"].values[keep]
    return out


# ---------------------------------------------------------------------------- precip

def ops_precip(cfg, region, times, y, x):
    """ops precip on a tile: AK IMERG Late; CONUS the per-cell chain."""
    if region == "ak":
        p = staged_precip(cfg, "imerg_late", region, times, y, x)
        p = np.full((len(times), len(y), len(x)), np.nan, np.float32) if p is None else p
        return p, np.where(np.isnan(p), MISSING, 0).astype(np.uint8)
    shape = (len(times), len(y), len(x))
    p = np.full(shape, np.nan, np.float32)
    f = np.full(shape, MISSING, np.uint8)
    urma_hours = np.asarray(times >= URMA_PRECIP_START)[:, None, None]
    urma = staged_precip(cfg, "urma", region, times, y, x)
    if urma is not None:
        take = urma_hours & ~np.isnan(urma)
        p[take], f[take] = urma[take], 0
    del urma
    rtma = staged_precip(cfg, "rtma", region, times, y, x)
    if rtma is not None:
        take = np.isnan(p) & ~np.isnan(rtma)
        code = np.broadcast_to(np.where(urma_hours, 2, 0), p.shape)   # RTMA is primary before URMA 1 h
        p[take], f[take] = rtma[take], code[take]
    del rtma
    gee = staged_precip(cfg, "rtma_gee", region, times, y, x)
    if gee is not None:   # primary before the AWS RTMA start (flag 0), else fill (10)
        take = np.isnan(p) & ~np.isnan(gee)
        code = np.broadcast_to(np.where(np.asarray(times < RTMA_AWS_START)[:, None, None], 0, 10), p.shape)
        p[take], f[take] = gee[take], code[take]
    del gee
    nam = staged_precip(cfg, "nam", region, times, y, x)
    if nam is not None:
        codes = nam_codes(cfg, region, times, y, x)
        take = np.isnan(p) & ~np.isnan(nam)
        p[take], f[take] = nam[take], codes[take]
    f[np.isnan(p)] = MISSING
    return p, f


def build_precip(cfg, region, year, variant):
    times = period_hours(cfg, year, region)
    y, x = build_window(cfg, region)
    chain = ["imerg_late"] if region == "ak" else ["urma", "rtma", "rtma_gee", "nam"]
    used = {s for s in chain if staging_has(cfg, s, region, "precip", times)}
    if not used & {"imerg_late", "urma", "rtma", "rtma_gee"}:
        raise SystemExit(f"no {' or '.join(chain[:2])} precip staging for {region} {year}")
    best = "imerg_final" if region == "ak" else "aorc"
    if variant == "best":
        if not staging_has(cfg, best, region, "precip", times):
            raise SystemExit(f"no {best} staging for {region} {year}")
        used.add(best)

    def tile(ys, xs):
        ty, tx = y[ys], x[xs]
        p, f = ops_precip(cfg, region, times, ty, tx)
        if variant == "best":
            ops, p = p, staged_precip(cfg, best, region, times, ty, tx)
            f = np.where(np.isnan(p), MISSING, 0).astype(np.uint8)
            fill_from(p, f, ops, 4)
        return xr.Dataset({"precip": (("time", "y", "x"), p), "precip_fill": (("time", "y", "x"), f)},
                          coords={"time": times, "y": ty, "x": tx})

    shape = (len(times), len(y), len(x))
    template = xr.Dataset({"precip": (("time", "y", "x"), lazy(shape)),
                           "precip_fill": (("time", "y", "x"), lazy(shape, np.uint8))},
                          coords={"time": times, "y": y, "x": x})
    path = store_path(cfg, "precip", variant, region, f"{year}.zarr")
    write(cfg, template, tile, path, sorted(used), region, kind="precip", variant=variant,
          best_source="aorc" if variant == "best" and region == "conus" else "")
    for s, n in rejected.items():
        if n:
            print(f"{s}: {n} cell-hours rejected as artifacts (outside {PRECIP_RANGE} mm/h or in a "
                  f"blob with such a value), then filled down the chain or flag 255")


# ----------------------------------------------------------------------------- write

RUN = {"workers": 1, "resume": False, "log": None, "cmd": None, "year": None}   # from main()
LOCK = threading.Lock()                 # counters shared by tiles running in threads


def marks_from_log(log, marks, cmd, region, year):
    """Tiles an earlier job (before tile markers existed) reports as written: the
    "tile R_C written" lines of its log, printed only after the tile was on disk. The
    log's first line must name the same subcommand, region and year."""
    lines = Path(log).read_text().splitlines()
    head = lines[0].split() if lines else []
    if not (cmd in head and f"--region {region}" in " ".join(head)
            and f"--year {year}" in " ".join(head)):
        raise SystemExit(f"{log} is not a log of build_inputs {cmd} --region {region} --year {year}")
    keys = [ln.split()[1] for ln in lines if ln.strip().startswith("tile ") and ln.strip().endswith(" written")]
    for k in keys:
        (marks / k).touch()
    return len(keys)


def write(cfg, template, tile_data, path, sources, region, kind, **extra):
    """Create the store from `template` (metadata only), then write tile_data(ys, xs)
    for each tile (one writer per shard) and rename it into place. RUN["workers"] tiles
    run at once in threads. Each written tile leaves an empty file in {path}.tiles_done.
    With RUN["resume"], an unfinished store of the same layout left by an interrupted
    run is kept and its tiles with such a file are skipped; RUN["log"] adds the tiles an
    older job's log reports as written."""
    _, _, grid = window_latlon(region, template.y.values[:1], template.x.values[:1])
    template.attrs = store_attrs(cfg, sources, fmpipe_kind=kind,
                                 fmpipe_grid=f"{grid.proj}; target {grid.ny}x{grid.nx}, Dx {grid.dx} m; "
                                             f"reference {grid.reference}",
                                 **{f"fmpipe_{k}": v for k, v in extra.items()})
    for v in template.data_vars:
        if v.endswith("_fill"):
            template[v].attrs["flag_meanings_doc"] = "fmpipe/build_inputs.py (module docstring)"
    size = int(cfg["tile_size"])
    if RUN["resume"] and Path(path).exists() and not Path(str(path) + ".tmp").exists():
        print(f"{path} is already complete: nothing to resume", flush=True)
        return
    tmp = create_store(path, template, size, resume=RUN["resume"])
    marks = Path(str(path) + ".tiles_done")      # one empty file per written tile
    if not RUN["resume"] and marks.exists():
        shutil.rmtree(marks)
    marks.mkdir(parents=True, exist_ok=True)
    if RUN["resume"] and RUN["log"]:
        n = marks_from_log(RUN["log"], marks, RUN["cmd"], region, RUN["year"])
        print(f"  {n} tiles written according to {RUN['log']}", flush=True)
    counts = {v: 0 for v in template.data_vars if v.endswith("_fill")}
    todo, skipped = [], 0
    for ys, xs in tiles(template.sizes["y"], template.sizes["x"], size):
        key = f"{int(template.y[ys.start])}_{int(template.x[xs.start])}"
        if RUN["resume"] and (marks / key).exists():
            skipped += 1
            continue
        todo.append((ys, xs, key))
    if skipped:
        print(f"  resuming {tmp}: {skipped} tiles already written, {len(todo)} to go", flush=True)

    def one(job):
        ys, xs, key = job
        ds = tile_data(ys, xs)
        n = {v: int((ds[v].values == MISSING).sum()) for v in counts}
        write_tile(tmp, ds)
        (marks / key).touch()
        print(f"  tile {key} written", flush=True)
        return n

    with ThreadPoolExecutor(max_workers=RUN["workers"]) as pool:
        for n in pool.map(one, todo):
            for v in counts:
                counts[v] += n[v]
    finish_store(tmp, path)
    shutil.rmtree(marks)
    note = f" (tiles written in this run; {skipped} resumed tiles not counted)" if skipped else ""
    print(f"wrote {path} ({', '.join(sources)}); values still missing: {counts}{note}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("met", "precip"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--region", choices=["conus", "ak"], default="conus")
        p.add_argument("--year", type=int, required=True)
        if name == "precip":
            p.add_argument("--variant", choices=["ops", "best"], required=True)
        p.add_argument("--workers", type=int, default=1,
                       help="tiles built at once (threads); memory grows with it")
        p.add_argument("--resume", action="store_true",
                       help="keep the unfinished store of an interrupted run and skip its "
                            "written tiles (same code and arguments only)")
        p.add_argument("--resume-log", help="with --resume: the log of an interrupted job "
                       "from before tile markers; its 'tile R_C written' lines count as done")
    args = parser.parse_args()
    if args.resume_log and not args.resume:
        raise SystemExit("--resume-log needs --resume")
    RUN.update(workers=args.workers, resume=args.resume, log=args.resume_log, cmd=args.cmd,
               year=args.year)
    cfg = load_config(args.config)
    if args.cmd == "met":
        build_met(cfg, args.region, args.year)
    else:
        build_precip(cfg, args.region, args.year, args.variant)


if __name__ == "__main__":
    main()
