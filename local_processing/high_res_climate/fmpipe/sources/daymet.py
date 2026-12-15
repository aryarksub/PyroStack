"""Daymet V4 daily GSI climatology -> per-cell MaxGSI, used by `static gsi-max`.

- Source: Earth Engine `NASA/ORNL/DAYMET_V4` (1 km, Daymet's Lambert conformal grid),
  1991-2010.
- Daily GSI is computed server-side on Daymet pixels with the NFDRS4 formulas and the
  configured herb GSI parameters (fmpipe/nfdrs4/live.py):
  iTmin(tmin) x iVPD(CalcVP(tmax) - vp) x iDayl(CalcDayl(lat, yday)). CalcVP(maxT) - vp
  is the daily analogue of the port's CalcVP(maxT) x (1 - minRH/100).
- Each Daymet pixel goes to the target cell containing its centre; a cell's GSI is the mean
  of its pixels (~6).
- Per cell: trailing MAPeriod-day mean of daily GSI, carried across years; annual maximum;
  MaxGSI = mean of the annual maxima over the years.

Requests: one per target tile (TILE[region] cells a side) and month.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from fmpipe.nfdrs4 import live
from fmpipe.sources import rtma
from fmpipe.sources.rtma_gee import _ee

COLLECTION = "NASA/ORNL/DAYMET_V4"
PRODUCT_VERSION = "Daymet V4 daily 1 km (Earth Engine NASA/ORNL/DAYMET_V4; = V4 R1 for 1991-2010)"
YEARS = (1991, 2010)
# Target cells per tile side, so that a month of the covering Daymet pixels stays below
# Earth Engine's request limit of 50,331,648 B.
TILE = {"conus": 150, "ak": 100}
MARGIN_PX = 4
THREADS = 8
RETRIES = 12   # per month, with backoff


def gsi_image(ee, img, lp):
    """Daily NFDRS4 GSI of one Daymet image (server-side)."""
    tmin, tmax, vp = img.select("tmin"), img.select("tmax"), img.select("vp")
    ti = tmin.subtract(lp[live.L_TMINMIN]).divide(lp[live.L_TMINMAX] - lp[live.L_TMINMIN]).clamp(0, 1)
    es = tmax.multiply(17.38).divide(tmax.add(239)).exp().multiply(610.7)
    vpd = es.subtract(vp).max(0)
    vi = ee.Image(1).subtract(vpd.subtract(lp[live.L_VPDMIN]).divide(lp[live.L_VPDMAX] - lp[live.L_VPDMIN])).clamp(0, 1)
    lat = ee.Image.pixelLonLat().select("latitude").multiply(live.RADPERDEG).clamp(-1.5707, 1.5707)
    yday = ee.Date(img.get("system:time_start")).getRelative("day", "year").add(1)
    decl = ee.Image.constant(yday.add(live.DAYSOFF).multiply(live.RADPERDAY).cos().multiply(live.MINDECL))
    coshss = lat.sin().multiply(decl.sin()).multiply(-1).divide(lat.cos().multiply(decl.cos())).clamp(-1, 1)
    dayl = coshss.acos().multiply(2 * live.SECPERRAD)
    di = dayl.subtract(lp[live.L_DAYLMIN]).divide(lp[live.L_DAYLMAX] - lp[live.L_DAYLMIN]).clamp(0, 1)
    return ti.multiply(vi).multiply(di).rename("gsi").toFloat()


def fetch_month(ee, lp, crs_wkt, x_left, y_top, w, h, month):
    """(dates, gsi[days, h, w]) for one month on the Daymet pixel rectangle."""
    coll = ee.ImageCollection(COLLECTION).filterDate(
        month.strftime("%Y-%m-01"), (month + pd.offsets.MonthBegin(1)).strftime("%Y-%m-01"))
    stack = coll.map(lambda i: gsi_image(ee, i, lp)).toBands()
    grid = {"dimensions": {"width": w, "height": h},
            "affineTransform": {"scaleX": 1000, "shearX": 0, "translateX": x_left,
                                "shearY": 0, "scaleY": -1000, "translateY": y_top},
            "crsWkt": crs_wkt}
    for attempt in range(RETRIES):
        try:
            ids = coll.aggregate_array("system:index").getInfo()
            arr = ee.data.computePixels({"expression": stack, "fileFormat": "NUMPY_NDARRAY", "grid": grid})
            break
        except Exception as err:            # EE quota / concurrency (429) / transient errors
            busy = "Too Many Requests" in str(err) or "429" in str(err)
            print(f"daymet {month:%Y-%m}: retry {attempt + 1}: {str(err)[:120]}", flush=True)
            time.sleep(min(300, (60 if busy else 10) * (attempt + 1)))
    else:
        raise SystemExit(f"daymet {month:%Y-%m}: computePixels failed")
    dates = pd.to_datetime([i[:8] for i in ids], format="%Y%m%d")
    return dates, np.stack([np.asarray(arr[f"{i}_gsi"], "f4") for i in ids])


def max_gsi(region, rows, cols, domain, lp, years=YEARS, threads=THREADS, cache=None):
    """MaxGSI on the target cells rows x cols (index arrays) where `domain` is True;
    NaN elsewhere. Returns float32 (len(rows), len(cols)). cache: a directory; each
    finished tile is saved there ({first row}_{first col}_{size}.npz, with its domain
    mask) and reused by a rerun with the same tile and mask, so an interrupted run resumes."""
    from pyproj import CRS, Transformer
    from fmpipe.static import target_lattice
    ee = _ee()
    grid, x0, y0 = target_lattice(region)
    ref = ee.ImageCollection(COLLECTION).first().select("tmin").getInfo()["bands"][0]
    crs_wkt, (_, _, ox, _, _, oy) = ref["crs"], ref["crs_transform"]
    to_daymet = Transformer.from_crs(grid.proj, CRS.from_wkt(crs_wkt), always_xy=True)
    to_target = Transformer.from_crs(CRS.from_wkt(crs_wkt), grid.proj, always_xy=True)
    period = int(lp[live.L_MAPERIOD])
    months = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-01", freq="MS")
    out = np.full((len(rows), len(cols)), np.nan, np.float32)
    size = TILE[region]
    tiles = [(r, c) for r in range(0, len(rows), size) for c in range(0, len(cols), size)
             if domain[r:r + size, c:c + size].any()]
    t0 = time.time()
    for n, (r, c) in enumerate(tiles, 1):
        tr, tc = rows[r:r + size], cols[c:c + size]
        dom = domain[r:r + size, c:c + size]
        saved = cache / f"{tr[0]}_{tc[0]}_{size}.npz" if cache else None
        if saved and saved.exists():
            z = np.load(saved)
            if z["vals"].shape == dom.shape and np.array_equal(z["domain"], dom):
                out[r:r + size, c:c + size] = z["vals"]
                print(f"daymet: tile {n}/{len(tiles)} from {saved.name}", flush=True)
                continue
        cx, cy = np.meshgrid(x0 + tc * grid.dx, y0 + tr * grid.dx)
        dx, dy = to_daymet.transform(cx, cy)
        x_left = ox + 1000 * (np.floor((dx.min() - ox) / 1000) - MARGIN_PX)
        y_top = oy - 1000 * (np.floor((oy - dy.max()) / 1000) - MARGIN_PX)
        w = int(np.ceil((dx.max() - x_left) / 1000)) + MARGIN_PX
        h = int(np.ceil((y_top - dy.min()) / 1000)) + MARGIN_PX
        px, py = np.meshgrid(x_left + (np.arange(w) + 0.5) * 1000, y_top - (np.arange(h) + 0.5) * 1000)
        tx, ty = to_target.transform(px, py)
        i = np.round((ty - y0) / grid.dx).astype(np.int64) - tr[0]
        j = np.round((tx - x0) / grid.dx).astype(np.int64) - tc[0]
        inside = (i >= 0) & (i < len(tr)) & (j >= 0) & (j < len(tc))
        cell = np.where(inside, i * len(tc) + j, -1).ravel()
        ncell = len(tr) * len(tc)
        carry = np.empty((0, ncell))
        annual = []
        with ThreadPoolExecutor(threads) as pool:
            for y in range(years[0], years[1] + 1):
                ym = [m for m in months if m.year == y]
                days = []
                for dates, g in pool.map(lambda m: fetch_month(ee, lp, crs_wkt, x_left, y_top, w, h, m), ym):
                    for k in range(len(dates)):
                        flat = g[k].ravel()
                        ok = (cell >= 0) & np.isfinite(flat)
                        s = np.bincount(cell[ok], weights=flat[ok], minlength=ncell)
                        cnt = np.bincount(cell[ok], minlength=ncell)
                        days.append(np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan))
                series = np.vstack([carry, np.array(days)])
                mean = pd.DataFrame(series).rolling(period, min_periods=period).mean().values[len(carry):]
                annual.append(np.nanmax(mean, axis=0) if np.isfinite(mean).any() else np.full(ncell, np.nan))
                carry = series[-(period - 1):]
        tile = np.nanmean(np.array(annual), axis=0).reshape(len(tr), len(tc))
        out[r:r + size, c:c + size] = np.where(dom, tile, np.nan)
        if saved:
            cache.mkdir(parents=True, exist_ok=True)
            np.savez(saved.with_suffix(".tmp.npz"), vals=out[r:r + size, c:c + size], domain=dom)
            saved.with_suffix(".tmp.npz").rename(saved)
        print(f"daymet: tile {n}/{len(tiles)} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return out
