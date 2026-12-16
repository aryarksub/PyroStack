"""Static layers, written to {store}/static/{region}.zarr: annual-herb flag (from LANDFIRE
Existing Vegetation Type, EVT), land mask, local standard time offsets, and MaxGSI.

inventory-evt  List the LANDFIRE EVT zips and write configs/evt_versions.csv. Zips are read
    in place through GDAL's /vsizip/. Year Y uses the newest version named <= Y - 1 (LF 2019
    Limited excluded); Alaska uses LF 2020 for every year.

evt  Aggregate each EVT version to the target grid (group evt/LF{year}). Every 30 m pixel
    centre is projected to the target grid and counted per vegetation group
    (configs/evt_annual_herb_crosswalk.csv), giving evt_counts, annual_frac, evt_coverage and
    IsAnnual. --extract unzips the raster to scratch first (faster).

landmask  land_frac, the share of the cell's Copernicus GLO-90 water-mask pixels that are not
    water (tiles absent from the archive are ocean); land (land_frac >= 0.5); and us_land, the
    model domain: land with evt_coverage >= 0.5 in the earliest EVT version (so run evt first).

lst  lst_offset (hours) and tz_id: one fixed standard UTC offset per cell, without daylight
    saving, from the timezone-boundary-builder polygons and tzdata on TZ_REFERENCE_DATE. Cells
    in no polygon (water) take the nearest cell's zone.

gsi-max  gsi_max, the per-cell MaxGSI: the mean over 1991-2010 of each year's maximum 21-day
    mean daily GSI, from Daymet V4 through Earth Engine (fmpipe/sources/daymet.py). Domain
    cells outside Daymet (e.g. the western Aleutians) take the nearest cell's value
    (gsi_max_fill = 16). Finished tiles are cached in {store}/static/gsi_max_tiles_{region}/,
    so a rerun resumes.

  python -m fmpipe.static inventory-evt --config configs/hpc.yaml
  python -m fmpipe.static evt      --config configs/hpc.yaml --region conus
  python -m fmpipe.static landmask --config configs/hpc.yaml --region conus
  python -m fmpipe.static lst      --config configs/hpc.yaml --region conus
  python -m fmpipe.static gsi-max  --config configs/hpc.yaml --region conus
"""

import argparse
import csv
import hashlib
import json
import os
import re
import time
import zipfile
import zoneinfo
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
import xarray as xr

from fmpipe.common import REPO, check_disk, git_commit, load_config, log_download, scratch_dir

# Zip names as downloaded from LANDFIRE.gov (never renamed). Three schemes are seen:
#   LF2020_EVT_220_CONUS_20231005.zip   product year, version 2.2.0, extent, packaged date
#   LF2022_EVT_CONUS.zip                product year, extent (2016 and 2022+ downloads)
#   US_120_EVT_06142017.zip             extent, LF 1.x version, packaged date (MMDDYYYY or
#                                       YYYYMMDD); 1.2.0 = LF 2010, 1.3.0 = 2012, 1.4.0 = 2014
EVT_ZIP = re.compile(r"^LF(?P<year>\d{4})_EVT(?:_(?P<version>\d{3}))?_(?P<extent>CONUS|US|AK)"
                     r"(?:_\d{8})?\.zip$", re.I)
EVT_ZIP_LF1 = re.compile(r"^(?P<extent>US|AK)_(?P<version>1\d0)_EVT(?:_\d{8})?\.zip$", re.I)
LF1_YEARS = {"120": "2010", "130": "2012", "140": "2014"}
REGIONS = {"CONUS": "conus", "US": "conus", "AK": "ak"}

# Nodata: LF 2.x GeoTIFFs declare 32767 but store fill as -9999 (the attribute table's
# "Fill-NoData"); the LF 1.x ESRI Grid declares -32768 (outside its extent) and also
# stores -9999 fill. All three are treated as nodata.
EVT_NODATA = (-9999, 32767, -32768)

# Year Y uses the newest version whose condition year (the year LANDFIRE names it for, the
# last year of disturbances it includes) is <= Y - 1. LF 2019 Limited is not used. AK uses
# LF 2020 for every year.
EXCLUDED_YEARS = {"2019"}
AK_VERSION_YEAR = "2020"
NEEDED = {"conus": ["2010", "2012", "2014", "2016", "2020", "2022", "2023"], "ak": ["2020"]}   # for 2012-2024

VERSIONS_CSV = REPO / "configs" / "evt_versions.csv"
VERSIONS_COLUMNS = ["region", "product_year", "lf_version", "legend_family", "format",
                    "zip", "raster", "legend_csv", "crs", "width", "height", "res_m",
                    "condition_year"]


def parse_evt_zip(name):
    """(region, product year, version or "") from a LANDFIRE EVT zip name, or None."""
    if m := EVT_ZIP.match(name):
        return REGIONS[m["extent"].upper()], m["year"], m["version"] or ""
    if m := EVT_ZIP_LF1.match(name):
        return REGIONS[m["extent"].upper()], LF1_YEARS[m["version"]], m["version"]
    return None


def legend_family(product_year):
    """LANDFIRE 1.x legend (LF 2010-2014; codes 3000-3999) or 2.x (LF 2016 Remap on;
    codes 7000-9999, AK also 4401-4999)."""
    return "lf1" if int(product_year) <= 2014 else "lf2"


def evt_members(zip_path):
    """(raster path inside the zip, legend CSV member), found by structure, not name:
    the raster is the one *.tif in a Tif/ folder or the one ESRI Grid directory (the
    folder holding hdr.adf); the legend is the one *.csv in a CSV_Data/ folder. Folder
    and file names are matched case-insensitively (csv_data/ vs CSV_Data/)."""
    names = zipfile.ZipFile(zip_path).namelist()
    lower = [(n, n.lower()) for n in names]
    rasters = [n for n, l in lower if l.endswith(".tif") and l.rsplit("/", 2)[-2:-1] == ["tif"]]
    rasters += [n.rsplit("/", 1)[0] for n, l in lower if l.endswith("/hdr.adf")]
    csvs = [n for n, l in lower if l.endswith(".csv") and l.rsplit("/", 2)[-2:-1] == ["csv_data"]]
    if len(rasters) != 1 or len(csvs) != 1:
        raise ValueError(f"{zip_path}: expected one raster (Tif/*.tif or an ESRI Grid) and one "
                         f"CSV_Data/*.csv, found {rasters} and {csvs}")
    return rasters[0], csvs[0]


def legend_problems(legend, family):
    """Why a legend cannot be used with the crosswalk: missing columns, or codes the
    crosswalk does not list for this legend family. Empty list if usable."""
    missing = [c for c in ("VALUE", "EVT_NAME") if c not in legend.columns]
    if missing:
        return [f"legend lacks column(s) {missing}; has {list(legend.columns)}"]
    cw = pd.read_csv(CROSSWALK)
    known = set(cw.VALUE[cw.legend_family == family]) | set(EVT_NODATA)
    new = legend[~legend.VALUE.isin(known)]
    lf = new.EVT_LF if "EVT_LF" in new.columns else ["?"] * len(new)
    return [f"code {v} ({n}; EVT_LF {f}) not in {CROSSWALK.name} for {family}"
            for v, n, f in zip(new.VALUE, new.EVT_NAME, lf)]


def open_evt(zip_path):
    """Open the EVT raster inside a LANDFIRE zip, in place, for windowed reads (rasterio
    dataset). LF 1.x ESRI Grids are read by GDAL's AIG driver."""
    raster, _ = evt_members(zip_path)
    return rasterio.open(f"/vsizip/{Path(zip_path).resolve()}/{raster}")


def read_evt_legend(zip_path):
    """Attribute table from the zip's CSV_Data: VALUE (int), EVT_NAME, EVT_LF, EVT_PHYS, ...
    LF 1.x calls the name column CLASSNAME and has empty trailing rows; both are normalized."""
    _, member = evt_members(zip_path)
    with zipfile.ZipFile(zip_path) as z, z.open(member) as f:
        legend = pd.read_csv(f, dtype=str)
    legend.columns = [c.upper() for c in legend.columns]
    legend = legend.rename(columns={"CLASSNAME": "EVT_NAME"})
    legend = legend[pd.to_numeric(legend.VALUE, errors="coerce").notna()]
    return legend.astype({"VALUE": int}).drop(columns=["OID_"], errors="ignore").reset_index(drop=True)


def evt_version_for_year(rows, region, year):
    """The evt_versions.csv row to use for (region, calendar year)."""
    rows = [r for r in rows if r["region"] == region and r["product_year"] not in EXCLUDED_YEARS]
    if region == "ak":
        rows = [r for r in rows if r["product_year"] == AK_VERSION_YEAR]
    else:
        rows = [r for r in rows if int(r["condition_year"]) <= year - 1]
    if not rows:
        raise SystemExit(f"no EVT version for {region} {year} in {VERSIONS_CSV}")
    return max(rows, key=lambda r: int(r["condition_year"]))


def inventory_evt(cfg, dry_run):
    """List EVT zips under paths.landfire and write configs/evt_versions.csv.

    Condition year = the year LANDFIRE names the version for.
    """
    landfire = Path(cfg["paths"]["landfire"])
    rows = []
    for zip_path in sorted(landfire.glob("*.zip")):
        parsed = parse_evt_zip(zip_path.name)
        if parsed is None:
            print(f"skip (not an EVT zip name): {zip_path.name}")
            continue
        region, year, version = parsed
        row = {"region": region, "product_year": year, "lf_version": version,
               "legend_family": legend_family(year), "zip": str(zip_path),
               "condition_year": year}
        row["raster"], row["legend_csv"] = evt_members(zip_path)
        with open_evt(zip_path) as ds:
            epsg = ds.crs.to_epsg()       # LF 1.x Grids carry an unnamed WKT equal to the EPSG code
            row.update(format="geotiff-in-zip" if ds.driver == "GTiff" else "esri-grid-in-zip",
                       crs=f"EPSG:{epsg}" if epsg else ds.crs.to_string(),
                       width=ds.width, height=ds.height, res_m=ds.res[0])
        rows.append(row)
        print(f"{row['region']:6} LF{row['product_year']} v{row['lf_version'] or '?'} "
              f"{row['format']:15} {row.get('crs', '')} {zip_path.name}")
        if year in NEEDED.get(region, []):
            for p in legend_problems(read_evt_legend(zip_path), row["legend_family"]):
                print(f"  legend: {p}")
        else:
            print("  not used for 2012-2024; legend not checked")

    print(f"{len(rows)} EVT file(s) in {landfire}")
    # Keep earlier inventory rows whose zip is not here, so the CSV records every version.
    found = {(r["region"], r["product_year"]) for r in rows}
    if VERSIONS_CSV.exists():
        with open(VERSIONS_CSV) as f:
            for old in csv.DictReader(f):
                if (old["region"], old["product_year"]) not in found:
                    rows.append(old)
                    print(f"{old['region']:6} LF{old['product_year']} kept from the existing "
                          f"{VERSIONS_CSV.name} (zip not in {landfire}): {Path(old['zip']).name}")
    dup = pd.Series([(r["region"], r["product_year"]) for r in rows]).value_counts()
    if (dup > 1).any():
        raise SystemExit(f"more than one zip for {list(dup[dup > 1].index)}; keep one per region and year")
    for region, years in NEEDED.items():
        missing = sorted(set(years) - {r["product_year"] for r in rows if r["region"] == region})
        if missing:
            print(f"  {region}: versions needed for 2012-2024 but not found: "
                  + ", ".join(f"LF{y}" for y in missing))
    if dry_run:
        print(f"dry run: {VERSIONS_CSV} not written")
        return
    with open(VERSIONS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=VERSIONS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {VERSIONS_CSV}")
    for region in sorted({r["region"] for r in rows}):
        use = {}
        for year in range(2012, 2025):
            try:
                use[year] = "LF" + evt_version_for_year(rows, region, year)["product_year"]
            except SystemExit:
                use[year] = "missing"
        print(f"  {region}: year -> EVT version: {use}")


# --- EVT aggregation to the target grid ------------------------------------------------

CROSSWALK = REPO / "configs" / "evt_annual_herb_crosswalk.csv"
PARAMS = REPO / "configs" / "nfdrs4_params.yaml"
GROUPS = ["annual_herb", "other_vegetated", "nonvegetated", "nodata"]   # + 4 = code not in the crosswalk
BAND, CHUNK = 128, 16384          # rows per read, columns per transform (bounds memory per thread)


def crosswalk_lut(family):
    """Group index (GROUPS) for every int16 code (offset by 32768); 4 = not in the crosswalk."""
    cw = pd.read_csv(CROSSWALK)
    cw = cw[cw.legend_family == family]
    lut = np.full(65536, 4, "i8")
    lut[cw.VALUE.to_numpy() + 32768] = cw.group.map(GROUPS.index).to_numpy()
    for v in EVT_NODATA:
        lut[v + 32768] = GROUPS.index("nodata")
    return lut


def target_lattice(region):
    """Target grid, its projection, and the projected (x, y) of cell (0, 0). The cell
    centres are checked to sit on the Dx lattice in that projection."""
    from pyproj import Proj
    from fmpipe.sources import rtma
    grid = rtma.target_grid(region)
    x, y = Proj(grid.proj)((grid.lon + 180) % 360 - 180, grid.lat)
    x0, y0 = x[0, 0], y[0, 0]
    jj, ii = (x - x0) / grid.dx, (y - y0) / grid.dx
    err = max(np.abs(jj - np.arange(grid.nx)).max(), np.abs(ii - np.arange(grid.ny)[:, None]).max())
    if err > 1e-3:
        raise ValueError(f"{region}: target cell centres are off the {grid.proj} lattice by {err:.3g} cells")
    return grid, x0, y0


def extract_raster(zip_path, member, scratch):
    """Copy the raster member (a GeoTIFF, or every file of an ESRI Grid directory) from the
    zip into {scratch}/landfire/{zip stem}/ for fast reads. Returns the
    local path; the caller deletes the directory."""
    out = Path(scratch) / "landfire" / Path(zip_path).stem
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if (n == member or n.startswith(member + "/")) and not n.endswith("/")]
        z.extractall(out, members=names)
    return out / member


def evt_counts(path, region, lut, workers, ngroups=5):
    """Pixel counts per (target cell, group): every 30 m pixel centre is projected to the
    target grid (one PROJ pipeline: inverse of the EVT projection, then the target
    projection on the same lat/lon, no datum shift) and counted in the cell containing it."""
    import concurrent.futures as cf
    import threading
    import warnings
    from pyproj import Transformer
    from rasterio.windows import Window

    grid, x0, y0 = target_lattice(region)
    with rasterio.open(path) as ds:
        t, width, height = ds.transform, ds.width, ds.height
        if t.b or t.d or t.a != -t.e:
            raise ValueError(f"{path}: rotated or non-square pixels")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)   # to_proj4 warns that WKT is richer; AEA is fully described
            src = ds.crs.to_proj4()
    pipeline = f"+proj=pipeline +step +inv {src} +step {grid.proj}"
    n = grid.ny * grid.nx * ngroups
    local, accs = threading.local(), []

    def band(r0):
        if not hasattr(local, "ds"):
            local.ds, local.tr = rasterio.open(path), Transformer.from_pipeline(pipeline)
            local.acc = np.zeros(n, "i8")
            accs.append(local.acc)
        h = min(BAND, height - r0)
        a = local.ds.read(1, window=Window(0, r0, width, h))
        ys = t.f + (np.arange(r0, r0 + h) + 0.5) * t.e
        for c0 in range(0, width, CHUNK):
            sub = a[:, c0:c0 + CHUNK]
            xs = t.c + (np.arange(c0, c0 + sub.shape[1]) + 0.5) * t.a
            px, py = local.tr.transform(*(v.ravel() for v in np.meshgrid(xs, ys)))
            j = np.floor((px - x0) / grid.dx + 0.5).astype("i8")
            i = np.floor((py - y0) / grid.dx + 0.5).astype("i8")
            ok = (i >= 0) & (i < grid.ny) & (j >= 0) & (j < grid.nx)
            key = (i[ok] * grid.nx + j[ok]) * ngroups + lut[sub.ravel()[ok].astype("i8") + 32768]
            if key.size:
                k0 = key.min()
                c = np.bincount(key - k0)
                local.acc[k0:k0 + c.size] += c

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(band, range(0, height, BAND)))
    counts = sum(accs).reshape(grid.ny, grid.nx, ngroups)
    return grid, counts


def evt_aggregate(cfg, region, version, workers, extract, dry_run):
    import shutil
    import yaml

    with open(VERSIONS_CSV) as f:
        rows = [r for r in csv.DictReader(f) if r["region"] == region]
    use = rows if version is None else [r for r in rows if "LF" + r["product_year"] == version]
    if region == "ak":
        use = [r for r in use if r["product_year"] == AK_VERSION_YEAR]
    if not use:
        raise SystemExit(f"no {region} EVT version {version or ''} in {VERSIONS_CSV}")
    threshold = yaml.safe_load(PARAMS.read_text())["driver"]["annual_frac_threshold"]
    out = Path(cfg["paths"]["store"]) / "static" / f"{region}.zarr"
    for row in use:
        zip_path, member = Path(row["zip"]), row["raster"]
        size = sum(i.file_size for i in zipfile.ZipFile(zip_path).infolist()
                   if i.filename == member or i.filename.startswith(member + "/"))
        print(f"evt {region} LF{row['product_year']}: {zip_path.name}, raster {member} "
              f"({size / 1e9:.1f} GB unzipped), {'extracted to scratch' if extract else 'read in place'}, "
              f"{workers} threads")
        if problems := legend_problems(read_evt_legend(zip_path), row["legend_family"]):
            raise SystemExit(f"{zip_path.name}: " + "; ".join(problems))
        if dry_run:
            continue
        lut = crosswalk_lut(row["legend_family"])
        local = None
        if extract:
            check_disk(cfg, size)
            local = extract_raster(zip_path, member, scratch_dir(cfg))
            path = str(local)
        else:
            path = f"/vsizip/{zip_path.resolve()}/{member}"
        try:
            grid, counts = evt_counts(path, region, lut, workers)
        finally:
            if local is not None:
                shutil.rmtree(Path(scratch_dir(cfg)) / "landfire" / zip_path.stem)
        if counts[..., 4].any():
            raise SystemExit(f"{counts[..., 4].sum()} pixels have codes missing from {CROSSWALK} "
                             f"(legend family {row['legend_family']})")
        annual, other, nonveg, nodata = (counts[..., k] for k in range(4))
        veg, total = annual + other, counts[..., :4].sum(-1)
        frac = np.where(veg > 0, annual / np.maximum(veg, 1), 0.0)
        cover = np.where(total > 0, (total - nodata) / np.maximum(total, 1), 0.0)
        ds = xr.Dataset({"evt_counts": (("evt_group", "y", "x"), np.moveaxis(counts[..., :4], -1, 0).astype("u2")),
                         "annual_frac": (("y", "x"), frac.astype("f4")),
                         "evt_coverage": (("y", "x"), cover.astype("f4")),
                         "IsAnnual": (("y", "x"), (frac >= threshold).astype("u1"))},
                        coords={"evt_group": GROUPS, "y": np.arange(grid.ny), "x": np.arange(grid.nx)})
        ds.evt_counts.attrs["long_name"] = "30 m EVT pixels whose centre falls in the cell, per crosswalk group"
        ds.annual_frac.attrs["long_name"] = "annual_herb / (annual_herb + other_vegetated); 0 with no vegetated pixels"
        ds.evt_coverage.attrs["long_name"] = "share of the cell's EVT pixels that are not nodata; 0 outside the EVT extent"
        ds.IsAnnual.attrs["long_name"] = f"annual_frac >= annual_frac_threshold ({threshold})"
        ds.attrs.update(fmpipe_evt_zip=zip_path.name, fmpipe_evt_raster=member,
                        fmpipe_evt_lf_version=row["lf_version"], fmpipe_evt_legend_family=row["legend_family"],
                        fmpipe_evt_condition_year=row["condition_year"],
                        fmpipe_evt_crosswalk=f"{CROSSWALK.name} (sha256 {hashlib.sha256(CROSSWALK.read_bytes()).hexdigest()})",
                        fmpipe_evt_annual_frac_threshold=threshold, fmpipe_evt_read="extracted to scratch" if extract else "in place",
                        fmpipe_grid_reference=grid.reference, fmpipe_git_commit=git_commit(), fmpipe_config=cfg["text"])
        group = f"evt/LF{row['product_year']}"
        ds.to_zarr(out, group=group, mode="w", consolidated=False)
        print(f"  wrote {out} group {group}: {int((frac >= threshold).sum())} IsAnnual cells, "
              f"{int((cover >= 0.5).sum())} cells with evt_coverage >= 0.5")


# --- Land mask from the Copernicus GLO-90 water-body mask -------------------------------

GLO90 = "https://copernicus-dem-90m.s3.amazonaws.com"


def glo90_width(lat):
    """Columns of a GLO-90 tile whose southern edge is at `lat` (rows are always 1200)."""
    a = abs(lat + 0.5)
    return 1200 if a < 50 else 800 if a < 60 else 600 if a < 70 else 400 if a < 80 else 240 if a < 85 else 120


def glo90_name(lat, lon):
    return (f"Copernicus_DSM_COG_30_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_"
            f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00")


def land_mask(cfg, region, workers, dry_run):
    import concurrent.futures as cf
    import threading
    from pyproj import Proj
    from rasterio.io import MemoryFile

    grid, x0, y0 = target_lattice(region)
    lat, lon = grid.lat, (grid.lon + 180) % 360 - 180
    need = {(int(np.floor(a)), int(np.floor(b)) if np.floor(b) < 180 else -180)
            for da in (-0.05, 0, 0.05) for db in (-0.1, 0, 0.1)
            for a, b in zip((lat + da).ravel(), ((lon + db + 180) % 360 - 180).ravel())}
    have = set()
    for t in requests.get(f"{GLO90}/tileList.txt", timeout=120).text.split():
        m = re.search(r"_([NS])(\d\d)_00_([EW])(\d\d\d)_00", t)
        if m:
            have.add(((1 if m[1] == "N" else -1) * int(m[2]), (1 if m[3] == "E" else -1) * int(m[4])))
    out = Path(cfg["paths"]["store"]) / "static" / f"{region}.zarr"
    print(f"landmask {region}: {len(need)} 1° tiles under the grid, {len(need & have)} in GLO-90, "
          f"{len(need - have)} absent (ocean, counted as water)")
    if dry_run:
        print(f"dry run: would read {len(need & have)} water masks (~30 kB each) and write land_frac, land to {out}")
        return
    P, n = Proj(grid.proj), grid.ny * grid.nx * 2
    local, accs, log = threading.local(), [], []

    def tile(t):
        if not hasattr(local, "acc"):
            local.acc, local.session = np.zeros(n, "i8"), requests.Session()
            accs.append(local.acc)
        tlat, tlon = t
        w = glo90_width(tlat)
        if t in have:
            name = glo90_name(tlat, tlon)
            url = f"{GLO90}/{name}_DEM/AUXFILES/{name}_WBM.tif"
            for attempt in range(8):
                try:
                    r = local.session.get(url, timeout=120)
                    r.raise_for_status()
                    break
                except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as err:
                    print(f"  {name}: {err!r}, retry {attempt + 1}")
                    time.sleep(2 ** attempt)
            else:
                raise SystemExit(f"could not fetch {url}")
            with MemoryFile(r.content) as mf, mf.open() as s:
                a = s.read(1)
                t0 = s.transform * (0.5, 0.5)   # centre of the first pixel: on the tile's NW corner
                if a.shape != (1200, w) or abs(t0[0] - tlon) > 1e-6 or abs(t0[1] - tlat - 1) > 1e-6:
                    raise ValueError(f"{name}: unexpected WBM grid {a.shape} {s.transform}")
            water = a > 0                 # 0 no water; 1 ocean, 2 lake, 3 river
            log.append((url, len(r.content)))
        else:
            water = np.ones((1200, w), bool)
        lats = tlat + 1 - np.arange(1200) / 1200           # pixel centres (GDAL applies AREA_OR_POINT=Point)
        lons = tlon + np.arange(w) / w
        x, y = P(*np.meshgrid(lons, lats))
        j = np.floor((x - x0) / grid.dx + 0.5).astype("i8")
        i = np.floor((y - y0) / grid.dx + 0.5).astype("i8")
        ok = (i >= 0) & (i < grid.ny) & (j >= 0) & (j < grid.nx)
        key = (i[ok] * grid.nx + j[ok]) * 2 + water[ok]
        if key.size:
            k0 = key.min()
            c = np.bincount(key - k0)
            local.acc[k0:k0 + c.size] += c

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(tile, sorted(need)))
    for url, size in log:
        log_download(cfg["paths"]["store"], "glo90_wbm", {"url": url, "bytes": size,
                     "product_version": "Copernicus DEM GLO-90 DGED, water-body mask", "valid_start": "", "valid_end": ""})
    counts = sum(accs).reshape(grid.ny, grid.nx, 2)
    total = counts.sum(-1)
    if (total == 0).any():
        raise ValueError(f"{int((total == 0).sum())} target cells received no GLO-90 pixel")
    frac = (counts[..., 0] / total).astype("f4")
    ds = xr.Dataset({"land_frac": (("y", "x"), frac), "land": (("y", "x"), (frac >= 0.5).astype("u1"))},
                    coords={"y": np.arange(grid.ny), "x": np.arange(grid.nx)})
    ds.land_frac.attrs["long_name"] = ("share of the cell's GLO-90 water-mask pixels (3 arc-second, by centre) "
                                       "that are not water; absent (ocean) tiles count as water")
    ds.land.attrs["long_name"] = "land_frac >= 0.5"
    vers = {"conus": "LF2010", "ak": "LF" + AK_VERSION_YEAR}[region]          # earliest EVT version
    try:
        cov = xr.open_zarr(out, group=f"evt/{vers}", consolidated=False).evt_coverage.values
        ds["us_land"] = (("y", "x"), ((frac >= 0.5) & (cov >= 0.5)).astype("u1"))
        ds.us_land.attrs["long_name"] = f"land and evt_coverage >= 0.5 in {vers} (domain_mask us_land)"
    except (FileNotFoundError, KeyError):
        print(f"  no evt/{vers} group yet: us_land not written (run static evt first)")
    ds.attrs.update(fmpipe_land_source=f"{GLO90} (AUXFILES/*_WBM.tif)", fmpipe_land_tiles_read=len(log),
                    fmpipe_land_tiles_absent=len(need - have), fmpipe_grid_reference=grid.reference,
                    fmpipe_git_commit=git_commit(), fmpipe_config=cfg["text"])
    ds.to_zarr(out, mode="a" if out.exists() else "w", consolidated=False)
    msg = f", us_land {int(ds.us_land.sum())}" if "us_land" in ds else ""
    print(f"  wrote {out}: land cells {int(ds.land.sum())} of {grid.ny * grid.nx}{msg}")


# --- LST offsets ------------------------------------------------------------------------

TZ_RELEASE = "2026f"
TZ_FILE = "timezones-1970.geojson.zip"   # zones identical since 1970 merged; land only (no oceans)
TZ_URL = f"https://github.com/evansiroky/timezone-boundary-builder/releases/download/{TZ_RELEASE}/{TZ_FILE}"
TZ_REFERENCE_DATE = datetime(2024, 1, 15, 12, tzinfo=timezone.utc)


def tz_zip(cfg, dry_run):
    """Path of the time-zone polygon zip in {scratch}/tz/, downloaded on first use."""
    path = scratch_dir(cfg) / "tz" / TZ_RELEASE / TZ_FILE
    if path.exists() or dry_run:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(TZ_URL, timeout=600)
    r.raise_for_status()
    path.write_bytes(r.content)
    log_download(cfg["paths"]["store"], "tz", {"url": TZ_URL, "bytes": len(r.content),
                                               "product_version": f"timezone-boundary-builder {TZ_RELEASE}",
                                               "valid_start": "", "valid_end": ""})
    return path


def standard_offset(tzid):
    """Standard UTC offset (hours, DST removed) of a tz zone on TZ_REFERENCE_DATE."""
    t = TZ_REFERENCE_DATE.astimezone(zoneinfo.ZoneInfo(tzid))
    return (t.utcoffset() - t.dst()).total_seconds() / 3600


def tzdata_version():
    for p in zoneinfo.TZPATH:
        f = Path(p) / "tzdata.zi"
        if f.exists():
            return f.read_text().split("\n", 1)[0].removeprefix("# version ").strip()
    return "unknown"


def lst_offsets(cfg, region, dry_run):
    import geopandas as gpd
    import shapely
    from scipy.ndimage import distance_transform_edt

    from fmpipe.sources import rtma

    grid = rtma.target_grid(region)
    path = tz_zip(cfg, dry_run)
    out = Path(cfg["paths"]["store"]) / "static" / f"{region}.zarr"
    if dry_run:
        print(f"dry run: would read {path} ({TZ_URL} if absent) and write lst_offset, tz_id "
              f"({grid.ny} x {grid.nx}) to {out}")
        return
    with zipfile.ZipFile(path) as z:
        member = z.namelist()[0]
    polys = gpd.read_file(f"/vsizip/{path}/{member}")
    lat, lon = grid.lat, (grid.lon + 180) % 360 - 180
    pts = shapely.points(lon.ravel(), lat.ravel())
    hit_pt, hit_poly = shapely.STRtree(polys.geometry.values).query(pts, predicate="intersects")
    zone = np.full(pts.size, -1, "i4")
    zone[hit_pt[::-1]] = hit_poly[::-1]      # a point on a shared border takes the first polygon
    zone = zone.reshape(lat.shape)
    empty = zone < 0
    rows, cols = distance_transform_edt(empty, return_distances=False, return_indices=True)
    zone = zone[rows, cols]                  # nearest cell with a zone
    used = np.unique(zone)
    names = [polys.tzid.iloc[i] for i in used]
    tz_id = np.searchsorted(used, zone).astype("i2")
    offsets = np.array([standard_offset(n) for n in names], "f4")
    ds = xr.Dataset({"lst_offset": (("y", "x"), offsets[tz_id]), "tz_id": (("y", "x"), tz_id)},
                    coords={"y": np.arange(grid.ny), "x": np.arange(grid.nx)})
    ds.lst_offset.attrs.update(units="hour", long_name="fixed standard UTC offset of the cell (LST = UTC + "
                               "lst_offset), DST removed, on the reference date")
    ds.tz_id.attrs.update(long_name="index into the tz_names attribute", tz_names=json.dumps(names))
    ds.attrs.update(fmpipe_lst_source=f"{TZ_URL} (sha256 {hashlib.sha256(path.read_bytes()).hexdigest()})",
                    fmpipe_lst_tzdata=tzdata_version(), fmpipe_lst_reference_date=TZ_REFERENCE_DATE.isoformat(),
                    fmpipe_lst_cells_from_nearest=int(empty.sum()), fmpipe_grid_reference=grid.reference,
                    fmpipe_git_commit=git_commit(), fmpipe_config=cfg["text"])
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_zarr(out, mode="a" if out.exists() else "w", consolidated=False)
    print(f"lst {region}: {grid.ny} x {grid.nx} cells, {int(empty.sum())} from the nearest zoned cell; "
          f"tzdata {tzdata_version()}; wrote {out}")
    for n, k in zip(names, np.bincount(tz_id.ravel(), minlength=len(names))):
        print(f"  {n:32} {standard_offset(n):+6.2f} h  {k:9d} cells")


def gsi_max(cfg, region, threads, dry_run, missing_only=False):
    """Per-cell MaxGSI from the Daymet 1991-2010 GSI climatology, on the
    domain cells of the config window, written as `gsi_max` to {store}/static/{region}.zarr.
    missing_only: compute only domain cells without a Daymet value (NaN, or filled with flag
    16) and keep the others. Finished tiles are cached in {store}/static/gsi_max_tiles_{region}/,
    so a rerun after a time limit resumes."""
    import yaml
    from fmpipe.nfdrs4 import live
    from fmpipe.sources import daymet, rtma
    params = yaml.safe_load(PARAMS.read_text())
    gsi_keys = ["MAPeriod", "TminMin", "TminMax", "VPDMin", "VPDMax", "DaylMin", "DaylMax", "UseVPDAvg"]
    if any(params["herb"][k] != params["woody"][k] for k in gsi_keys) or params["herb"]["UseVPDAvg"]:
        raise SystemExit("gsi-max assumes equal herb/woody GSI parameters and UseVPDAvg false")
    lp = live.param_vector(params["herb"])
    out = Path(cfg["paths"]["store"]) / "static" / f"{region}.zarr"
    st = xr.open_zarr(out, consolidated=False)
    r0, r1, c0, c1 = rtma.window(cfg, region)
    domain = st[cfg.get("domain_mask", "us_land")].values[r0:r1, c0:c1].astype(bool)
    full = np.full((st.sizes["y"], st.sizes["x"]), np.nan, np.float32)
    keep = np.zeros(domain.shape, bool)
    if missing_only and "gsi_max" in st:
        old = st.gsi_max.values[r0:r1, c0:c1].astype(np.float32)
        if "gsi_max_fill" in st:
            old[st.gsi_max_fill.values[r0:r1, c0:c1] == 16] = np.nan
        keep = domain & np.isfinite(old)
        full[r0:r1, c0:c1][keep] = old[keep]
    need = domain & ~keep
    size = daymet.TILE[region]
    n_tiles = sum(need[r:r + size, c:c + size].any() for r in range(0, need.shape[0], size)
                  for c in range(0, need.shape[1], size))
    print(f"gsi-max {region}: rows {r0}-{r1}, cols {c0}-{c1}, {int(domain.sum())} domain cells, "
          f"{int(keep.sum())} kept, {int(need.sum())} to compute in {n_tiles} tiles of {size} "
          f"({n_tiles * 12 * (daymet.YEARS[1] - daymet.YEARS[0] + 1)} requests), "
          f"Daymet {daymet.YEARS[0]}-{daymet.YEARS[1]}, {threads} threads", flush=True)
    if dry_run or not need.any():
        return
    cache = out.parent / f"gsi_max_tiles_{region}"
    vals = daymet.max_gsi(region, np.arange(r0, r1), np.arange(c0, c1), need, lp, threads=threads,
                          cache=cache)
    full[r0:r1, c0:c1][need] = vals[need]
    ds = xr.Dataset({"gsi_max": (("y", "x"), full)},
                    coords={"y": np.arange(st.sizes["y"]), "x": np.arange(st.sizes["x"])})
    ds.gsi_max.attrs.update(
        long_name="MaxGSI: mean over years of the annual maximum of the 21-day mean daily GSI "
                  "(NFDRS4 herb GSI parameters) from Daymet; NaN outside the computed domain cells",
        source=daymet.PRODUCT_VERSION, years=f"{daymet.YEARS[0]}-{daymet.YEARS[1]}",
        window=f"rows {r0}-{r1}, cols {c0}-{c1}", git_commit=git_commit())
    ds.to_zarr(out, mode="a", consolidated=False)
    # mode "a" keeps an existing variable's attributes: write them directly
    import zarr
    zarr.open_array(out / "gsi_max", mode="r+").attrs.update(ds.gsi_max.attrs)
    v = full[r0:r1, c0:c1][domain]
    print(f"gsi-max {region}: wrote gsi_max to {out}; p5/p50/p95 "
          f"{np.nanpercentile(v, 5):.2f}/{np.nanpercentile(v, 50):.2f}/{np.nanpercentile(v, 95):.2f}; "
          f"NaN domain cells {int(np.isnan(v).sum())}")
    gsi_max_fill(cfg, region)


def gsi_max_fill(cfg, region):
    """Domain cells without a Daymet MaxGSI (outside Daymet, e.g. the western Aleutians)
    take the value of the nearest cell that has one; `gsi_max_fill` = 16
    there, 0 elsewhere."""
    from scipy.ndimage import distance_transform_edt
    from fmpipe.sources import rtma
    out = Path(cfg["paths"]["store"]) / "static" / f"{region}.zarr"
    st = xr.open_zarr(out, consolidated=False)
    r0, r1, c0, c1 = rtma.window(cfg, region)
    domain = st[cfg.get("domain_mask", "us_land")].values[r0:r1, c0:c1].astype(bool)
    full = st.gsi_max.values.astype(np.float32)
    vals = full[r0:r1, c0:c1]
    if "gsi_max_fill" in st:
        vals[st.gsi_max_fill.values[r0:r1, c0:c1] == 16] = np.nan   # filled earlier: refill
    have = np.isfinite(vals)
    if not have.any():
        raise SystemExit(f"gsi-max {region}: no Daymet values in the window")
    dist, (iy, ix) = distance_transform_edt(~have, return_indices=True)
    take = domain & ~have
    vals[take] = vals[iy[take], ix[take]]
    flag = np.zeros(full.shape, np.uint8)
    flag[r0:r1, c0:c1][take] = 16
    km = dist[take] * rtma.target_grid(region).dx / 1000 if take.any() else np.zeros(1)
    ds = xr.Dataset({"gsi_max": (("y", "x"), full), "gsi_max_fill": (("y", "x"), flag)},
                    coords={"y": np.arange(st.sizes["y"]), "x": np.arange(st.sizes["x"])})
    ds.gsi_max.attrs.update(st.gsi_max.attrs)
    ds.gsi_max_fill.attrs.update(
        long_name="fill flag of gsi_max: 16 = MaxGSI of the nearest cell with a Daymet value "
                  "(domain cells outside Daymet), 0 = Daymet", filled_cells=int(take.sum()),
        max_distance_km=float(km.max()), git_commit=git_commit())
    ds.to_zarr(out, mode="a", consolidated=False)
    print(f"gsi-max {region}: {int(take.sum())} domain cells without a Daymet value filled from the "
          f"nearest cell (flag 16), up to {km.max():.0f} km away")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("inventory-evt", help="list EVT zips and draft configs/evt_versions.csv")
    inv.add_argument("--config", required=True)
    inv.add_argument("--dry-run", action="store_true", help="print only; write nothing")
    evt = sub.add_parser("evt", help="aggregate EVT versions to the target grid: counts, annual_frac, "
                                     "evt_coverage, IsAnnual")
    evt.add_argument("--config", required=True)
    evt.add_argument("--region", choices=["conus", "ak"], required=True)
    evt.add_argument("--version", help="one version, e.g. LF2010 (default: every version in evt_versions.csv)")
    evt.add_argument("--workers", type=int, default=os.cpu_count(), help="reader threads (default: all CPUs)")
    evt.add_argument("--extract", action=argparse.BooleanOptionalAction, default=None,
                     help="unzip the raster to scratch first (default: config evt_extract, else no)")
    evt.add_argument("--dry-run", action="store_true", help="print only; extract and write nothing")
    lm = sub.add_parser("landmask", help="land_frac, land and us_land from the Copernicus GLO-90 water mask")
    lm.add_argument("--config", required=True)
    lm.add_argument("--region", choices=["conus", "ak"], required=True)
    lm.add_argument("--workers", type=int, default=os.cpu_count(), help="threads (default: all CPUs)")
    lm.add_argument("--dry-run", action="store_true", help="print only; download and write nothing")
    lst = sub.add_parser("lst", help="per-cell standard UTC offsets from time-zone polygons")
    lst.add_argument("--config", required=True)
    lst.add_argument("--region", choices=["conus", "ak"], required=True)
    lst.add_argument("--dry-run", action="store_true", help="print only; download and write nothing")
    gm = sub.add_parser("gsi-max", help="per-cell MaxGSI from the Daymet 1991-2010 GSI climatology")
    gm.add_argument("--config", required=True)
    gm.add_argument("--region", choices=["conus", "ak"], required=True)
    gm.add_argument("--threads", type=int, default=8, help="concurrent Earth Engine requests")
    gm.add_argument("--dry-run", action="store_true", help="print only; fetch and write nothing")
    gm.add_argument("--fill-only", action="store_true",
                    help="only fill domain cells without a Daymet value from the nearest cell")
    gm.add_argument("--missing-only", action="store_true",
                    help="compute only domain cells without a Daymet value; keep the others")
    args = parser.parse_args()
    if args.command == "gsi-max" and args.fill_only:
        gsi_max_fill(load_config(args.config), args.region)
    elif args.command == "gsi-max":
        gsi_max(load_config(args.config), args.region, args.threads, args.dry_run, args.missing_only)
    elif args.command == "inventory-evt":
        inventory_evt(load_config(args.config), args.dry_run)
    elif args.command == "evt":
        cfg = load_config(args.config)
        extract = cfg.get("evt_extract", False) if args.extract is None else args.extract
        evt_aggregate(cfg, args.region, args.version, args.workers, extract, args.dry_run)
    elif args.command == "landmask":
        land_mask(load_config(args.config), args.region, args.workers, args.dry_run)
    elif args.command == "lst":
        lst_offsets(load_config(args.config), args.region, args.dry_run)


if __name__ == "__main__":
    main()
