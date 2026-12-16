"""Fuel moisture: run the fuel moisture models for one (region, variant), each tile
streamed through every year of the period.

Inputs: store/met/{region}/{year}.zarr and store/precip/{variant}/{region}/{year}.zarr
(build_inputs), store/static/{region}.zarr (static), configs/nfdrs4_params.yaml.

Steps (tiles are independent, so `run` can go as a job array with one tile per task):
  prepare  create every delivered year's output stores (metadata, under NAME.zarr.tmp).
           Refuses if the run already has state files; --fresh deletes them.
  tiles    print the number of tiles with domain cells.
  run      stream each tile (or only --tile-index) from a fresh model state at the region's
           spin-up start to period.end, year by year. After each year the tile's outputs go
           to the .tmp stores and its state to state/{variant}/{region}/{tile}/{year}.npz;
           a rerun resumes after the last year with a state file. An hour with T, Td,
           precip or solar missing is not passed to the model (fm_skipped = 1).
  finish   check that every tile has every year, then rename the stores into place.

Outputs, from period.start on (AK: from the spin-up start plus ak_fm_delivery_lag_days):
  store/fm/{variant}/{region}/{year}.zarr             fm1, fm10, fm100 (hourly), fm_skipped
  store/live/{region}/{year}.zarr                     herb, woody, gsi with per-cell MaxGSI
  store/live_gsi1/{region}/{year}.zarr                the same with MaxGSI = 1 (NFDRS4 default)
  store/fm_simard_lag/{variant}/{region}/{year}.zarr  dead fuels from the time-lag model
Live fuels are daily by cell-local date (date_lst), the value after the 13 LST update. They
do not depend on precipitation and are written by the `best` run only.

Dead-fuel model (driver.dead_model or --dead-model): `nfdrs4` runs the NFDRS4 port and
writes the first three stores; `simard_lag` runs fmpipe/simard_lag.py and writes the last.
MaxGSI (driver.gsi_max_modes or --gsi-max-mode): `daymet_climatology` uses the gsi_max
layer of the static store (live/), `constant` the configured MaxGSI (live_gsi1/).

  python -m fmpipe.fuel_moisture prepare --config configs/hpc.yaml --region conus --variant best
  python -m fmpipe.fuel_moisture run     --config configs/hpc.yaml --region conus --variant best
  python -m fmpipe.fuel_moisture finish  --config configs/hpc.yaml --region conus --variant best
"""

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fmpipe import simard_lag, static
from fmpipe.build_inputs import period_hours, spinup_start, store_path, tiles, window_latlon
from fmpipe.common import (REPO, create_store, finish_store, lazy, load_config, store_attrs,
                           write_tile)
from fmpipe.nfdrs4 import driver

PARAMS = REPO / "configs" / "nfdrs4_params.yaml"
COLUMN = 32
FILL16 = np.iinfo(np.uint16).max


def evt_for_year(region, year):
    with open(static.VERSIONS_CSV) as f:
        rows = list(csv.DictReader(f))
    return "LF" + static.evt_version_for_year(rows, region, year)["product_year"]


def open_input(cfg, *parts):
    path = store_path(cfg, *parts)
    if not path.exists():
        raise SystemExit(f"no input store {path}")
    print(f"  input {path}")
    return xr.open_zarr(path, consolidated=False)


def load_inputs(cfg, region, variant, year):
    """The year's met and precip stores, and on their cells the LST offset, IsAnnual, the
    domain mask and the name of the EVT version used."""
    met = open_input(cfg, "met", region, f"{year}.zarr")
    pre = open_input(cfg, "precip", variant, region, f"{year}.zarr")
    static_path = Path(cfg["paths"]["store"]) / "static" / f"{region}.zarr"
    st = xr.open_zarr(static_path, consolidated=False).sel(y=met.y, x=met.x)
    evt = evt_for_year(region, year)
    is_annual = xr.open_zarr(static_path, group=f"evt/{evt}", consolidated=False).IsAnnual.sel(
        y=met.y, x=met.x).values.astype(bool)
    mask = st[cfg.get("domain_mask", "us_land")].values.astype(bool)
    return met, pre, st.lst_offset.values.astype(np.int64), is_annual, mask, evt


# Store roots by dead-fuel model and live-fuel MaxGSI mode
FM_ROOT = {"nfdrs4": "fm", "simard_lag": "fm_simard_lag"}
STATE_ROOT = {"nfdrs4": "state", "simard_lag": "state_simard_lag"}
LIVE_ROOT = {"daymet_climatology": "live", "constant": "live_gsi1"}


def dead_model(params, args):
    return getattr(args, "dead_model", None) or params["config"]["driver"].get("dead_model", "nfdrs4")


def gsi_max_modes(params, args):
    modes = getattr(args, "gsi_max_mode", None) or params["config"]["driver"].get("gsi_max_modes", ["constant"])
    for mode in modes:
        if mode not in LIVE_ROOT:
            raise SystemExit(f"unknown gsi_max_mode {mode!r}")
    return list(dict.fromkeys(modes))


def state_file(cfg, variant, region, tile, year, model="nfdrs4"):
    return store_path(cfg, STATE_ROOT[model], variant, region, tile, f"{year}.npz")


def run_tile(cfg, params, model, met, pre, offset, is_annual, mask, lat, hours, ys, xs, state,
             max_gsi, dates):
    """Run every domain cell of one tile; returns hourly dead (3, t, ny, nx) uint16,
    skipped (t, ny, nx) uint8, and daily live (products, 3, dates, ny, nx) float32 (the
    value after the RegObsHour LST update of each cell-local date; NaN = no value), or
    None for simard_lag or without dates. max_gsi: (products, ny, nx) for the window."""
    ny, nx = len(range(*ys.indices(met.sizes["y"]))), len(range(*xs.indices(met.sizes["x"])))
    nt = len(hours)
    dead = np.full((3, nt, ny, nx), FILL16, np.uint16)
    want_live = model == "nfdrs4" and dates is not None
    live = np.full((len(max_gsi), 3, len(dates), ny, nx), np.nan, np.float32) if want_live else None
    skipped = np.zeros((nt, ny, nx), np.uint8)
    t0 = int(hours[0].value // 3_600_000_000_000)
    for r in range(0, ny, COLUMN):
        for c in range(0, nx, COLUMN):
            sy, sx = slice(ys.start + r, ys.start + r + COLUMN), slice(xs.start + c, xs.start + c + COLUMN)
            m = mask[sy, sx]
            if not m.any():
                continue
            get = lambda ds, v: ds[v].isel(y=sy, x=sx).sel(time=hours).values
            cells = np.nonzero(m)
            take = lambda a: a[:, cells[0], cells[1]].T          # (cells, time)
            key = (r, c)
            off = offset[sy, sx]
            if model == "simard_lag":
                t_f, rh, ppt, _ = driver.to_nfdrs4_units(get(met, "t2m"), get(met, "d2m"),
                                                         get(pre, "precip"), 0.0)
                if key not in state:
                    state[key] = simard_lag.new_state(len(cells[0]))
                d = simard_lag.run_cells(state[key], take(t_f), take(rh), take(ppt), t0)
            else:
                t_f, rh, ppt, sol = driver.to_nfdrs4_units(get(met, "t2m"), get(met, "d2m"),
                                                           get(pre, "precip"), get(met, "ghi"))
                # Daily snow flag by cell-local date -> hourly
                sdates = met.date_lst.values.astype("datetime64[D]").astype(np.int64)
                local_day = (t0 + np.arange(nt)[:, None, None] + off[None]) // 24
                di = local_day - sdates[0]
                sflag = met.snow_flag.isel(y=sy, x=sx).values
                jj, ii = np.meshgrid(np.arange(off.shape[0]), np.arange(off.shape[1]), indexing="ij")
                snow = sflag[np.clip(di, 0, len(sdates) - 1), jj[None], ii[None]].astype(np.float64)
                snow[(di < 0) | (di >= len(sdates))] = 0.0
                if key not in state:
                    state[key] = driver.new_state(len(cells[0]), params, n_live=len(max_gsi))
                d, lv = driver.run_cells(state[key], params, take(t_f), take(rh), take(ppt), take(sol),
                                         take(snow), t0, off[cells], lat[sy, sx][cells],
                                         is_annual[sy, sx][cells], max_gsi[:, sy, sx][:, cells[0], cells[1]])
                if want_live:
                    live[:, :, :, r + cells[0], c + cells[1]] = daily_live(
                        lv, nt, t0, off[cells], params["reg_obs_hour"], dates)
            q = np.where(np.isnan(d), FILL16, np.round(d * 100)).astype(np.uint16)
            dead[:, :, r + cells[0], c + cells[1]] = q.transpose(0, 2, 1)
            skipped[:, r + cells[0], c + cells[1]] = np.isnan(d[0]).T
    return dead, skipped, live


def daily_live(lv, nt, t0, offset, reg_hour, dates):
    """lv (products, 3, cells, hours) -> (products, 3, dates, cells): the value after the
    RegObsHour LST update of each cell-local date (NaN if none)."""
    d0 = dates.values.astype("datetime64[D]").astype(np.int64)
    k = d0[:, None] * 24 + reg_hour - offset[None] - t0      # hour index of 13 LST
    ok = (k >= 0) & (k < nt)
    kk = np.clip(k, 0, nt - 1)
    cc = np.broadcast_to(np.arange(len(offset)), kk.shape)
    return np.where(ok, lv[:, :, cc, kk], np.nan).astype(np.float32)


def delivery_start(cfg, region):
    """First delivered hour: period.start; for AK not before the spin-up start plus
    ak_fm_delivery_lag_days (2013-05-08)."""
    start = pd.Timestamp(cfg["period"]["start"])
    if region == "ak" and "ak_fm_delivery_lag_days" in cfg:
        start = max(start, spinup_start(cfg, region) + pd.Timedelta(days=int(cfg["ak_fm_delivery_lag_days"])))
    return start


def run_years(cfg, region):
    return list(range(spinup_start(cfg, region).year, pd.Timestamp(cfg["period"]["end"]).year + 1))


def out_paths(cfg, params, args, year):
    """(fm store, {gsi_max_mode: live store}) of a year; None, {} for a spin-up-only year.
    Live stores only for nfdrs4 and best."""
    if year < delivery_start(cfg, args.region).year:
        return None, {}
    model = dead_model(params, args)
    fm = store_path(cfg, FM_ROOT[model], args.variant, args.region, f"{year}.zarr")
    if model != "nfdrs4" or args.variant != "best":
        return fm, {}
    return fm, {mode: store_path(cfg, LIVE_ROOT[mode], args.region, f"{year}.zarr")
                for mode in gsi_max_modes(params, args)}


def all_paths(fm, live):
    return ([fm] if fm is not None else []) + list(live.values())


def tmp_of(path):
    return Path(str(path) + ".tmp")


def open_year(cfg, params, args, year):
    """One year of the run, everything but the tile data: inputs (lazy), static layers,
    hours, delivered hours and dates, output paths and store attributes."""
    region, variant = args.region, args.variant
    met, pre, offset, is_annual, mask, evt = load_inputs(cfg, region, variant, year)
    sources = sorted(set(json.loads(met.attrs["fmpipe_sources"])) | set(json.loads(pre.attrs["fmpipe_sources"])))
    hours = period_hours(cfg, year, region)
    if pd.Timestamp(met.time.values[0]) > hours[0]:
        raise SystemExit(f"met starts {pd.Timestamp(met.time.values[0])}, after this run's first hour "
                         f"{hours[0]} (AK: period.ak_spinup_start 2013-03-19T00)")
    deliver = hours >= delivery_start(cfg, region)
    fm_path, live_paths = out_paths(cfg, params, args, year)
    if deliver.any() != (fm_path is not None):
        raise SystemExit(f"{year}: delivered hours do not match the delivered years")
    lat, _, _ = window_latlon(region, met.y.values, met.x.values)
    out_hours = hours[deliver]
    dates = pd.date_range(out_hours[0].normalize() - pd.Timedelta(days=1),
                          out_hours[-1].normalize() + pd.Timedelta(days=1), freq="D") if deliver.any() else None
    # MaxGSI per live product: NaN keeps the configured constant.
    model = dead_model(params, args)
    modes = gsi_max_modes(params, args) if model == "nfdrs4" else []
    max_gsi = np.full((len(modes),) + offset.shape, np.nan)
    for p, mode in enumerate(modes):
        if mode == "daymet_climatology":
            st = xr.open_zarr(Path(cfg["paths"]["store"]) / "static" / f"{region}.zarr", consolidated=False)
            if "gsi_max" not in st:
                raise SystemExit("gsi_max_mode daymet_climatology: run `python -m fmpipe.static gsi-max` first")
            max_gsi[p] = st.gsi_max.sel(y=met.y, x=met.x).values.astype(np.float64)
            if np.isnan(max_gsi[p][mask]).any():
                raise SystemExit(f"gsi_max is missing on {int(np.isnan(max_gsi[p][mask]).sum())} domain cells")
    attrs = dict(fmpipe_variant=variant, fmpipe_dead_model=model,
                 **({"fmpipe_nfdrs4_params": PARAMS.read_text(), "fmpipe_is_annual_source": "evt",
                     "fmpipe_evt_version": f"{year}: {evt}"} if model == "nfdrs4" else
                    {"fmpipe_simard_lag": f"Simard (1968) EMC, lags {simard_lag.TAUS} h, rain hour "
                                          f">= {simard_lag.RAIN_IN} in: target 41 + 0.5 x rain hours "
                                          "in 24 h"}),
                 fmpipe_grid=met.attrs.get("fmpipe_grid", ""))
    return dict(met=met, pre=pre, offset=offset, is_annual=is_annual, mask=mask, lat=lat,
                max_gsi=max_gsi, modes=modes, model=model, hours=hours, deliver=deliver,
                out_hours=out_hours, dates=dates, sources=sources, attrs=attrs, evt=evt,
                fm_path=fm_path, live_paths=live_paths)


def run_tiles(cfg, yr):
    """[(tile id, ys, xs)] of the tiles holding domain cells, in a fixed order (the array
    task index points into this list)."""
    y, x, mask = yr["met"].y.values, yr["met"].x.values, yr["mask"]
    return [(f"{y[ys][0]}_{x[xs][0]}", ys, xs) for ys, xs in tiles(len(y), len(x), int(cfg["tile_size"]))
            if mask[ys, xs].any()]


def prepare(cfg, params, args):
    """Create every delivered year's stores (metadata only, under .tmp)."""
    state_root = store_path(cfg, STATE_ROOT[dead_model(params, args)], args.variant, args.region)
    if any(state_root.rglob("*.npz")):
        if not args.fresh:
            raise SystemExit(f"{state_root} holds state files of an earlier run: `run` resumes it; "
                             "`prepare --fresh` deletes them and starts over")
        shutil.rmtree(state_root)
    tile = int(cfg["tile_size"])
    for year in run_years(cfg, args.region):
        yr = open_year(cfg, params, args, year)
        if yr["fm_path"] is None:
            print(f"{year}: {len(yr['hours'])} h from {yr['hours'][0]}, spin-up only (state files)")
            continue
        y, x, nt = yr["met"].y.values, yr["met"].x.values, len(yr["out_hours"])
        fm = xr.Dataset({**{v: (("time", "y", "x"), lazy((nt, len(y), len(x))))
                            for v in ("fm1", "fm10", "fm100")},
                         "fm_skipped": (("time", "y", "x"), lazy((nt, len(y), len(x)), np.uint8))},
                        coords={"time": yr["out_hours"], "y": y, "x": x},
                        attrs=store_attrs(cfg, yr["sources"], fmpipe_kind="fm", **yr["attrs"]))
        create_store(yr["fm_path"], fm, tile)
        for mode, path in yr["live_paths"].items():
            dates = yr["dates"]
            lv = xr.Dataset({v: (("date_lst", "y", "x"), lazy((len(dates), len(y), len(x))))
                             for v in ("herb", "woody", "gsi")},
                            coords={"date_lst": dates, "y": y, "x": x},
                            attrs=store_attrs(cfg, yr["sources"], fmpipe_kind="live",
                                              fmpipe_gsi_max_mode=mode, **yr["attrs"]))
            create_store(path, lv, tile)
        print(f"{year}: {len(yr['hours'])} h from {yr['hours'][0]}, delivered from {yr['out_hours'][0]}, "
              f"dead model {yr['model']}" + (f", EVT {yr['evt']}" if yr["model"] == "nfdrs4" else "")
              + "; created " + ", ".join(str(tmp_of(p)) for p in all_paths(yr["fm_path"], yr["live_paths"])))
    n = len(run_tiles(cfg, open_year(cfg, params, args, run_years(cfg, args.region)[0])))
    print(f"{n} tiles with domain cells: run them as array tasks 0-{n - 1}")


def run(cfg, params, args):
    """Stream each tile (one, with --tile-index) through every year of the period, resuming
    after the last year that has a state file."""
    region, variant = args.region, args.variant
    model = dead_model(params, args)
    years = run_years(cfg, region)
    for year in years:
        for path in all_paths(*out_paths(cfg, params, args, year)):
            if not tmp_of(path).exists():
                raise SystemExit(f"no {tmp_of(path)}: run `prepare` first (or the run was already finished)")
    first = open_year(cfg, params, args, years[0])
    todo = run_tiles(cfg, first)
    if args.tile_index is not None:
        if args.tile_index >= len(todo):
            raise SystemExit(f"tile index {args.tile_index}: the run has {len(todo)} tiles (0-{len(todo) - 1})")
        todo = [todo[args.tile_index]]
    for tile_id, ys, xs in todo:
        done = [yr for yr in years if state_file(cfg, variant, region, tile_id, yr, model).exists()]
        state = _load_state(state_file(cfg, variant, region, tile_id, done[-1], model)) if done else {}
        rest = years[years.index(done[-1]) + 1:] if done else years
        cells = int(first["mask"][ys, xs].sum())
        if not rest:
            print(f"tile {tile_id}: all years done")
            continue
        print(f"tile {tile_id}: {cells} domain cells, years {rest[0]}-{years[-1]}"
              + (f" (resuming after {done[-1]})" if done else " (fresh start)"), flush=True)
        started = time.time()
        for year in rest:
            yr = first if year == years[0] else open_year(cfg, params, args, year)
            dead, skipped, live = run_tile(cfg, params, model, yr["met"], yr["pre"], yr["offset"],
                                           yr["is_annual"], yr["mask"], yr["lat"], yr["hours"], ys, xs,
                                           state, yr["max_gsi"], yr["dates"] if yr["live_paths"] else None)
            deliver, y, x = yr["deliver"], yr["met"].y.values, yr["met"].x.values
            if yr["fm_path"] is not None:
                dv = {v: (("time", "y", "x"), np.where(dead[k][deliver] == FILL16, np.nan,
                                                       dead[k][deliver] / 100.0).astype(np.float32))
                      for k, v in enumerate(("fm1", "fm10", "fm100"))}
                dv["fm_skipped"] = (("time", "y", "x"), skipped[deliver])
                write_tile(tmp_of(yr["fm_path"]),
                           xr.Dataset(dv, coords={"time": yr["out_hours"], "y": y[ys], "x": x[xs]}))
            for p, path in enumerate(yr["live_paths"].values()):
                write_tile(tmp_of(path), xr.Dataset(
                    {v: (("date_lst", "y", "x"), live[p, k]) for k, v in enumerate(("herb", "woody", "gsi"))},
                    coords={"date_lst": yr["dates"], "y": y[ys], "x": x[xs]}))
            _save_state(state_file(cfg, variant, region, tile_id, year, model), state)
            print(f"  tile {tile_id} {year}: done ({time.time() - started:.0f} s)", flush=True)


def finish(cfg, params, args):
    """Check every tile finished every year, then rename the stores into place."""
    region, variant = args.region, args.variant
    model = dead_model(params, args)
    years = run_years(cfg, region)
    ids = [t for t, _, _ in run_tiles(cfg, open_year(cfg, params, args, years[0]))]
    missing = {yr: [t for t in ids if not state_file(cfg, variant, region, t, yr, model).exists()]
               for yr in years}
    if any(missing.values()):
        for yr, m in missing.items():
            if m:
                print(f"{yr}: {len(m)} of {len(ids)} tiles not done, e.g. {', '.join(m[:5])}")
        raise SystemExit("not finished: resubmit the run array (finished tiles and years are skipped)")
    for year in years:
        for path in all_paths(*out_paths(cfg, params, args, year)):
            finish_store(tmp_of(path), path)
            print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    for name in ("prepare", "tiles", "run", "finish"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--region", choices=["conus", "ak"], default="conus")
        p.add_argument("--variant", choices=["best", "ops"], required=True)
        p.add_argument("--gsi-max-mode", choices=["constant", "daymet_climatology"], nargs="+",
                       help="live products to write (override driver.gsi_max_modes of "
                            "configs/nfdrs4_params.yaml); constant -> live_gsi1/, "
                            "daymet_climatology -> live/")
        p.add_argument("--dead-model", choices=["nfdrs4", "simard_lag"],
                       help="override driver.dead_model; simard_lag writes fm_simard_lag/ only")
        if name == "prepare":
            p.add_argument("--fresh", action="store_true",
                           help="delete the run's state files and start over")
        if name == "run":
            p.add_argument("--tile-index", type=int,
                           help="run only this tile (the SLURM array task index); default all tiles")
    args = parser.parse_args()
    cfg = load_config(args.config)
    params = driver.load_params(PARAMS)
    if args.step == "tiles":
        print(len(run_tiles(cfg, open_year(cfg, params, args, run_years(cfg, args.region)[0]))))
    else:
        {"prepare": prepare, "run": run, "finish": finish}[args.step](cfg, params, args)


def _save_state(path, state):
    """One npz per tile: arrays of each 32x32 column, keyed '{r}_{c}/{name}'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"{r}_{c}/{k}": v for (r, c), st in state.items() for k, v in st.items()}
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.rename(path)


def _load_state(path):
    state = {}
    with np.load(path) as z:
        for name in z.files:
            col, k = name.split("/")
            r, c = map(int, col.split("_"))
            state.setdefault((r, c), {})[k] = z[name]
    return state


if __name__ == "__main__":
    main()
