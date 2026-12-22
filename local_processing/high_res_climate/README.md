# Gridded NFDRS4 fuel moisture, 2012–2024

The database holds hourly dead fuel moisture (1-, 10- and 100-hour), and daily live fuel
moisture (herbaceous and woody) and Growing Season Index, on the RTMA/URMA grids for CONUS
(2.5 km) and Alaska (3 km). Dead fuels have two precipitation variants: `best`
(retrospective products) and `ops` (products available in near real time).

## NFDRS4 port

`fmpipe/nfdrs4/` is a Numba port of the U.S. Forest Service NFDRS4 C++ library,
https://github.com/firelab/NFDRS4, commit `84223b95`. Dead fuels use the Nelson stick model
and live fuels the GSI model. Comments cite the C++ source lines that each block reproduces.
The 1000-hour fuels and fire danger indices are not computed. On synthetic and real hourly
forcing, the port matched the compiled C++ to within 1e-12 % moisture content. Parameters are
in `configs/nfdrs4_params.yaml`.

## Input data

| Input | Source | Module in `fmpipe/sources/` |
|---|---|---|
| Temperature, dewpoint, wind | URMA and RTMA (AWS); RTMA on Google Earth Engine before 2013-03-19 | `urma`, `rtma`, `rtma_gee` |
| Precipitation, CONUS | `best`: AORC v1.1; `ops`: URMA/RTMA | `aorc`, `urma`, `rtma`, `rtma_gee` |
| Precipitation, Alaska | IMERG v07; `best`: Final run, `ops`: Late run | `imerg_final`, `imerg_late` |
| Solar radiation | NSRDB v4 | `nsrdb` |
| Snow cover | IMS 4 km (NSIDC G02156) | `ims` |
| Gap filling, CONUS before 2013-03-19 | NAM 12 km (NCEI) | `nam` |
| Annual or perennial herbaceous fuel | LANDFIRE Existing Vegetation Type | (read by `fmpipe.static`) |
| Maximum GSI climatology, 1991–2010 | Daymet V4 | `daymet` |

Each module's docstring gives the exact source location, time convention and regridding method.

## Steps

Each step is a command run from this directory, per region (`conus` or `ak`). `--help` gives
its options and a description of its outputs.

1. **`fmpipe.static`** builds the static layers: annual-herb flag, land mask, local standard
   time offset, and per-cell maximum GSI.
2. **`fmpipe.download`** fetches each source, puts it on the target grid, and logs every file's
   URL, version and download time.
3. **`fmpipe.build_inputs`** merges the sources into yearly meteorology (`met`) and
   precipitation (`precip`) stores. It fills gaps and flags every filled value; the flag codes
   are listed at the top of the module.
4. **`fmpipe.fuel_moisture`** runs the model continuously through all years, tile by tile, and
   writes the fuel moisture stores. Besides the NFDRS4 output it can write live fuels with a
   constant maximum GSI of 1, and dead fuels from a simpler time-lag model
   (`fmpipe/simard_lag.py`).

`fmpipe/common.py` holds shared helpers for configuration, logging and storage.

```bash
conda env create -f environment.yml -p ./env
C="--config configs/hpc.yaml --region conus"

# 1. Static layers (then landmask, lst and gsi-max, like evt and in this order)
./env/bin/python -m fmpipe.static inventory-evt --config configs/hpc.yaml
./env/bin/python -m fmpipe.static evt $C

# 2. Download (repeat for each source and period)
./env/bin/python -m fmpipe.download $C --sources urma --start 2020-07-01 --end 2020-07-31T23

# 3. Yearly inputs (repeat for each year; `ops` before `best`)
./env/bin/python -m fmpipe.build_inputs met $C --year 2020
./env/bin/python -m fmpipe.build_inputs precip $C --year 2020 --variant ops
./env/bin/python -m fmpipe.build_inputs precip $C --year 2020 --variant best

# 4. Fuel moisture (repeat for --variant ops)
./env/bin/python -m fmpipe.fuel_moisture prepare $C --variant best
./env/bin/python -m fmpipe.fuel_moisture run     $C --variant best
./env/bin/python -m fmpipe.fuel_moisture finish  $C --variant best
```
