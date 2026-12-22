# PyroStack

Code used to generate the PyroStack wildfire trajectory dataset (version 1.1). For a detailed description of the PyroStack dataset's contents, view `Dataset_README.md`.

## Setup

Install the core datacube-generation environment (Python 3.11) with uv:

```bash
uv sync
```

Install the optional dependencies for the machine learning training code:

```bash
uv sync --extra ml
```

Run commands from the repository root through uv so they use the project environment. For example, this builds the data cube of the Caldor Fire:

```bash
uv run python src/main.py
```

The Pyretechnics example also needs the `pyretechnics` and `cartopy` packages, and the plotting notebooks need `cartopy` and Jupyter. `uv sync` does not install these.

## Repository Structure

We separate the input files used as an initial point for PyroStack generation from the code that runs the data acquisition and processing.

### Input Files

Input files with metadata about the fires are stored in the `inputData` directory:
- `fireslist2012-2024.csv`: All 7,739 fires in the FEDS-MTBS dataset. Information for each fire includes its year (`Year`), MTBS incident name (`Incid_Name`), MTBS unique identifier (`Event_ID`), final burned area in acres (`BurnBndAc`), start date (`tst`), end date (`ted`), and the bounding box of its final burned area (`lon0`, `lon1`, `lat0`, `lat1`).
- `fireslist2012-2024_withtype_no_fline_hawaii.csv`: The 6,994 candidate fires: the above without fires that have no active fire line data and fires in Hawaii, with the incident type (`Incid_Type`).
- `fireslist2012-2024_trimmed.csv`: The candidate fires with their active spread windows (`fst_st`, `fst_ed`).
- `fireslist2012-2024_filtered_trimmed.csv`: The 2,156 fires in PyroStack version 1.1, with their active spread windows. This is the fire list the pipeline reads.
- `LF2014_EVT.csv`, `LF2024_EVT.csv`: Existing vegetation type (EVT) codes of the LANDFIRE versions up to 2016 and from 2020 onward, used by the visualization code.
- `layer_ranges.csv`: Valid value ranges and missing-data values used to validate generated layers.

The FEDS-MTBS fire perimeters and fire pixel tables (Chen et al., 2026; https://doi.org/10.5281/zenodo.20187963) go in `inputData/Full_FEDS` (one GeoPackage per fire, `<Event_ID>.gpkg`, in year subfolders) and `inputData/firepix` (one table per year, `Firepix_<year>.csv`). They are too large to store in this repository, so users must download them and place them there themselves.

### Source Code

All source code for data acquisition, dataset loading, and model runs can be found in the `src` directory. The pipeline that generates PyroStack is in `main.py`, which writes each fire's data cube to `output/cubes/<Event_ID>`. With `download=False`, as used for version 1.1, it reads the covariates from local stores built with the code in `local_processing` (set their paths in `src/local_store`). With `download=True`, the default of `process_single_fire` and `process_multiple_fires`, it downloads them from the original services, as for version 1.0. The subdirectories are:
- `era5`: Retrieves low resolution climate data from ERA5-Land, through the Copernicus Climate Data Store API or from a local store (see `era5.py`).
- `landfire`: Downloads vegetation, fuel model, and topography data from the LANDFIRE API (version 1.0).
- `local_store`: Reads ERA5-Land, high resolution climate, and LANDFIRE data from the local stores.
- `ml`: Loads the PyroStack dataset (see `data.py`), and trains and evaluates a basic Vision Transformer model for one-step-ahead prediction.
- `pyregence`: Downloads fuel structure and high resolution climate data from the CloudFire Inc. Worldgen server (version 1.0).
- `pyretechnics`: Runs the Pyretechnics physical fire behavior/spread model on a PyroStack fire (see `run_pyretechnics.py`).
- `trim_filter`: Trims each fire to its period of active spread and selects the fires that pass the quality checks (see `main.py`).
- `util`: Utility functions used across the code. Notably, `feds_util.py` rasterizes the FEDS-MTBS observations into the fire spread layers, and the `vis_util` subdirectory holds the visualization code.

### Local Processing

The `local_processing` directory holds the code that builds the local stores read with `download=False`. The stores are not included in this repository: users must download the necessary source data and build the stores themselves. The stores can be kept anywhere; their paths are set in `src/local_store`. The subdirectories are:
- `era5`: Copies hourly ERA5-Land data from ECMWF's cloud-optimized Zarr archive into one Zarr store per region (`python local_processing/era5/era5land_arco_to_zarr.py --region conus --out <path>`, then `--region alaska`). The script downloads the data itself; it needs a Copernicus Climate Data Store API key (in `~/.cdsapirc` or `CDSAPI_KEY`) and the `aiohttp` package. Set the two store paths in `STORES` in `src/local_store/era5.py`.
- `high_res_climate`: Builds the high resolution climate store (RTMA/URMA wind and NFDRS4 fuel moisture). Its download step fetches most sources itself, using a Google Earth Engine service account and a NASA Earthdata token (see each module in `fmpipe/sources`). The LANDFIRE EVT archives and the NCEI NAM files (used only to fill gaps in CONUS before 19 March 2013) must be downloaded beforehand. Set the paths in `configs/hpc.yaml` and follow the steps in its README, then set `STORE` in `src/local_store/high_res_climate.py` to the store folder (`paths.store`).
- `landfire`: Extracts each fire's layers from the full-extent LANDFIRE archives. Download the archives from https://www.landfire.gov into one folder and keep LANDFIRE's file names, which the scripts use to find each version, layer and region (e.g. `LF2024_FBFM40_CONUS.zip`, `US_120_EVT_2010.zip`, `LF2020_Elev_AK.zip`). The fuel and vegetation layers are needed for each LANDFIRE version from 2010 to 2024, the topography layers for LF2020 only, and roads from `LF2023_Roads_CONUS.zip`; the LF2010 rasters must first be converted to GeoTIFF with `convert_to_zipped_tif.py`, keeping their file names. Set the folders, version and region at the top of `process_lf_version.sh` and run it once per version and region; it writes one ZIP per version, region and layer (e.g. `LF2024_CONUS_FBFM40.zip`). Set `STORE` in `src/local_store/landfire.py` to its output folder. See its README.
