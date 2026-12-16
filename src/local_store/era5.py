import numpy as np
import pandas as pd
import xarray as xr

from util.validation_util import GLOBAL_NULL_VALUE

STORES = {
    "conus": "path/to/era5land/conus/zarr", # path to downloaded zarr store of ERA5-Land built by local_processing/era5/era5land_arco_to_zarr.py
    "ak": "path/to/era5land/alaska/zarr",
}

SCHEMA = {
    "surface_pressure": "sp", "total_precipitation": "tp",
    "2m_temperature": "t2m", "2m_dewpoint_temperature": "d2m",
    "sp": "sp", "tp": "tp", "t2m": "t2m", "d2m": "d2m",
}

LAT_ATTRS = {"units": "degrees_north", "standard_name": "latitude", "long_name": "latitude",
             "stored_direction": "decreasing"}
LON_ATTRS = {"units": "degrees_east", "standard_name": "longitude", "long_name": "longitude"}


def read_local_ERA5(fid, df_t, bnds, varERA5=['2m_temperature'], fnmERA5='./ERA5.nc'):
    """
    Read ERA5 layers from local Zarr storage: hourly on native ERA5-Land grid. The final data will be stored in NetCDF format at the
    file specified by fnmERA5.

    Args:
        fid (str): Fire event ID ('AK...' reads the Alaska store).
        df_t (Series): Fire start and end times, with a 1-day buffer.
        bnds (list): [min lon (west), min lat (south), max lon (east), max lat (north)], degrees.
        varERA5 (list, optional): ERA5 layers to read (long or short names).
        fnmERA5 (str, optional): Output NetCDF path.
    """
    region = 'ak' if fid.startswith('AK') else 'conus'
    start_time = df_t.min().normalize()
    end_time = df_t.max().normalize() + pd.Timedelta(hours=23)
    lon0, lat0, lon1, lat1 = bnds

    try:
        var_names = list(dict.fromkeys(SCHEMA[v] for v in varERA5))
    except KeyError as e:
        raise ValueError(f"Unrecognized variable: {e.args[0]!r}") from None

    ds = xr.open_zarr(STORES[region], chunks=None)
    if region == 'ak':
        lon0, lon1 = (x + 360 if x < 0 else x for x in (lon0, lon1))

    half_cell = 0.05 + 1e-6
    cube = ds[var_names].sel(
        time=slice(start_time, end_time),
        latitude=slice(lat0 - half_cell, lat1 + half_cell),
        longitude=slice(lon0 - half_cell, lon1 + half_cell),
    ).load()
    if 0 in cube.sizes.values():
        raise ValueError(f"empty selection {dict(cube.sizes)}; check bounds/times against the store")

    lon = cube.longitude.values
    if (lon <= 180).all() or (lon > 180).all():
        lon = np.round((lon + 180) % 360 - 180, 1)

    cube = cube.isel(latitude=slice(None, None, -1))

    out = xr.Dataset(coords={
        'valid_time': cube.time.values,
        'latitude': ('latitude', cube.latitude.values, LAT_ATTRS),
        'longitude': ('longitude', lon, LON_ATTRS),
    })
    for v in var_names:
        data = np.nan_to_num(cube[v].values, nan=GLOBAL_NULL_VALUE)
        out[v] = (('valid_time', 'latitude', 'longitude'), data)

    out.to_netcdf(fnmERA5)

