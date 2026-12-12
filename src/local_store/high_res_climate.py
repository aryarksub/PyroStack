import os
import numpy as np
import pandas as pd
from rasterio.crs import CRS
from rasterio.warp import transform
import rasterio
import xarray as xr
from rasterio.transform import from_origin

import util.processing_util as proc_util
import util.general_util as gen_util
from util.validation_util import GLOBAL_NULL_VALUE

SCHEMA = {
    'fm1' : 'm1',
    'fm10' : 'm10',
    'fm100' : 'm100',
    'herb' : 'lh',
    'woody' : 'lw',
    'fm1_simard' : 'm1_simard',
    'fm10_simard' : 'm10_simard',
    'fm100_simard' : 'm100_simard',
    'herb_gsi1' : 'lh_gsi1',
    'woody_gsi1' : 'lw_gsi1'
}

STORE = "path/to/high_res_climate/store" # path to local high_res_climate store built by local_processing/high_res_climate
PRELIM = "/dfs10/jranders_lab2/projects/FuelMoisture/data/store/experiments/prelim_events" #TODO: remove prelim later

ROOTS = {"t2m": "met", "d2m": "met", "wspd": "met", "wdir": "met", "ghi": "met",
         "precip": "precip", "fm1": "fm", "fm10": "fm", "fm100": "fm",
         "herb": "live", "woody": "live", "gsi": "live",
         "fm1_simard": "fm_simard_lag", "fm10_simard": "fm_simard_lag", "fm100_simard": "fm_simard_lag",
         "herb_gsi1": "live_gsi1", "woody_gsi1": "live_gsi1"}

GRIDS = {
    "conus": ("+proj=lcc +lon_0=265 +lat_0=25 +lat_1=25 +lat_2=25 +R=6371229",
              20.191999, 238.445999, 2539.703),
    "ak": ("+proj=stere +lat_ts=60 +lat_0=90 +lon_0=210 +k_0=1 +x_0=0 +y_0=0 +R=6371229",
           40.530101, 181.429, 2976.563),
}

MPS_TO_MPH = 1 / 0.44704

def rtma_xy(region, rows, cols):
    """
    Convert row/col indices on RTMA grid to projected x and y in RTMA CRS
    """
    proj, lat0, lon0, dx = GRIDS[region]
    x0_arr, y0_arr = transform(CRS.from_epsg(4326), CRS.from_string(proj), [lon0], [lat0])
    x0, y0 = x0_arr[0], y0_arr[0]
    return x0 + np.asarray(cols) * dx, y0 + np.asarray(rows) * dx

def source_window(region, bounds, res, crs):
    """
    Convert the output bounds (EPSG:5070 or EPGS:3338) to row/col slices of RTMA's projected grid with a 1-cell buffer
    """
    # Convert EPSG:5070 or EPSG:3338 bounds to grid
    xmin, ymin, xmax, ymax = bounds
    xs = np.arange(xmin, xmax + res / 2, res)
    ys = np.arange(ymin, ymax + res / 2, res)
    X, Y = np.meshgrid(xs, ys)

    # Reproject grid to RTMA's projected coordinate system
    src_crs = CRS.from_string(crs)
    dst_crs = CRS.from_string(GRIDS[region][0])
    sx, sy = transform(src_crs, dst_crs, X.flatten(), Y.flatten())
    sx = np.array(sx).reshape(X.shape)
    sy = np.array(sy).reshape(Y.shape)

    # Convert projected coordinates to RTMA grid indices
    proj, lat0, lon0, dx = GRIDS[region]
    x0_arr, y0_arr = transform(CRS.from_epsg(4326), dst_crs, [lon0], [lat0])
    x0, y0 = x0_arr[0], y0_arr[0]
    c, r = (sx - x0) / dx, (sy - y0) / dx

    # Return bounding grid indices with 1-cell buffer
    return (slice(int(np.floor(r.min())) - 1, int(np.ceil(r.max())) + 1),
            slice(int(np.floor(c.min())) - 1, int(np.ceil(c.max())) + 1))

def open_cube(store, region, var, start, end, rows, cols):
    """
    Opens variable as (time, y, x) for every UTC hour start...end (inclusive) on the provided rows and columns
    """

    var_shortname = var.split('_')[0]
    root = ROOTS[var]
    
    base = os.path.join(PRELIM if root in ("fm", "fm_simard_lag", "live", "live_gsi1") else store, root, "best" if root in ("fm", "fm_simard_lag", "precip") else "", region) # TODO: remove prelim later
    hours = pd.date_range(start, end, freq="h")

    parts = []
    for year in range(hours[0].year, hours[-1].year + 1):
        ds = xr.open_zarr(os.path.join(base, f"{year}.zarr"), consolidated=False)
        parts.append(ds[var_shortname].sel(y=rows, x=cols))
    
    tdim = "date_lst" if root in ("live", "live_gsi1") else "time"
    da = xr.concat(parts, tdim)
    if root in ("live", "live_gsi1"):
        da = daily_to_hourly(da, store, region, hours) # Repeat daily fields (herb, woody) over hours
    else:
        da = da.reindex(time=hours)
    
    da = da.load().astype("float32")
    x, y = rtma_xy(region, da.y.values, da.x.values)
    return da.assign_coords(proj_x=("x", x), proj_y=("y", y))

def daily_to_hourly(da, store, region, hours):
    """
    Convert variables stored daily to hourly coordinates using local time as daily cut-off
    """
    off = xr.open_zarr(os.path.join(store, "static", f"{region}.zarr"), consolidated=False)
    off = off.lst_offset.sel(y=da.y, x=da.x).values
    local = hours.values[:, None, None] + (off * 3600).astype("timedelta64[s]")
    days = local.astype("datetime64[D]")
    idx = (days - da.date_lst.values[0].astype("datetime64[D]")).astype(int)
    ok = (idx >= 0) & (idx < da.sizes["date_lst"])
    vals = np.take_along_axis(da.values, np.clip(idx, 0, da.sizes["date_lst"] - 1), axis=0)
    vals = np.where(ok, vals, np.nan)
    return xr.DataArray(vals, dims=("time", "y", "x"),
                        coords={"time": hours, "y": da.y, "x": da.x})

def output_grid(bounds, res):
    """
    Retrieve cell-center x (west->east) and y (north->south) of the output grid.
    """
    xmin, ymin, xmax, ymax = bounds
    return (np.arange(xmin + res / 2, xmax, res), np.arange(ymax - res / 2, ymin, -res))

def bilinear_weights(da, region, bounds, res, crs):
    """
    Retrieve neighbor indices and bilinear weights mapping the RTMA grid cells onto the output grid.
    """
    # Reproject output grid centerpoints to RTMA's projected coordinates
    ox, oy = output_grid(bounds, res)
    X, Y = np.meshgrid(ox, oy)
    src_crs = CRS.from_string(crs)
    dst_crs = CRS.from_string(GRIDS[region][0])
    sx, sy = transform(src_crs, dst_crs, X.flatten(), Y.flatten())
    sx = np.array(sx).reshape(X.shape)
    sy = np.array(sy).reshape(Y.shape)
    
    # Convert output grid centerpoints to fractional rows and columns
    px, py = da.proj_x.values, da.proj_y.values
    fc = (sx - px[0]) / (px[1] - px[0])
    fr = (sy - py[0]) / (py[1] - py[0])

    # Compute bilinear weights
    c0, r0 = np.floor(fc).astype(int), np.floor(fr).astype(int)
    tc, tr = fc - c0, fr - r0
    inside = (c0 >= 0) & (c0 < len(px) - 1) & (r0 >= 0) & (r0 < len(py) - 1)
    c0, r0 = np.clip(c0, 0, len(px) - 2), np.clip(r0, 0, len(py) - 2)
    nbrs = [(r0, c0, (1 - tr) * (1 - tc)), (r0, c0 + 1, (1 - tr) * tc),
            (r0 + 1, c0, tr * (1 - tc)), (r0 + 1, c0 + 1, tr * tc)]
    return nbrs, inside

def regrid(values, weights):
    """
    Use bilinear weights to regrid values on RTMA grid to output grid.
    """
    nbrs, inside = weights
    num = 0.0
    den = 0.0
    for r, c, w in nbrs:
        v = values[:, r, c]
        ok = ~np.isnan(v)
        num = num + np.where(ok, v, 0) * w
        den = den + ok * w
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[:, ~inside] = np.nan
    return out.astype("float32")

def grid_north_angle(region, bounds, res, crs):
    """
    Retrieve the angle (radians, clockwise) from output-grid north to true north at each output cell
    """
    # Project output grid cells to geographic coordinates
    ox, oy = output_grid(bounds, res)
    X, Y = np.meshgrid(ox, oy)
    src_crs = CRS.from_string(crs)
    nad83_crs = CRS.from_epsg(4269)
    lon, lat = transform(src_crs, nad83_crs, X.flatten(), Y.flatten())

    # Define a point 0.01 deg north of each grid cell, and reproject to output crs
    lat_plus = np.array(lat) + 0.01
    X2, Y2 = transform(nad83_crs, src_crs, lon, lat_plus)

    # Take the bearing
    X2 = np.array(X2).reshape(X.shape)
    Y2 = np.array(Y2).reshape(Y.shape)
    return np.arctan2(X2 - X, Y2 - Y)

def wind_to_grid(wspd, wdir, weights, alpha):
    """
    Convert stored wind (speed m/s, direction earth-relative) on the RTMA grid to (speed mph, direction grid-relatives) on the output grid.
    """
    # RTMA: degrees clockwise from true North
    th = np.deg2rad(wdir)

    # Convert to vector components (earth-relative)
    u, v = -wspd * np.sin(th), -wspd * np.cos(th) 

    # Bilinear interpolation of vector components to output grid
    u, v = regrid(u, weights), regrid(v, weights)

    # Correct vectors from earth-relative to grid-relative
    ug = u * np.cos(alpha) + v * np.sin(alpha)
    vg = -u * np.sin(alpha) + v * np.cos(alpha)

    # Re-derive speed (mph) and direction (grid-relative) from wind vectors
    speed = np.hypot(ug, vg) * MPS_TO_MPH
    direction = np.rad2deg(np.arctan2(-ug, -vg)) % 360
    return speed.astype("float32"), direction.astype("float32")

def write_tif(path, data, region, bounds, res, crs):
    """
    (band, row, col) float32 array -> uncompressed GeoTIFF, NaN as nodata.
    """
    xmin, ymin, xmax, ymax = bounds
    data = np.nan_to_num(data, nan=GLOBAL_NULL_VALUE)
    with rasterio.open(path, "w", driver="GTiff", dtype="float32", nodata=GLOBAL_NULL_VALUE,
                       count=data.shape[0], height=data.shape[1], width=data.shape[2],
                       crs=crs,
                       transform=from_origin(xmin, ymax, res, res)) as dst:
        dst.write(data)

def driver_local_high_res_climate(fid, var_high_res, df_t, bounds, res=600, plot_types=[]):
    '''
    Driver function for retrieving, resampling, and plotting local high res climate data.

    Args:
        fid (str): Fire event ID
        var_high_res (list): variables to retrieve, from these options: ['fm1', 'fm10', 'fm100', 'herb', 'woody', 'wind']
        df_t (DataFrame): Series of fire start and end times, with a 1-day buffer.
        bounds (list): bounds in projected coordinates: xmin, ymin, xmax, ymax
        res (int, optional): resolution of output grid. Defaults to 600
        plot_types (list, optional): List of types of data plots should be created for. Available types of data are listed
         in gen_util.var_types. Defaults to [].
    '''
    
    padded_bounds = proc_util.pad_bounds_to_resolution_multiple(bounds)

    crs_projected = proc_util.get_crs_projected(fid)
    region = 'ak' if fid.startswith('AK') else 'conus'

    start_of_first_day = df_t.min().normalize()
    end_of_last_day = df_t.max().normalize() + pd.Timedelta(hours=23)

    if region == 'ak' and start_of_first_day.year < 2013:
        # High res climate is not available in 2012 for AK
        return

    rows, cols = source_window(region, padded_bounds, res, crs_projected)
    cube = lambda v: open_cube(STORE, region, v, start_of_first_day, end_of_last_day, rows, cols)
    weights = None
    for var in var_high_res:
        if var == "wind":
            spd, wdir = cube("wspd"), cube("wdir")
            weights = weights or bilinear_weights(spd, region, padded_bounds, res, crs_projected)
            alpha = grid_north_angle(region, padded_bounds, res, crs_projected)
            mph, deg = wind_to_grid(spd.values, wdir.values, weights, alpha)

            output_path = gen_util.get_temp_data_video_filename(
                fid, 'ws', dir_type=gen_util.dir_data,
                data_source=gen_util.subdir_pyr, var_type=gen_util.subdir_type_resample
            )
            write_tif(output_path, mph, region, padded_bounds, res, crs_projected)
            
            output_path = gen_util.get_temp_data_video_filename(
                fid, 'wd', dir_type=gen_util.dir_data,
                data_source=gen_util.subdir_pyr, var_type=gen_util.subdir_type_resample
            )
            write_tif(output_path, deg, region, padded_bounds, res, crs_projected)
        else:
            da = cube(var)
            weights = weights or bilinear_weights(da, region, padded_bounds, res, crs_projected)
            
            output_path = gen_util.get_temp_data_video_filename(
                fid, SCHEMA[var], dir_type=gen_util.dir_data,
                data_source=gen_util.subdir_pyr, var_type=gen_util.subdir_type_resample
            )
            write_tif(output_path, regrid(da.values, weights), region, padded_bounds, res, crs_projected)
    
    data_vars = gen_util.get_tif_vars_in_dir(
        os.path.join(gen_util.dir_temp, gen_util.dir_data, fid, gen_util.subdir_pyr, gen_util.subdir_type_original)
    )
 
    for var in data_vars:
        # Get data/plot file names
        pyr_var_fnames = [
            gen_util.get_temp_data_video_filename(
                fid, var, dir_type=gen_util.dir_data,
                data_source=gen_util.subdir_pyr, var_type=vtype
            )
            for vtype in gen_util.var_types
        ]
        pyr_plot_fnames = [
            gen_util.get_temp_data_video_filename(
                fid, var, dir_type=gen_util.dir_videos,
                data_source=gen_util.subdir_pyr, var_type=vtype
            )
            for vtype in gen_util.var_types
        ]

        # Plot the specified types of data (original/converted/resampled)
        for plot_type in set(plot_types):
            if plot_type in gen_util.var_types:
                index = gen_util.var_types.index(plot_type)
                gen_util.create_animation_plot_from_tif(
                    in_tif=pyr_var_fnames[index],
                    out_file=pyr_plot_fnames[index],
                    start_time=df_t.min(),
                    mask=True,
                    ignore_small_neg=True
                )
