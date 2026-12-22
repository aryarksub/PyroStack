import os
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.errors
import rasterio.features
import rasterio.transform
import shapely

from trim_filter.fire_data import feds_time_summary, lst_to_utc_delta, read_feds_times

# rasterio.features.shapes warns that an in-memory array has no geotransform, but the given transform is still
# applied. Silenced for the whole module because warnings.catch_warnings is not thread-safe.
warnings.filterwarnings('ignore', category=rasterio.errors.NotGeoreferencedWarning)


def mask_to_polygons(mask, transform):
    """
    Get one polygon per connected group of burned pixels (polygons do not overlap, so their areas can be summed).

    Args:
        mask (np.ndarray): 2D boolean array of burned pixels.
        transform (Affine): Raster transform of the mask.

    Returns:
        np.ndarray: Array of shapely polygons.
    """
    shapes = rasterio.features.shapes(mask.astype('uint8'), mask=mask, transform=transform)
    return np.array([shapely.geometry.shape(geom) for geom, _ in shapes], dtype=object)


def intersection_area(mask, transform, geom):
    """
    Area of the intersection between the burned pixels of a mask and a polygon (in the mask's CRS units).

    Args:
        mask (np.ndarray): 2D boolean array of burned pixels.
        transform (Affine): Raster transform of the mask.
        geom (shapely geometry): Polygon in the mask's CRS.

    Returns:
        float: Intersection area.
    """
    if not mask.any() or geom.is_empty:
        return 0.0
    return float(shapely.area(shapely.intersection(mask_to_polygons(mask, transform), geom)).sum())


def last_valid_band(farea):
    """
    Get the index of the last band that is not entirely missing (the cumulative fire area at the last observation).

    Args:
        farea (np.ndarray): Fire area bands (band, row, col).

    Returns:
        int: 0-based band index, or None when every band is missing.
    """
    valid = [i for i in range(farea.shape[0]) if not np.all(np.isnan(farea[i]))]
    return valid[-1] if valid else None


def compare_with_mtbs(farea, transform, crs, mtbs_geom, mtbs_crs):
    """
    Compare the cube's final fire area (last valid fire_spread/farea band) with the MTBS final perimeter, using
    exact areas in the cube's CRS.

    Args:
        farea (np.ndarray): Fire area bands (band, row, col).
        transform (Affine): Raster transform of the cube.
        crs: CRS of the cube.
        mtbs_geom (shapely geometry): MTBS perimeter in mtbs_crs.
        mtbs_crs: CRS of the MTBS perimeter.

    Returns:
        tuple: (dict of comparison statistics, MTBS perimeter in the cube's CRS)
    """
    geom = gpd.GeoSeries([mtbs_geom], crs=mtbs_crs).to_crs(crs).make_valid().iloc[0]
    pixel_area = abs(transform.a * transform.e)
    band = last_valid_band(farea)
    mask = farea[band] > 0.5 if band is not None else np.zeros(farea.shape[1:], dtype=bool)
    cube_area = float(mask.sum()) * pixel_area
    mtbs_area = float(geom.area)
    inter = intersection_area(mask, transform, geom)
    union = cube_area + mtbs_area - inter
    extent = shapely.box(*rasterio.transform.array_bounds(farea.shape[1], farea.shape[2], transform))
    stats = {
        'final_band': band + 1 if band is not None else np.nan,
        'cube_final_area_km2': cube_area / 1e6,
        'mtbs_area_km2': mtbs_area / 1e6,
        'mtbs_intersection_km2': inter / 1e6,
        # Filter metric: IoU between the cube's final fire area and the MTBS final perimeter
        'mtbs_iou': inter / union if union > 0 else np.nan,
        # Share of the cube's final fire area inside the MTBS perimeter, and of the MTBS perimeter the cube covers
        'cube_in_mtbs_frac': inter / cube_area if cube_area > 0 else np.nan,
        'mtbs_in_cube_frac': inter / mtbs_area if mtbs_area > 0 else np.nan,
        # Share of the MTBS perimeter outside the cube's extent (the cube cannot cover it)
        # (rounded so floating-point noise around 0 reads as 0)
        'mtbs_outside_extent_frac': round(min(max(1 - float(geom.intersection(extent).area) / mtbs_area, 0.0), 1.0), 9)
        if mtbs_area > 0 else np.nan,
    }
    return stats, geom


def feds_raster_diagnostics(fid, farea, transform, crs, feds_times, gpkg_path, fire_row, mtbs_geom):
    """
    Per-timestep IoU between the cube's fire area and the FEDS GeoPackage perimeter it was rasterized from (the v1
    metric, which measures rasterization at 300 m), and the IoU between the final FEDS perimeter and MTBS.

    Args:
        fid (str): Fire event ID.
        farea (np.ndarray): Fire area bands (band, row, col).
        transform (Affine): Raster transform of the cube.
        crs: CRS of the cube.
        feds_times (pandas.Series): UTC times of the cube's FEDS observations.
        gpkg_path (str): Path to the fire's FEDS GeoPackage.
        fire_row (pandas.Series): Fire list row for the fire.
        mtbs_geom (shapely geometry): MTBS perimeter in the cube's CRS, or None.

    Returns:
        tuple: (per-timestep DataFrame, dict of per-fire diagnostics)
    """
    pixel_area = abs(transform.a * transform.e)

    # FEDS perimeters, reprojected to the cube CRS and keyed by UTC time
    gdf = gpd.read_file(gpkg_path, layer='perimeter')
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].to_crs(crs)
    gdf['t_utc'] = pd.to_datetime(gdf['t']) + lst_to_utc_delta(fire_row)
    gdf['geometry'] = gdf.geometry.make_valid()
    gdf = gdf.sort_values('t_utc')
    gt_by_time = dict(zip(gdf['t_utc'], gdf.geometry))

    rows = []
    for i in range(min(farea.shape[0], len(feds_times))):
        t = feds_times[i]
        rec = {'Event_ID': fid, 'band': i + 1, 'time_utc': t}
        gt = gt_by_time.get(t)
        band = farea[i]
        if gt is None:
            rec['status'] = 'no_perimeter_at_time'
        elif np.all(np.isnan(band)):
            rec['status'] = 'nan_band'
        else:
            mask = band > 0.5  # NaN compares False, so missing pixels count as unburned
            cube_area = float(mask.sum()) * pixel_area
            gt_area = float(gt.area)
            inter = intersection_area(mask, transform, gt) if gt_area > 0 else 0.0
            union = cube_area + gt_area - inter
            rec.update({
                'status': 'ok' if union > 0 else 'both_empty',
                'cube_area_km2': cube_area / 1e6,
                'perimeter_area_km2': gt_area / 1e6,
                'intersection_km2': inter / 1e6,
                'iou': inter / union if union > 0 else np.nan,
            })
        rows.append(rec)

    ts = pd.DataFrame(rows)
    ious = ts['iou'].dropna() if 'iou' in ts else pd.Series(dtype=float)
    area_ratio = (ts['cube_area_km2'] / ts['perimeter_area_km2']).replace([np.inf, -np.inf], np.nan) \
        if 'cube_area_km2' in ts else pd.Series(dtype=float)

    # Final FEDS perimeter vs MTBS, without rasterization
    feds_final = gdf.geometry.iloc[-1] if len(gdf) else None
    feds_mtbs_iou = np.nan
    if feds_final is not None and mtbs_geom is not None:
        union = float(feds_final.union(mtbs_geom).area)
        feds_mtbs_iou = float(feds_final.intersection(mtbs_geom).area) / union if union > 0 else np.nan

    diagnostics = {
        'n_perimeters': len(gdf),
        'n_timesteps_used': len(ious),
        'n_timesteps_unmatched': int((ts['status'] == 'no_perimeter_at_time').sum()) if len(ts) else 0,
        'mean_raster_iou': ious.mean() if len(ious) else np.nan,
        'median_raster_iou': ious.median() if len(ious) else np.nan,
        'min_raster_iou': ious.min() if len(ious) else np.nan,
        'final_raster_iou': ious.iloc[-1] if len(ious) else np.nan,
        'mean_area_ratio': area_ratio.mean(),
        'feds_final_area_km2': float(feds_final.area) / 1e6 if feds_final is not None else np.nan,
        'feds_mtbs_iou': feds_mtbs_iou,
    }
    return ts, diagnostics


def compute_fire_stats(fid, cube_dir, gpkg_path, fire_row, mtbs_geom, mtbs_crs):
    '''
    Compute a fire's comparison with MTBS (final fire area vs. MTBS final perimeter) and, when its FEDS GeoPackage
    is available, the FEDS rasterization diagnostics.

    Args:
        fid (str): Fire event ID.
        cube_dir (str): Path to the fire's output cube directory.
        gpkg_path (str): Path to the fire's FEDS GeoPackage, or None.
        fire_row (pandas.Series): Fire list row for the fire.
        mtbs_geom (shapely geometry): MTBS perimeter, or None when the fire has none.
        mtbs_crs: CRS of the MTBS perimeter.

    Returns:
        tuple: (per-timestep DataFrame, per-fire summary dict)
    '''
    feds_times = read_feds_times(cube_dir)
    with rasterio.open(os.path.join(cube_dir, 'fire_spread', 'farea.tif')) as src:
        farea = src.read().astype('float32')
        transform, crs = src.transform, src.crs

    summary = {'Event_ID': fid, 'n_bands': farea.shape[0], **feds_time_summary(feds_times)}
    notes = []
    if farea.shape[0] != len(feds_times):
        notes.append(f'band count ({farea.shape[0]}) != feds rows ({len(feds_times)})')

    mtbs_cube_crs = None
    if mtbs_geom is None:
        summary['status'] = 'no_mtbs_perimeter'
    else:
        stats, mtbs_cube_crs = compare_with_mtbs(farea, transform, crs, mtbs_geom, mtbs_crs)
        summary.update(stats)
        summary['status'] = 'ok' if np.isfinite(stats['mtbs_iou']) else 'no_fire_area'

    ts = pd.DataFrame()
    if gpkg_path is None:
        notes.append('no FEDS GeoPackage: rasterization diagnostics skipped')
    else:
        ts, diagnostics = feds_raster_diagnostics(fid, farea, transform, crs, feds_times, gpkg_path, fire_row, mtbs_cube_crs)
        summary.update(diagnostics)

    summary['error'] = '; '.join(notes)
    return ts, summary
