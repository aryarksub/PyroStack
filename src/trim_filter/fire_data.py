import os

import geopandas as gpd
import numpy as np
import pandas as pd

# MTBS columns kept for the comparison and the summaries
MTBS_COLUMNS = ['Event_ID', 'Ig_Date', 'Asmnt_Type', 'irwinID', 'BurnBndAc']


def load_firelist(paths):
    """
    Combine fire lists into a single DataFrame, keeping the first occurrence of each Event_ID.

    Args:
        paths (list): Paths to fire list CSV files. Missing files are skipped.

    Returns:
        DataFrame: Fire metadata indexed by Event_ID.
    """
    dfs = [pd.read_csv(p, index_col=0) for p in paths if os.path.exists(p)]
    firelist = pd.concat(dfs, ignore_index=True).drop_duplicates(subset='Event_ID', keep='first')
    return firelist.set_index('Event_ID')


def load_mtbs(path):
    """
    Load the MTBS burned area boundaries: one final perimeter and ignition date (Ig_Date, a calendar date) per fire.
    Invalid geometries are repaired.

    Args:
        path (str): Path to the MTBS file (any vector format GDAL reads; the provided file is a GeoPackage named
         .geojson).

    Returns:
        GeoDataFrame: MTBS perimeters (in the file's CRS) indexed by Event_ID.
    """
    mtbs = gpd.read_file(path)[MTBS_COLUMNS + ['geometry']]
    mtbs = mtbs.drop_duplicates(subset='Event_ID', keep='first').set_index('Event_ID')
    mtbs['geometry'] = mtbs.geometry.make_valid()
    mtbs['Ig_Date'] = pd.to_datetime(mtbs['Ig_Date']).dt.normalize()
    return mtbs


def load_fire_spread_times(path):
    """
    Load the FEDS fire spread start/end of each fire (fst_st, fst_ed: the FEDS record with spurious early detections
    and a no-growth tail removed), in local solar time on the FEDS 12-hour grid.

    Args:
        path (str): Path to the fire spread CSV.

    Returns:
        DataFrame: fst_st and fst_ed indexed by Event_ID.
    """
    fst = pd.read_csv(path, index_col=0).drop_duplicates(subset='Event_ID', keep='first').set_index('Event_ID')
    return pd.DataFrame({
        'fst_st': pd.to_datetime(fst['fst_st'], format='mixed'),
        'fst_ed': pd.to_datetime(fst['fst_ed'], format='mixed'),
    })


def estimate_ignition(ig_date, fst_st):
    """
    Estimate each fire's ignition time in local solar time. MTBS gives the ignition day (Ig_Date, no time of day) and
    stays authoritative for the day; the FEDS spread start (fst_st, at 00:00 or 12:00) gives the time of day when it
    falls on that day. Otherwise the ignition is the start of the MTBS ignition day.

    Args:
        ig_date (pandas.Series): MTBS ignition dates.
        fst_st (pandas.Series): FEDS spread start times (same index).

    Returns:
        tuple: (ignition times as a Series, Series naming the source: 'mtbs_date_feds_time', 'mtbs_date' or missing)
    """
    day = pd.to_datetime(ig_date).dt.normalize()
    fst_st = pd.to_datetime(fst_st)
    same_day = fst_st.notna() & day.notna() & (fst_st.dt.normalize() == day)
    ignition = day.where(~same_day, fst_st)
    source = pd.Series(np.where(same_day, 'mtbs_date_feds_time', np.where(day.notna(), 'mtbs_date', None)),
                       index=day.index, dtype='object')
    return ignition, source


def index_gpkgs(feds_dir):
    """
    Map each fire event ID to its GeoPackage path (FEDS files are stored under per-year folders).

    Args:
        feds_dir (str): Top-level FEDS directory.

    Returns:
        dict: Dictionary mapping fire event IDs to GeoPackage paths.
    """
    paths = {}
    for root, _, files in os.walk(feds_dir):
        for f in files:
            if f.endswith('.gpkg'):
                paths[f[:-len('.gpkg')]] = os.path.join(root, f)
    return paths


def lst_to_utc_delta(fire_row):
    """
    Get the LST -> UTC conversion used in main.process_single_fire, so GeoPackage/MTBS times line up with
    fire_times.csv.

    Args:
        fire_row (pandas.Series): Fire list row with lon0/lon1 columns.

    Returns:
        pandas.Timedelta: Time delta to add to local solar times to obtain UTC times.
    """
    center_lon = round((fire_row['lon0'] + fire_row['lon1']) / 2, 2)
    return pd.to_timedelta(1, unit='hours') - pd.to_timedelta(round(center_lon / 15), unit='hours')


def read_feds_times(cube_dir):
    """
    Get the UTC times of the cube's fire observations (band i of each fire_spread TIF is the i-th feds=True row).

    Args:
        cube_dir (str): Path to a fire's output cube directory.

    Returns:
        pandas.Series: Times of FEDS observations.
    """
    ft = pd.read_csv(os.path.join(cube_dir, 'fire_times.csv'))
    feds_flag = ft['feds'].astype(str).str.strip().str.lower().eq('true')
    return pd.to_datetime(ft.loc[feds_flag, 'time']).reset_index(drop=True)


def feds_time_summary(feds_times):
    """
    Summarize FEDS observation times.

    Args:
        feds_times (pandas.Series): Times of FEDS observations.

    Returns:
        dict: Number of observations and first/last observation times.
    """
    return {
        'n_feds_times': len(feds_times),
        'first_feds_time': feds_times.min() if len(feds_times) else pd.NaT,
        'last_feds_time': feds_times.max() if len(feds_times) else pd.NaT,
    }
