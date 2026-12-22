import os
from datetime import datetime
import pandas as pd
import zipfile
import shutil

from util.feds_util import feds_firelist
import util.general_util as gen_util

STORE = "path/to/local/landfire/tifs" # path to pre-processed landfire tifs built by local_processing/landfire/extract_tifs.py

#define the earliest possible date for a LF version to be the optimal version
LF_cutoffs = [
    (datetime(2011, 1, 1), 2010),
    (datetime(2013, 1, 1), 2012),
    (datetime(2015, 1, 1), 2014),
    (datetime(2017, 1, 1), 2016),
    (datetime(2021, 1, 1), 2020),
    (datetime(2022, 10, 1), 2022),
    (datetime(2023, 10, 1), 2023),
    (datetime(2024, 10, 1), 2024),
]

def get_datetime_cutoffs_for_LF_version(LFv):
    lower = None
    upper = datetime(2025, 1, 1)

    # seek the lower and upper bound for the date range of a given LF version
    for cutoff, v in LF_cutoffs:
        if LFv < v:
            upper = cutoff
            break
        else:
            lower = cutoff

    if lower is None:
        raise ValueError("LANDFIRE Version is too early. Must be 2010 or later")
    
    return lower, upper

def get_LF_version_for_start_date(tst):
    LFv = 2024

    for cutoff, v in LF_cutoffs:
        if tst >= cutoff:
            LFv = v
        else:
            break

    return LFv

def get_fires_for_LF_versions(LF_versions, region='CONUS', subset=None):
    # open full PyroStack firelist
    df = pd.read_csv(feds_firelist)
    df['tst'] = pd.to_datetime(df['tst'])

    # filter to only include fires such that the provided LF version is the most recent LF version
    dfs_by_version = []
    for LFv in LF_versions:
        lower_cutoff, upper_cutoff = get_datetime_cutoffs_for_LF_version(LFv)
        df_sub = df[(df['tst'] >= lower_cutoff) & (df['tst'] < upper_cutoff)].reset_index(drop=True)
        dfs_by_version.append(df_sub)

    df_all_versions = pd.concat(
        [df.assign(LF_version=label) for df, label in zip(dfs_by_version, LF_versions)], 
        ignore_index=True
    )

    # filter by region of US
    if region == 'CONUS':
        df_all_versions = df_all_versions[~df_all_versions['Event_ID'].str.contains('AK')]
    elif region == 'AK':
        df_all_versions = df_all_versions[df_all_versions['Event_ID'].str.contains('AK')]
    elif region == 'BOTH':
        pass
    else:
        raise ValueError(f"Region {region} is not supported. Must be CONUS, AK, or BOTH")

    # filter using unique FID substring
    if subset is None:
        return df_all_versions[['Year', 'Event_ID', 'LF_version']]
    else:
        df_subset = df_all_versions[df_all_versions['Event_ID'].str.contains(subset, regex=False)]
        if len(df_subset.index) == 0:
            raise ValueError("Provided FID subset does not match any fires from the specified LF version")
        return df_subset[['Year', 'Event_ID', 'LF_version']]

def read_local_landfire(fid, layers=['CC', 'CH', 'CBH', 'CBD', 'FBFM40', 'FBFM13', 'EVT', 'ASP', 'SLPD', 'ELEV']):
    """
    Read LANDFIRE tifs that were sliced from LANDFIRE full extent tifs and stored locally at the native LANDFIRE resolution
    and coordinate system (AK = EPSG:3338, CONUS = EPSG:5070).

    Args:
        fid: Fire event ID.
        layers (list, optional): List of LANDFIRE layers to retrieve.
    """

    # Get LANDFIRE version for fire event
    df = pd.read_csv(feds_firelist)
    matches = df.loc[df["Event_ID"] == fid, "tst"]

    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 row for Event_ID={fid!r}, found {len(matches)}.")

    tst = pd.to_datetime(matches.iloc[0])

    LFv = get_LF_version_for_start_date(tst)

    region = 'AK' if fid.startswith('AK') else 'CONUS'

    # Extract and write tif for each layer
    for var_name in layers:
        # possible var_names: [CC, CH, CBH, CBD, FBFM40, FBFM13, EVT, ASP, SLPD, ELEV, ROADS]

        zip_basename = f"LF{LFv}_{region}_{var_name.upper()}.zip"
        zip_path = os.path.join(STORE, zip_basename)
        target_filename = f"{fid}.tif"

        if 'AK_ROADS' in zip_basename:
            continue

        if not os.path.exists(zip_path):
            raise FileNotFoundError(f"The zip file does not exist at {zip_path}")

        output_path = gen_util.get_temp_data_video_filename(
            fid, var_name.lower(), dir_type=gen_util.dir_data,
            data_source=gen_util.subdir_lf, var_type=gen_util.subdir_type_original
        )

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            if target_filename not in zip_ref.namelist():
                raise KeyError(f"Fire {fid} has no tif inside the {zip_basename} archive.")
            
            dest_dir = os.path.dirname(output_path)
            if dest_dir:
                os.makedirs(dest_dir, exist_ok=True)
            
            with zip_ref.open(target_filename) as source_file:
                with open(output_path, 'wb') as target_file:
                    shutil.copyfileobj(source_file, target_file)
