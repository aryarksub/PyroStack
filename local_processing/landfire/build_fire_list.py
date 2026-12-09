import sys
from pathlib import Path

import os
import argparse
import numpy as np
import pandas as pd
import geopandas as gpd

src_path = str(Path(__file__).parents[2] / "src")
if src_path not in sys.path:
    sys.path.append(src_path)

from local_store.landfire import get_datetime_cutoffs_for_LF_version, get_fires_for_LF_versions
from util.processing_util import pad_bounds_to_resolution_multiple
from util.feds_util import dir_feds25

def get_bounds_for_fires(args, df_fires):
    # generate a list of geopackage paths
    years = df_fires['Year'].unique()

    gpkgs = []
    for y in years:
        year_path = os.path.join(dir_feds25, str(y))
        gpkgs.extend(os.listdir(year_path))

    # retrieve the reprojected, padded bounds for each fire
    bounds = []
    for i, row in df_fires.iterrows():
        year = row['Year']
        fid = row['Event_ID']

        #Retrieve gpkg path
        matches = [m for m in gpkgs if fid in m]
    
        if len(matches) == 0:
            raise RuntimeError(f"No FID match for {fid} in {dir_feds25}")
        elif len(matches) > 1:
            raise RuntimeError(f"Multiple FID matches for {fid} in {dir_fed25}")
        
        gpkg_path = os.path.join(dir_feds25, str(year), matches[0])

        #Reproject fire to projected coordinates and get total bounds
        gdf_fperim_rd = gpd.read_file(gpkg_path, layer='perimeter')

        crs_projected = 'EPSG:3338' if fid.startswith('AK') else 'EPSG:5070'
        gdf_fperim_projected = gdf_fperim_rd.to_crs(crs_projected) 
        bounds_projected = gdf_fperim_projected.total_bounds

        padded_bounds_projected = pad_bounds_to_resolution_multiple(bounds_projected)

        bounds.append(padded_bounds_projected)

    df_fires[['minx', 'miny', 'maxx', 'maxy']] = pd.DataFrame(bounds, index=df_fires.index)

    return df_fires.drop(columns='Year')

def main():
    parser = argparse.ArgumentParser(
        description="Retrieve tifs for a provided LF version and variable.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '--landfire-version',
        dest='version',
        required=True,
        nargs='+',
        type=int,
        help='LF Version(s) to retrieve (e.g., --landfire-version 2016 2020)'
    )
    parser.add_argument(
        '--output',
        required=True,
        help='Path to save the csv containing FIDs, bounds, and LF versions.'
    )
    parser.add_argument(
        '--region',
        required=False,
        default="CONUS",
        help='CONUS, AK, or BOTH.'
    )
    parser.add_argument(
        '--subset',
        required=False,
        default=None,
        help='Substring unique to the subset of Fire IDs that you seek to extract (e.g., `CA` to only retrieve California fires)'
    )

    args = parser.parse_args()
    
    df = get_fires_for_LF_versions(args.version, args.region, args.subset)
    df_bounds = get_bounds_for_fires(args, df)
    df_bounds.to_csv(args.output, index=False)

if __name__ == "__main__":
    main()
