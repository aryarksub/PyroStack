import os
import argparse
import zipfile
import pandas as pd
import numpy as np
import rasterio
from rasterio.windows import from_bounds, Window
import time
import tempfile
import shutil
import math
import numpy as np

ALBERS_PARAMS = {
    5070: {  # NAD83 / Conus Albers
        "lat_1": 29.5,
        "lat_2": 45.5,
        "lat_0": 23.0,
        "lon_0": -96.0,
        "x_0": 0.0,
        "y_0": 0.0,
    },
    3338: {  # NAD83 / Alaska Albers
        "lat_1": 55.0,
        "lat_2": 65.0,
        "lat_0": 50.0,
        "lon_0": -154.0,
        "x_0": 0.0,
        "y_0": 0.0,
    },
}

GRS80_A = 6378137.0
GRS80_INV_F = 298.257222101

def get_albers_apex(crs_or_epsg):
    if isinstance(crs_or_epsg, int):
        epsg = crs_or_epsg
    else:
        epsg = crs_or_epsg.to_epsg() if crs_or_epsg is not None else None

    if epsg not in ALBERS_PARAMS:
        raise ValueError(
            f"Expected EPSG:5070 or EPSG:3338, got {epsg!r} ({crs_or_epsg}). "
        )

    params = ALBERS_PARAMS[epsg]
    f = 1.0 / GRS80_INV_F
    e2 = 2.0 * f - f * f
    e = np.sqrt(e2)

    def m(phi):
        s = np.sin(phi)
        return np.cos(phi) / np.sqrt(1.0 - e2 * s * s)

    def q(phi):
        s = np.sin(phi)
        return (1.0 - e2) * (s / (1.0 - e2 * s * s) + np.arctanh(e * s) / e)

    phi_1 = np.radians(params["lat_1"])
    phi_2 = np.radians(params["lat_2"])
    phi_0 = np.radians(params["lat_0"])

    m1, m2 = m(phi_1), m(phi_2)
    q1, q2, q0 = q(phi_1), q(phi_2), q(phi_0)

    n = (m1 * m1 - m2 * m2) / (q2 - q1)
    c = m1 * m1 + n * q1
    rho_0 = (GRS80_A / n) * np.sqrt(c - n * q0)
    return float(rho_0), params["x_0"], params["y_0"]

def aspect_true_to_grid_array(arr, transform, apex, nodata, flat_value):
    rho_0, x_0, y_0 = apex
    in_dtype = arr.dtype

    out = arr.copy()

    valid = np.isfinite(arr) & (arr != nodata) & (arr != flat_value)

    if not np.any(valid):
        return out

    height, width = arr.shape[-2], arr.shape[-1]
    cols = np.arange(width, dtype=np.float64) + 0.5
    rows = np.arange(height, dtype=np.float64) + 0.5

    if transform.b == 0.0 and transform.d == 0.0:
        x = (transform.c + transform.a * cols)[None, :]
        y = (transform.f + transform.e * rows)[:, None]
    else:
        c_grid, r_grid = np.meshgrid(cols, rows)
        x = transform.c + transform.a * c_grid + transform.b * r_grid
        y = transform.f + transform.d * c_grid + transform.e * r_grid

    convergence_deg = np.degrees(np.arctan2(x - x_0, rho_0 - (y - y_0)))
    conv = np.broadcast_to(convergence_deg[None, :, :], arr.shape)

    corrected = (arr[valid].astype(np.float64) - conv[valid]) % 360.0

    corrected = (np.rint(corrected) % 360.0).astype(in_dtype)

    out[valid] = corrected
    return out

def get_zip_path_from_LF_version_and_variable(landfire_dir, LF_year, variable, region):
    SCHEMA = {
        "ROADS" : "Roads",
        "SLPD" : "SlpD",
        "ASP" : "Asp",
        "ELEV" : "Elev",
        "CH" : "CH",
        "CC" : "CC",
        "CBH" : "CBH",
        "CBD" : "CBD",
        "EVT" : "EVT",
        "FBFM40" : "FBFM40",
        "FBFM13" : "FBFM13",
    }

    var_name = SCHEMA[variable.upper()]

    # Handle roads and topography layers with fixed versions
    if var_name == 'Roads':
        if region == 'AK':
            return ValueError("No LANDFIRE roads product available in Alaska")
        else:
            return os.path.join(landfire_dir, "LF2023_Roads_CONUS.zip")
    elif var_name in ["Elev", "SlpD", "Asp"]:
        return os.path.join(landfire_dir, f"LF2020_{var_name}_{region}.zip")

    # Map version year to code (a unique identifier for each LF version filename)
    LF_version_year_to_code = {
        2010 : '_120_',
        2012 : '_130_',
        2014 : '_140_',
        2016 : '2016_',
        2020 : '_220_',
        2022 : '2022_',
        2023 : '2023_',
        2024 : '2024_'
    }

    try:
        LF_code = LF_version_year_to_code[LF_year]
    except:
        raise ValueError(f"Provided LF version {LF_year} is not valid")

    # Find zipfile with code and variable name
    zip_paths = os.listdir(landfire_dir)
    candidates = [z for z in zip_paths if '.zip' in z and LF_code in z and var_name in z and (region == 'AK') == ('AK' in z)]

    if len(candidates) == 1:
        zip_path = os.path.join(landfire_dir, candidates[0])
        return zip_path
    elif len(candidates) == 0:
        raise ValueError(f"Provided LF Version {LF_year} does not have variable {var_name} in {landfire_dir}")
    else:
        print(candidates)
        raise ValueError(f"Multiple valid zipfiles for {LF_year} and variable {var_name}")

def process_landfire_variable(landfire_dir, landfire_version, variable, csv_path, output_dir, bilinear=False, region='CONUS'):
    os.makedirs(output_dir, exist_ok=True)
    
    # Retrieve fire list corresponding to LF version
    df = pd.read_csv(csv_path)
    df = df[df['LF_version'] == landfire_version]
    is_ak = df['Event_ID'].str.startswith('AK', na=False)
    df = df[is_ak] if region == 'AK' else df[~is_ak]
    print(f"Processing {len(df)} fires...")
    
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Retrieve TIF corresponding to LF version and variable
        load_tif_start = time.perf_counter()
        zip_path = get_zip_path_from_LF_version_and_variable(landfire_dir, landfire_version, variable, region)
        print(f"Extracting tif into temporary directory...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            tif_files = [f for f in zip_ref.namelist() if f.endswith('.tif')]
            if not tif_files:
                raise ValueError(f"No .tif file found in {zip_path}.")
            tif_name = tif_files[0]

            zip_ref.extract(tif_name, tmp_dir)
            full_tif_path = os.path.join(tmp_dir, tif_name)
    
        # Load the entire TIF into memory
        print(f"Loading {tif_name} into memory...")
        with rasterio.open(full_tif_path) as src:
            data = src.read() 
            profile = src.profile
            transform = src.transform
            max_rows = data.shape[1]
            max_cols = data.shape[2]
        load_tif_stop = time.perf_counter()
        runtime_min = (load_tif_stop - load_tif_start)/60
        print(f"TIF loaded successfully. Runtime = {runtime_min:.2f} minutes")
    
        # Set up tif storage directory
        tif_save_path = os.path.join(tmp_dir, variable)
        os.mkdir(tif_save_path)

        aspect_apex = get_albers_apex(profile["crs"]) if variable == "ASP" else None

        # Iterate through the fires and slice the array
        if bilinear:
            print("Generating tifs with bilinear resampling...")
        else:
            print("Generating tifs with nearest-neighbor resampling...") 
        fires_start = time.perf_counter()
        for index, row in df.iterrows():
            fire_id = row['Event_ID']
            minx, miny, maxx, maxy = row['minx'], row['miny'], row['maxx'], row['maxy']

            window = from_bounds(minx, miny, maxx, maxy, transform)
            window = Window(window.col_off, window.row_off, int(round(window.width)), int(round(window.height)))
            
            h = int(window.height)
            w = int(window.width)
            
            if bilinear:
                # Compute bilinear weights based on window offset
                r_exact, c_exact = window.row_off, window.col_off
                r0, c0 = int(math.floor(r_exact)), int(math.floor(c_exact))
                
                dy = r_exact - r0
                dx = c_exact - c0
                
                w_tl = (1 - dx) * (1 - dy)  # Top-Left weight
                w_tr = dx * (1 - dy)        # Top-Right weight
                w_bl = (1 - dx) * dy        # Bottom-Left weight
                w_br = dx * dy              # Bottom-Right weight

                r1 = r0 + 1
                c1 = c0 + 1
                
                # Handle potential out-of-bounds errors
                if min(r0, c0) < 0 or (r1 + h) > max_rows or (c1 + w) > max_cols:
                    print(f"{fire_id} exceeded tif bounds. Skipping")
                    continue
                
                # Extract the four slices
                slice_tl = data[:, r0 : r0 + h, c0 : c0 + w]
                slice_tr = data[:, r0 : r0 + h, c1 : c1 + w]
                slice_bl = data[:, r1 : r1 + h, c0 : c0 + w]
                slice_br = data[:, r1 : r1 + h, c1 : c1 + w]
               
                # Mask out nodata (-9999) and renormalize weights over valid cells
                nodata = -9999
                not_usa = -1111
                w_tl_m = w_tl * ((slice_tl != nodata) & (slice_tl != not_usa))
                w_tr_m = w_tr * ((slice_tr != nodata) & (slice_tr != not_usa))
                w_bl_m = w_bl * ((slice_bl != nodata) & (slice_bl != not_usa))
                w_br_m = w_br * ((slice_br != nodata) & (slice_br != not_usa))

                total_w = w_tl_m + w_tr_m + w_bl_m + w_br_m
                weighted_sum = (
                    w_tl_m * slice_tl +
                    w_tr_m * slice_tr +
                    w_bl_m * slice_bl +
                    w_br_m * slice_br
                )

                # Apply weights
                sliced_data = np.divide(
                    weighted_sum,
                    total_w,
                    out=np.full(weighted_sum.shape, nodata, dtype=np.float64),
                    where=total_w > 0
                ).astype(data.dtype)
            else:
                # Mimic nearest neighbor resampling by snapping to the nearest gridcell
                r0 = round(window.row_off)
                c0 = round(window.col_off)
                
                # Handle potential out-of-bounds errors
                if min(r0, c0) < 0 or (r0 + h) > max_rows or (c0 + w) > max_cols:
                    print(f"{fire_id} exceeded tif bounds. Skipping")
                    continue
                
                # Slice the array directly from memory
                nodata = -9999
                not_usa = -1111
                sliced_data = data[:, r0 : r0 + h, c0 : c0 + w].copy()
                sliced_data[sliced_data == not_usa] = nodata

            # Update metadata
            new_transform = rasterio.windows.transform(window, transform)
            out_profile = profile.copy()
            out_profile.update({
                "height": sliced_data.shape[1],
                "width": sliced_data.shape[2],
                "transform": new_transform,
                # -9999 does not fit unsigned rasters (e.g., Alaska elevation is uint16); keep LANDFIRE's own value there
                "nodata": -9999 if np.can_cast(np.int16, sliced_data.dtype) else profile["nodata"],
                "compress": "lzw"
            })

            # Correct aspect direction to grid-relative
            if variable == "ASP":
                sliced_data = aspect_true_to_grid_array(
                    sliced_data,
                    transform=new_transform,
                    apex=aspect_apex,
                    nodata=-9999,
                    flat_value=-1,
                )
            
            # Save to temporary directory
            out_path = os.path.join(tif_save_path, f"{fire_id}.tif")
            with rasterio.open(out_path, "w", **out_profile) as dest:
                dest.write(sliced_data)
            print(fire_id)
        
        fires_stop = time.perf_counter()
        print(f"Successfully processed {len(df)} fires. Runtime = {fires_stop - fires_start:.2f} seconds")

        # Zip tifs and save
        destination_zip = os.path.join(output_dir, f'LF{landfire_version}_{region}_{variable}')
        shutil.make_archive(destination_zip, 'zip', tif_save_path)
        print(f"Saved tifs to {destination_zip}.zip")

def main():
    parser = argparse.ArgumentParser(
        description="Retrieve tifs for a provided LF version and variable.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '--landfire-path',
        dest='lf_path',
        required=True,
        help='Path to directory containing LANDFIRE archives.'
    )
    parser.add_argument(
        '--landfire-version',
        dest='version',
        required=True,
        help='LF Version to retrieve'
    )
    parser.add_argument(
        '--landfire-var',
        dest='var',
        required=True,
        help='LF variable to retrieve'
    )
    parser.add_argument(
        '--input',
        required=True,
        help='Path to the csv containing FIDs, bounds, and LF versions.'
    )
    parser.add_argument(
        '--output',
        required=True,
        help='Path to the destination directory to save the zipped tifs.'
    )
    parser.add_argument(
        '--bilinear',
        required=False,
        default="False",
        help='Whether to use bilinear resampling.'
    )
    parser.add_argument(
        '--region',
        required=False,
        default="CONUS",
        help='CONUS or AK.'
    )

    args = parser.parse_args()
    
    process_landfire_variable(args.lf_path,
                              int(args.version),
                              args.var,
                              args.input,
                              args.output,
                              args.bilinear.lower() == 'true',
                              args.region)

if __name__ == "__main__":
    main()
