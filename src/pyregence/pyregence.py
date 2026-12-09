import grpc
import os
import pyregence.fuel_wx_ign_pb2 as fuel_wx_ign_pb2
import pyregence.fuel_wx_ign_pb2_grpc as fuel_wx_ign_pb2_grpc
import rasterio
import requests
import tarfile
from datetime import datetime

import util.general_util as gen_util
import util.processing_util as proc_util

VARS_TO_IGNORE = {
    'adj', 'asp', 'fbfm40', 'slp', 'ignition_mask', 'phi', 'dem'
}
  
def get_cloudfire_channel():
    """
    Get ELMFIRE Cloudfire server channel. See https://github.com/lautenberger/elmfire/blob/main/cloudfire/elmfire.py
    for more information.

    Returns:
        str: String of Cloudfire server channel
    """
    if "CLOUDFIRE_SERVER" in os.environ:
        cloudfire_server = os.environ['CLOUDFIRE_SERVER']
    else:
        cloudfire_server ='worldgen.cloudfire.io'
    return cloudfire_server + ':50052'

def get_landfire_version(start_time):
    """
    Get the LANDFIRE version for fires in the given year (based on start_time). Version naming
    conventions are given here: https://www.landfire.gov/LFNameConvention.

    Args:
        start_time (pd.Timestamp): Start time from which data should be obtained.

    Raises:
        ValueError: Occurs when no valid LANDFIRE version mapping exists for the given start year.

    Returns:
        str: LANDFIRE version for the given start time/year.
    """
    # Landfire version naming based on the available versions listed in https://github.com/lautenberger/elmfire/blob/main/cloudfire/fuel_wx_ign.py
    cutoffs = [
        (datetime(2024, 10, 1),  '2.5.0'),
        (datetime(2023, 10, 1),  '2.4.0'),
        (datetime(2022, 12, 31), '2.3.0'),
        (datetime(2020, 12, 31), '2.2.0'),
        (datetime(2016, 12, 31), '2.0.0_2020'),
        (datetime(2014, 12, 31), '1.4.0'),
        (datetime(2012, 12, 31), '1.3.0')
    ]
    for cutoff_date, version in cutoffs:
        if start_time > cutoff_date:
            return version
    return '1.0.5'

def download_pyregence_data(
        out_dir, out_file, center, buffer=(60,60,60,60), wx_start_time=None, wx_num_hours=24, redo=False
):
    """
    Download Pyregence data using the given parameters. Data will be stored in the given output file in the given
    output directory. Code modified from the original source: 
    https://github.com/lautenberger/elmfire/blob/main/cloudfire/elmfire.py
    The data will be downloaded in Tar format

    Args:
        out_dir (str): Path to the directory where output file resides.
        out_file (str): Name of the output file to which data should be written.
        center (tuple): Center of the area for which data should be obtained. The tuple should contain two values: 
         latitude and longitude, represented in degrees.
        buffer (tuple, optional): Buffer to be placed around the center when downloading data. The tuple should contain
         four values, corresponding to the buffer at the West/East/South/North borders. Values are represented in
         kilometers (km). Defaults to (60,60,60,60).
        wx_start_time (pandas.Timestamp, optional): Start time from which data should be obtained. Defaults to None.
        wx_num_hours (int, optional): Number of hours for which data should be obtained. Defaults to 24.
        redo (bool, optional): True if data should be re-downloaded even if the temporary NetCDF file exists; False otherwise. 
         Defaults to False.
    """
    output_path = os.path.join(out_dir, out_file)
    if not redo and os.path.exists(output_path):
        return

    # Basic input validation for center/buffer arguments
    assert len(center) == 2 and len(buffer) == 4

    cloudfire_channel = get_cloudfire_channel()
    center_lat, center_lon = center
    # Convert buffer from kilometers to meters
    west_buffer, east_buffer, south_buffer, north_buffer = [1000*buf for buf in buffer]

    # Get correct LANDFIRE version
    lf_version = get_landfire_version(wx_start_time)

    with grpc.insecure_channel(cloudfire_channel) as channel:
        stub = fuel_wx_ign_pb2_grpc.FuelWxIgnStub(channel)
        response = stub.GetDomainData(fuel_wx_ign_pb2.Request( name = out_file ,
                                                               center_lat = center_lat,
                                                               center_lon = center_lon,
                                                               west_buffer = west_buffer,
                                                               east_buffer = east_buffer,
                                                               south_buffer = south_buffer,
                                                               north_buffer = north_buffer,
                                                               # get fuel data
                                                               do_fuel = True, 
                                                               fuel_source = 'landfire',
                                                               fuel_version = lf_version,
                                                               # get wind data
                                                               do_wx = True, 
                                                               # historical is needed to get fires in the past
                                                               wx_type = 'historical', 
                                                               wx_start_time = wx_start_time.strftime("%Y-%m-%d %H:%M"),
                                                               wx_num_hours = wx_num_hours,
                                                               # do not get ignition data
                                                               do_ignition = False, 
                                                               point_ignition = True,
                                                               ignition_lat = -9999,
                                                               ignition_lon = -9999,
                                                               polygon_ignition = False,
                                                               active_fire_timestamp = None,
                                                               already_burned_timestamp = None,
                                                               ignition_radius = 300,
                                                               outdir = out_dir ) )

        # Stream the download to avoid loading the entire file into memory
        with requests.get(response.fileloc, stream=True) as r:
            r.raise_for_status()
            with open(output_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=1024*1024):
                    if chunk:  # filter out keep-alive chunks
                        f.write(chunk)

def extract_tif_from_pyr_tar(fid, tar_filepath):
    """
    Extract all TIF files from the tar file with all data. 

    Args:
        fid (str): Fire event ID
        tar_filepath (str): Path to the tar file with all data.
    """
    with tarfile.open(tar_filepath, 'r') as tar:
        for member in tar.getmembers():
            if member.name.endswith('tif'):
                # Create output TIF file name based on layer name
                var_name = os.path.splitext(os.path.basename(member.name))[0]
                output_path = gen_util.get_temp_data_video_filename(
                    fid, var_name, dir_type=gen_util.dir_data,
                    data_source=gen_util.subdir_pyr, var_type=gen_util.subdir_type_original
                )
                with tar.extractfile(member) as tif_file:
                    with open(output_path, 'wb') as out_file:
                        out_file.write(tif_file.read())

def driver_pyregence(fid, fire_center, fire_start, fire_hours, plot_types=[]):
    """
    Driver function for downloading, cropping, resampling, and plotting Pyregence data.

    Args:
        fid (str): Fire event ID
        fire_center (tuple): Center of the area for which data should be obtained. The tuple should contain two values: 
         latitude and longitude, represented in degrees.
        fire_start (pandas.Timestamp): Start time from which data should be obtained.
        fire_hours (int): Number of hours for which data should be obtained.
        plot_types (list, optional): List of types of data plots should be created for. Available types of data are listed
         in gen_util.var_types. Defaults to [].
    """
    full_out_path = gen_util.get_pyr_tar_filename(fid)
    out_filename = os.path.basename(full_out_path)
    out_dir = os.path.dirname(full_out_path)
    
    # Use 90 km buffer
    download_pyregence_data(out_dir, out_filename, fire_center, (90,90,90,90), fire_start, fire_hours, redo=False)
    extract_tif_from_pyr_tar(fid, full_out_path)
    data_vars = gen_util.get_tif_vars_in_dir(
        os.path.join(gen_util.dir_temp, gen_util.dir_data, fid, gen_util.subdir_pyr, gen_util.subdir_type_original)
    )
 
    for var in data_vars:
        if var in VARS_TO_IGNORE:
            continue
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

        # Change CRS of original data to projected coordinates
        crs_projected = proc_util.get_crs_projected(fid)
        proc_util.change_tif_crs(pyr_var_fnames[0], pyr_var_fnames[1], crs_projected)
        # Resample CRS-converted data to resolution defined in resample_tif
        # For fuel/topography data, resample to 30m; for high-res climate data, resample to 600m
        # Use 30 or 600 based on which is closer to original resolution of CRS-converted data
        with rasterio.open(pyr_var_fnames[1]) as src:
            original_res = src.transform.a
            new_res = 30 if abs(original_res - 30) <= abs(original_res - 600) else 600
        proc_util.resample_tif(pyr_var_fnames[1], pyr_var_fnames[2], target_res=new_res, catype=(var == 'wd'))

        # Plot the specified types of data (original/converted/resampled)
        for plot_type in set(plot_types):
            if plot_type in gen_util.var_types:
                index = gen_util.var_types.index(plot_type)
                gen_util.create_animation_plot_from_tif(
                    in_tif=pyr_var_fnames[index],
                    out_file=pyr_plot_fnames[index],
                    start_time=fire_start,
                    mask=True,
                    ignore_small_neg=True
                )
