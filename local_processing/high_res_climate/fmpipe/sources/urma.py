"""URMA analyses on AWS, CONUS and AK: same files, grids and decoding as RTMA (rtma.py).

URMA CONUS starts 2014-01-28, URMA-AK 2016-01-06; CONUS hourly precip starts 2017-12-05
(earlier URMA precip is 6 h only and is not read).
"""

from fmpipe.sources import rtma

PRODUCT_VERSION = "NCEP URMA as archived in s3://noaa-urma-pds"


def list_objects(cfg, region, start, end):
    return rtma.list_objects(cfg, region, start, end, product="urma")


MAX_DOWNLOAD_THREADS = rtma.MAX_DOWNLOAD_THREADS
fetch = rtma.fetch
decode = rtma.decode
