"""One module per data source, used by fmpipe.download.

A source module defines:
  PRODUCT_VERSION                  str written to the download log and store attributes
  list_objects(cfg, region, start, end) -> list of dicts with keys url, bytes (raw size),
      staging_bytes, valid_start, valid_end (ISO UTC), optionally product_version, plus
      whatever the module's fetch and decode need
  fetch(obj, scratch) -> local path of the raw file in scratch
  decode(path, obj, cfg, region) -> xarray.Dataset on the target grid, dims (time, y, x)

  urma, rtma     NCEP URMA and RTMA analyses and hourly precip (AWS), CONUS and AK
  rtma_gee       RTMA from Google Earth Engine, CONUS
  nam            NAM 12 km analyses and short forecasts (NCEI), CONUS gap fill before 2013-03-19
  nsrdb          NSRDB global horizontal irradiance (AWS), CONUS and AK
  ims            IMS 4 km daily snow cover (NSIDC), CONUS and AK
  aorc           AORC v1.1 hourly precip (AWS), CONUS
  imerg_final, imerg_late   IMERG v07 precip, AK (shared code in imerg.py)
  daymet         Daymet V4 (Earth Engine), used only by `static gsi-max`
"""
