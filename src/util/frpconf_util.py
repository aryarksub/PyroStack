"""
Detection confidence of fire pixels (frpconf.tif): for each FEDS step, the VIIRS active fire detection confidence
(firepix 'Confidence') of the fire pixels in each cell of a cube's fire_spread grid. Used by the pipeline
(feds_util.driver_frpconf) and by src/add_frpconf for existing cubes.
"""
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import rowcol

FRPCONF_VAR = 'frpconf'
# Values of frpconf.tif: confidence level of the fire pixels in a cell (L = low, N = nominal, H = high); 0 means the
# cell has no fire pixel
FRPCONF_VALUES = {'L': 1, 'N': 2, 'H': 3}


def frpconf_raster(df_fp_t, crs, transform, width, height):
    """
    Rasterize the detection confidence of the given fire pixels. Each fire pixel falls in the grid cell containing its
    center (as in frp.tif), and a cell takes the most frequent confidence level of its fire pixels, or the highest
    level when levels tie (H > N > L). Cells without fire pixels are 0.

    Args:
        df_fp_t (DataFrame): Fire pixels of one FEDS step, with Lon, Lat (EPSG:4326) and Confidence columns.
        crs (str or rasterio.crs.CRS): CRS of the grid.
        transform (Affine): Transform of the grid.
        width (int): Width of the grid.
        height (int): Height of the grid.

    Returns:
        numpy.ndarray: Confidence values (float32, see FRPCONF_VALUES) with shape (height, width).
    """
    counts = np.zeros((len(FRPCONF_VALUES), height, width), dtype='int32')
    levels = df_fp_t['Confidence'].map(FRPCONF_VALUES)
    known = levels.notna().to_numpy()
    if known.any():
        x, y = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform(
            df_fp_t['Lon'].to_numpy()[known], df_fp_t['Lat'].to_numpy()[known]
        )
        rows, cols = (np.asarray(v, dtype=int) for v in rowcol(transform, x, y))
        levels = levels.to_numpy()[known].astype(int)
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        np.add.at(counts, (levels[inside] - 1, rows[inside], cols[inside]), 1)
    # Most frequent level per cell: argmax over the levels from highest to lowest returns the highest on ties
    top = len(FRPCONF_VALUES) - counts[::-1].argmax(axis=0)
    return np.where(counts.any(axis=0), top, 0).astype('float32')


def save_frpconf_tif(bands, out_tif, crs, transform):
    """
    Save confidence rasters as a multi-band TIF in the format of the cubes' fire_spread layers (float32, NaN nodata).

    Args:
        bands (numpy.ndarray): Confidence rasters with shape (bands, height, width).
        out_tif (str): Output TIF path.
        crs (str or rasterio.crs.CRS): CRS of the grid.
        transform (Affine): Transform of the grid.
    """
    with rasterio.open(
        out_tif, 'w', driver='GTiff', height=bands.shape[1], width=bands.shape[2], count=bands.shape[0],
        dtype='float32', crs=crs, transform=transform, nodata=np.nan
    ) as dst:
        dst.write(bands.astype('float32'))
