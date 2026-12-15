"""IMERG v07 Final, `best` AK precip: Earth Engine by default, or GES DISC (imerg.py)."""

from fmpipe.sources import imerg

PRODUCT_VERSION = imerg.product_version("final", "gee")   # each object records its own access path


def list_objects(cfg, region, start, end):
    return imerg.list_objects(cfg, region, start, end, run="final")


fetch = imerg.fetch
decode = imerg.decode
