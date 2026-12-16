"""IMERG v07 Late, `ops` AK precip, from GES DISC OPeNDAP (imerg.py).

Before 2024-06-01 this is NASA's mid-2024 retrospective Late run, not the real-time
archive; from then it is real-time.
"""

from fmpipe.sources import imerg

PRODUCT_VERSION = imerg.product_version("late", "gesdisc")


def list_objects(cfg, region, start, end):
    return imerg.list_objects(cfg, region, start, end, run="late")


fetch = imerg.fetch
decode = imerg.decode
