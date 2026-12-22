import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Repository root (src/trim_filter/config.py -> repository root), used to anchor the default paths
REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = os.path.join(REPO_ROOT, 'inputData')
OUTPUT_DIR = os.path.join(REPO_ROOT, 'output')

# Candidate fires (FEDS-MTBS fires with an active fireline, outside Hawaii), and the same fires with their active
# fire-spread windows (written by the trim step)
CANDIDATE_FIRELIST = os.path.join(INPUT_DIR, 'fireslist2012-2024_withtype_no_fline_hawaii.csv')
TRIMMED_FIRELIST = os.path.join(INPUT_DIR, 'fireslist2012-2024_trimmed.csv')
# Trimmed fires that pass the quality checks (written by the filter step; read by the pipeline)
FILTERED_FIRELIST = os.path.join(INPUT_DIR, 'fireslist2012-2024_filtered_trimmed.csv')
FEDS_DIR = os.path.join(INPUT_DIR, 'Full_FEDS')
# MTBS burned area boundaries (final perimeters and ignition dates) of the FEDS-MTBS fires. The file is a
# GeoPackage despite its .geojson extension.
MTBS_PATH = os.path.join(INPUT_DIR, 'fireslist_FEDS25MTBS_2012-2024.geojson')


@dataclass
class FilterConfig:
    """
    Configuration of the quality filtering of the cubes against MTBS (fields used by compute.py and filters.py).
    """
    # Paths
    cubes_dir: str = os.path.join(OUTPUT_DIR, 'cubes')
    feds_dir: str = FEDS_DIR
    # Fire metadata; earlier files take precedence when a fire appears in more than one
    firelist_paths: list = field(default_factory=lambda: [TRIMMED_FIRELIST])
    mtbs_path: str = MTBS_PATH
    # Fire list with each fire's FEDS spread start/end (fst_st, fst_ed), used to refine the MTBS ignition date
    fst_path: str = TRIMMED_FIRELIST
    # Directory of the per-fire statistics (fire_stats.csv, fire_timesteps.csv, cache_info.json)
    results_dir: str = os.path.join(OUTPUT_DIR, 'filter_stats')

    # Number of threads used to process fires
    n_workers: int = 4
    # True: ignore cached per-fire results in results_dir and recompute every fire
    recompute: bool = False

    # Bins of the per-fire table (used by filters.prepare_fire_table)
    size_bins_acres: list = field(default_factory=lambda: [1000, 2500, 5000, 10000, 25000, 50000, 100000, np.inf])
    duration_bins_days: list = field(default_factory=lambda: [0, 1, 3, 7, 14, 30, np.inf])


@dataclass
class RunSettings:
    """
    Filter settings: a fire is kept when its final fire area has an IoU with the MTBS final perimeter of at least
    iou_threshold, it has at least min_timesteps FEDS time steps, and its first FEDS time step is within
    start_window_hours (lower, upper) of its estimated ignition time.
    """
    apply_iou_filter: bool = True
    iou_threshold: float = 0.5
    apply_min_timesteps_filter: bool = True
    min_timesteps: int = 4
    apply_start_window_filter: bool = True
    start_window_hours: tuple = (-96, 96)
