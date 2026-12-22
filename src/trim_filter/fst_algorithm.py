"""Algorithm to derive fst_st / fst_ed (active fire-spread window) from FEDS-MTBS
per-fire perimeter time series, refining the MTBS-derived tst / ted.

Both functions work entirely off cumulative burned area (`farea`), not raw
new-pixel counts (`n_newpixels`): some time steps report new VIIRS pixel
detections that add zero actual area (duplicate/edge-pixel re-detections
already inside the mapped perimeter), which makes `n_newpixels` an unreliable
"is this fire growing" signal -- a step can look "active" while contributing
no real spread, or a genuinely flat run can look "broken up" by a stray
zero-area detection. Area increments do not have this problem.

fst_st: first time step of real, sustained areal growth. Isolated single-step
"blip" detections (mostly static VIIRS hotspots) that are followed by a long
silence before real growth resumes are excluded; any episode with 2+ active
half-day steps is treated as real regardless of what silence follows it.

fst_ed: the point after which the fire is considered to have effectively
stopped. If cumulative area has already reached AREA_FRAC_STOP_GATE (90%) of
the final size and then grows by no more than AREA_FRAC_STEP_END (1% of the
final size) per step for >= GAP_STEPS_END (6) consecutive steps, the fire is
assumed to have stopped and fst_ed is placed at the beginning of that
near-flat period (the last such qualifying period, if growth resumes and
stalls more than once). Otherwise fst_ed falls back to the first time step at
which cumulative area reaches (1 - AREA_FRAC_END) of the final area.
"""
import numpy as np

GAP_STEPS = 6          # 3 days: min consecutive quiet steps to end a growth "episode"
AREA_FRAC_GUARD = 0.5  # a single-step episode is kept (not discarded) if it alone already
                       # reaches >=50% of final area -- protects big single-overpass jumps
AREA_FRAC_END = 0.01   # fallback: first time cumulative area reaches 99% of final -> fst_ed
GAP_STEPS_END = 6           # 3 days: min consecutive near-flat run to call the fire "stopped"
AREA_FRAC_STOP_GATE = 0.90  # the near-flat run must start at/after this fraction of final area
AREA_FRAC_STEP_END = 0.01   # a step counts as "near flat" if it grows by at most this much
                            # of the final area (relaxes the old "== 0 growth" requirement)
AREA_NOISE_REL = 1e-9  # relative-to-final-area floor below which a farea increment is treated
                       # as floating-point noise, not real growth (recomputed polygon areas are
                       # not always bit-identical across steps even with zero real pixel change;
                       # the noise observed is ~1e-16 relative, real single-pixel growth is >=~1e-4)


def area_increments(farea):
    """dA[i] = farea[i] - farea[i-1] for i>=1; dA[0] = farea[0] (the initial
    reading is itself the "increment" for step 0)."""
    dA = np.empty_like(farea, dtype=float)
    dA[0] = farea[0]
    dA[1:] = np.diff(farea)
    return dA


def compute_active(farea):
    """Boolean array: step i strictly increased cumulative area, above a
    floating-point noise floor (recomputed polygon areas are not always
    bit-identical across steps even with zero real pixel change)."""
    A_final = farea[-1]
    dA = area_increments(farea)
    return dA > (AREA_NOISE_REL * A_final if A_final > 0 else 0)


def find_episode(active, j, n):
    """Starting at active step j, extend forward tolerating gaps < GAP_STEPS
    of non-active (quiet) steps. Returns (episode_end_idx, n_active_steps,
    gap_after, resumes_after)."""
    end = j
    n_active = 1
    k = j + 1
    while k < n:
        z0 = k
        while k < n and not active[k]:
            k += 1
        run = k - z0
        if k >= n:
            return end, n_active, run, False
        if run >= GAP_STEPS:
            return end, n_active, run, True
        else:
            end = k
            n_active += 1
            k += 1
    return end, n_active, 0, False


def compute_fst_st(farea):
    """Index of fst_st: one step before the first active step of the first
    real (non-blip) growth episode -- i.e. the last quiet reading before real
    areal expansion begins. Clamped to 0 if the episode starts at index 0.
    A step is "active" if it strictly increased cumulative area."""
    n = len(farea)
    A_final = farea[-1]
    active = compute_active(farea)

    i = 0
    for _ in range(n):
        nz = np.nonzero(active[i:])[0]
        if len(nz) == 0:
            return max(i - 1, 0)
        j = i + nz[0]
        end, n_active, gap, resumes = find_episode(active, j, n)
        frac_end = farea[end] / A_final if A_final > 0 else 1.0
        is_isolated_blip = (n_active == 1) and resumes and (gap >= GAP_STEPS) and (frac_end < AREA_FRAC_GUARD)
        if is_isolated_blip:
            i = j + 1 + gap
            continue
        return max(j - 1, 0)
    return 0


def compute_fst_ed(farea):
    """Index of fst_ed. Primary rule: the fire is "stopped" once cumulative
    area has reached AREA_FRAC_STOP_GATE of the final size and then grows by
    at most AREA_FRAC_STEP_END (of the final size) per step for
    >= GAP_STEPS_END consecutive steps; fst_ed is placed at the start of that
    near-flat run (the last such run, if the fire stalls more than once after
    crossing the gate). Falls back to the first crossing of
    (1 - AREA_FRAC_END) of the final area if no qualifying run exists."""
    n = len(farea)
    A_final = farea[-1]
    dA = area_increments(farea)
    near_flat = dA <= (AREA_FRAC_STEP_END * A_final if A_final > 0 else 0)

    best = None
    i = 0
    while i < n:
        if near_flat[i]:
            j = i
            while j < n and near_flat[j]:
                j += 1
            run_len = j - i
            frac = farea[i] / A_final if A_final > 0 else 1.0
            if run_len >= GAP_STEPS_END and frac >= AREA_FRAC_STOP_GATE:
                best = i  # beginning of this near-flat period; keep scanning for a later one
            i = j
        else:
            i += 1
    if best is not None:
        return best

    thresh = (1 - AREA_FRAC_END) * A_final
    cross = np.nonzero(farea >= thresh)[0]
    return cross[0] if len(cross) > 0 else n - 1
