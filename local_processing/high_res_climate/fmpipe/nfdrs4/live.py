"""GSI-based live fuel moisture: line-by-line port of the NFDRS4 library's
livefuelmoisture.cpp ("lfm.cpp" below).

One LiveFuelMoisture object (herb or woody) is a parameter vector `lp` (indices L_*)
and, per cell, a GSI queue (a ring of up to MAPeriod values, front = oldest) with
its head, count and last update time kept in the driver's state vector.
"""

import numpy as np
from numba import njit

# lfm.h 8-13
RADPERDAY = 0.017214
RADPERDEG = 0.01745329
MINDECL = -0.4092797
SECPERRAD = 13750.9871
DAYSOFF = 10.25

# Live parameters lp[...]
(L_MAXGSI, L_GREENUP, L_MINLFM, L_MAXLFM, L_SLOPE, L_INTERCEPT, L_MAPERIOD,
 L_TMINMIN, L_TMINMAX, L_VPDMIN, L_VPDMAX, L_DAYLMIN, L_DAYLMAX, L_USEVPDAVG,
 L_USERTPRECIP, L_NPRECIPDAYS, L_RTPMIN, L_RTPMAX) = range(18)
NL = 18


def param_vector(d):
    """Pack herb or woody parameters as set by NFDRS4::SetHerbGSIparams /
    SetWoodyGSIparams (nfdrs4.cpp 1407-1439): SetLimits, SetMAPeriod, SetUseVPDAvg,
    SetLFMParameters (lfm.cpp 183-205), SetNumPrecipDays, SetUseRTPrecip."""
    lp = np.zeros(NL)
    greenup = d["GreenupThreshold"]
    if greenup == 1.0:
        greenup = 0.9999
    lp[L_MAXGSI] = d["MaxGSI"]
    lp[L_GREENUP] = greenup
    lp[L_MINLFM] = d["MinLFMVal"]
    lp[L_MAXLFM] = d["MaxLFMVal"]
    lp[L_SLOPE] = (d["MaxLFMVal"] - d["MinLFMVal"]) / (1.0 - greenup)
    lp[L_INTERCEPT] = d["MaxLFMVal"] - lp[L_SLOPE]
    lp[L_MAPERIOD] = max(1, int(d["MAPeriod"]))
    lp[L_TMINMIN] = d["TminMin"]
    lp[L_TMINMAX] = d["TminMax"]
    lp[L_VPDMIN] = d["VPDMin"]
    lp[L_VPDMAX] = d["VPDMax"]
    lp[L_DAYLMIN] = d["DaylMin"]
    lp[L_DAYLMAX] = d["DaylMax"]
    lp[L_USEVPDAVG] = bool(d["UseVPDAvg"])
    lp[L_USERTPRECIP] = bool(d["UseRTPrecip"])
    lp[L_NPRECIPDAYS] = int(d["nPrecipDays"])
    lp[L_RTPMIN] = d["rtPrecipMin"]
    lp[L_RTPMAX] = d["rtPrecipMax"]
    return lp


@njit(cache=True)
def tmin_ind(lp, tmin_f):  # GetTminInd, lfm.cpp 375-393
    tmin = (tmin_f - 32.0) * 5.0 / 9.0
    if lp[L_TMINMAX] == lp[L_TMINMIN]:
        return 0.
    if tmin < lp[L_TMINMIN]:
        return 0.
    elif tmin > lp[L_TMINMAX]:
        return 1.
    return (tmin - lp[L_TMINMIN]) / (lp[L_TMINMAX] - lp[L_TMINMIN])


@njit(cache=True)
def prcp_ind(lp, rt_prcp):  # GetPrcpInd, lfm.cpp 395-410
    if rt_prcp < lp[L_RTPMIN]:
        return 0.
    elif rt_prcp > lp[L_RTPMAX]:
        return 1.
    return (rt_prcp - lp[L_RTPMIN]) / (lp[L_RTPMAX] - lp[L_RTPMIN])


@njit(cache=True)
def vpd_ind(lp, vpd):  # GetVPDInd, lfm.cpp 411-428
    if lp[L_VPDMAX] == lp[L_VPDMIN]:
        return 0.
    if vpd < lp[L_VPDMIN]:
        return 1.
    elif vpd > lp[L_VPDMAX]:
        return 0.
    return 1 - (vpd - lp[L_VPDMIN]) / (lp[L_VPDMAX] - lp[L_VPDMIN])


@njit(cache=True)
def dayl_ind(lp, dayl):  # GetDaylInd, lfm.cpp 430-447
    if lp[L_DAYLMIN] == lp[L_DAYLMAX]:
        return 0.
    if dayl < lp[L_DAYLMIN]:
        return 0.
    elif dayl > lp[L_DAYLMAX]:
        return 1.
    return (dayl - lp[L_DAYLMIN]) / (lp[L_DAYLMAX] - lp[L_DAYLMIN])


@njit(cache=True)
def calc_dpt(temp_f, rh):  # CalcDPT, lfm.cpp 449-457
    safe_temp = min(140.0, temp_f)
    safe_rh = int(max(5.0, rh))  # truncated to an integer percentage
    return -398.36 - 7428.6 / (-15.674 + np.log(
        safe_rh / 100.0 * np.exp(-7482.6 / (safe_temp + 398.36) + 15.675)))


@njit(cache=True)
def calc_vp(temp_f):  # CalcVP, lfm.cpp 459-464
    tmp_c = (temp_f - 32.0) / 1.8
    return 610.7 * np.exp((17.38 * tmp_c) / (239 + tmp_c))


@njit(cache=True)
def calc_vpd(rh, temp_f):  # CalcVPD, lfm.cpp 465-472
    vp = calc_vp(temp_f)
    vpd = vp - (rh / 100) * vp
    return 0.0 if vpd < 0.0 else vpd


@njit(cache=True)
def calc_vpd_avg(temp_dew_f, temp_avg_f):  # CalcVPDavg, lfm.cpp 474-482
    vpd = calc_vp(temp_avg_f) - calc_vp(temp_dew_f)
    return 0.0 if vpd < 0.0 else vpd


@njit(cache=True)
def calc_dayl(lat, yday):  # CalcDayl (MT-CLIM), lfm.cpp 484-511
    lat = lat * RADPERDEG
    if lat > 1.5707:
        lat = 1.5707
    if lat < -1.5707:
        lat = -1.5707
    coslat = np.cos(lat)
    sinlat = np.sin(lat)
    decl = MINDECL * np.cos((yday + DAYSOFF) * RADPERDAY)
    cosdecl = np.cos(decl)
    sindecl = np.sin(decl)
    cosegeom = coslat * cosdecl
    sinegeom = sinlat * sindecl
    coshss = -(sinegeom) / cosegeom
    if coshss < -1.0:
        coshss = -1.0
    if coshss > 1.0:
        coshss = 1.0
    hss = np.arccos(coshss)
    return 2.0 * hss * SECPERRAD


@njit(cache=True)
def calc_gsi(lp, temp_f, max_temp_f, min_temp_f, rh, min_rh, rt_prcp, lat, doy):
    """CalcGSI (lfm.cpp 340-354) or CalcGSI_VPDAvg (lfm.cpp 357-372)."""
    t_ind = tmin_ind(lp, min_temp_f)
    if lp[L_USEVPDAVG] == 0.:
        v_ind = vpd_ind(lp, calc_vpd(max(min_rh, 5.0), max_temp_f))
    else:
        t_dew = calc_dpt(temp_f, rh)
        v_ind = vpd_ind(lp, calc_vpd_avg(t_dew, (max_temp_f + min_temp_f) / 2))
    d_ind = dayl_ind(lp, calc_dayl(lat, doy))
    p_ind = prcp_ind(lp, rt_prcp)
    if lp[L_USERTPRECIP] != 0.:
        return t_ind * v_ind * d_ind * p_ind
    return t_ind * v_ind * d_ind


# Per-object queue state ls[...] and herb state hs[...]
LS_HEAD, LS_COUNT, LS_LAST = 0, 1, 2      # LS_LAST: hours since 1970, NaN = never
HS_GREENED, HS_CAN_INCREASE, HS_EXCEEDED120, HS_LAST_HERB = 0, 1, 2, 3


@njit(cache=True)
def reset_herb(hs):  # ResetHerbState, lfm.cpp 316-322
    hs[HS_GREENED] = 0.
    hs[HS_CAN_INCREASE] = 0.
    hs[HS_EXCEEDED120] = 0.
    hs[HS_LAST_HERB] = -1.0


@njit(cache=True)
def lfm_update(lp, q, ls, temp_f, max_temp_f, min_temp_f, rh, min_rh, jday, rt_prcp,
               lat, this_h):
    """LiveFuelMoisture::Update, lfm.cpp 77-102. Times in hours since 1970; the C++
    uses seconds and integer division by 86400, which is the same for whole hours."""
    gsi = calc_gsi(lp, temp_f, max_temp_f, min_temp_f, rh, min_rh, rt_prcp, lat, jday)
    cap = q.shape[0]
    head = int(ls[LS_HEAD])
    count = int(ls[LS_COUNT])
    if not np.isnan(ls[LS_LAST]):  # C++ lastUpdateTime != 0
        days = int((this_h - ls[LS_LAST]) / 24.0)  # C++ int division truncates
        if days > 1:  # gap: drop the oldest values
            g_days = min(days - 1, count)
            head = (head + g_days) % cap
            count -= g_days
    if count == int(lp[L_MAPERIOD]):  # push_back then trim to MAPeriod
        head = (head + 1) % cap
        count -= 1
    q[(head + count) % cap] = gsi
    count += 1
    ls[LS_HEAD] = head
    ls[LS_COUNT] = count
    ls[LS_LAST] = this_h


@njit(cache=True)
def herb_moisture(lp, avg_gsi, snow_day, hs, is_annual):
    """CalcRunningAvgHerbFM, lfm.cpp 288-314."""
    rescale = avg_gsi / lp[L_MAXGSI]
    ret = lp[L_MINLFM]
    rescale = min(1.0, rescale)
    rescale = max(0.0, rescale)
    if rescale >= lp[L_GREENUP] and not snow_day:
        ret = lp[L_SLOPE] * rescale + lp[L_INTERCEPT]
        if hs[HS_GREENED] == 0.:
            hs[HS_GREENED] = 1.
            hs[HS_CAN_INCREASE] = 1.
    if hs[HS_CAN_INCREASE] == 0. and hs[HS_LAST_HERB] >= 0:
        ret = min(ret, hs[HS_LAST_HERB])
    if hs[HS_EXCEEDED120] == 0. and ret >= 120:
        hs[HS_EXCEEDED120] = 1.
    if hs[HS_EXCEEDED120] != 0. and ret < 120.0 and is_annual:
        hs[HS_CAN_INCREASE] = 0.
    hs[HS_LAST_HERB] = ret
    return ret


@njit(cache=True)
def woody_moisture(lp, avg_gsi, snow_day):
    """CalcRunningAvgWoodyFM, lfm.cpp 324-337."""
    rescale = avg_gsi / lp[L_MAXGSI]
    rescale = min(1.0, rescale)
    rescale = max(0.0, rescale)
    if rescale >= lp[L_GREENUP] and not snow_day:
        return lp[L_SLOPE] * rescale + lp[L_INTERCEPT]
    return lp[L_MINLFM]


@njit(cache=True)
def running_avg_gsi(q, head, count):
    """CalcRunningAvgGSI, lfm.cpp 280-287: mean of the queue, summed front to back."""
    cap = q.shape[0]
    total = 0.0
    for k in range(count):
        total += q[(head + k) % cap]
    if count > 0:
        total /= count
    return total
