# PyroStack

PyroStack is a multi-band spatiotemporal dataset recording fire spread and covariate information for fires across the contiguous United States (CONUS) and Alaska between 2012-2024. In total, it contains data for 2156 fires (1754 in CONUS and 402 in Alaska).

## Dataset Structure

Fire information is stored in ZIP files corresponding to the fire year. All fires in the year `YYYY` are stored in the `fires_{YYYY}.zip` file. We also supply a `manifest.csv` file with one row per fire, containing:
- `Year`: Fire year
- `Incid_Name`: Incident name
- `Event_ID`: Unique MTBS identifier, also used as the name of the fire's directory
- `BurnBndAc`: MTBS burned area (acres)
- `tst`, `ted`: First and last FEDS time steps of the fire before trimming
- `lon0`, `lon1`, `lat0`, `lat1`: Bounding box of the fire (minimum and maximum longitude and latitude, in degrees)
- `Incid_Type`: Incident type (Wildfire, Prescribed Fire, or Unknown)

Unzipping a particular fire year ZIP file will result in a `cubes` directory containing a set of directories, each of which correspond to a single fire in that year. Within each fire directory, there is a `fire_times.csv` file, as well as five subdirectories corresponding to particular data categories:
- `fire_spread`: Fire observations and characteristics layers from the FEDS-MTBS dataset (Chen et al., 2026), produced with the FEDS algorithm (Chen et al., 2022) from VIIRS S-NPP active fire detections constrained by MTBS final perimeters
- `low_res_climate`: Low resolution climate data from ERA5-Land (Mu&ntilde;oz Sabater et al., 2021)
- `high_res_climate`: High resolution climate data: wind from the NOAA Real-Time Mesoscale Analysis and Unrestricted Mesoscale Analysis (RTMA/URMA; De Pondeca et al., 2011), and fuel moisture computed from RTMA/URMA weather with the fuel moisture models of the National Fire Danger Rating System version 4 (NFDRS4; Jolly et al., 2024)
- `fuel_structure`: Fuel structure (canopy) data from the LANDFIRE full-extent archives (Ryan and Opperman, 2013)
- `veg_fm_topo`: Vegetation, fuel model, and topography data from the LANDFIRE full-extent archives (Ryan and Opperman, 2013)

All of the data in these subdirectories are stored as TIF files. The `fire_times.csv` file contains two columns: `time` and `feds`. The `time` column indicate the date and hour (UTC) corresponding to data observations, and the `feds` column is a boolean flag indicating whether the corresponding time coincides with a FEDS fire observation. The hourly times run from 00:00 UTC on the day before the fire's first FEDS time step to 23:00 UTC on the day after its last.

TIFs in the `fire_spread` subdirectory have multiple bands, each of which correspond to a 12-hour fire observation at times with a `True` value in the `fire_times.csv` file. TIFs in the `low_res_climate` and `high_res_climate` subdirectories also have multiple bands, each of which correspond to the times in each row in the `fire_times.csv` file. TIFs in the `fuel_structure` and `veg_fm_topo` subdirectories are single-band and correspond to annual or static data layers.

## Data Overview

The below list shows the spatial and temporal resolutions of data stored in each subdirectory, as well as descriptions of the layers themselves.

#### `fire_spread`
- Spatial resolution: 300 m
- Temporal resolution: 12-hour
- Layers:
  - `farea`: Fire area (Binary). A cell is burned when at least 70% of its area lies inside the FEDS fire perimeter, and it stays burned at later times.
  - `fline`: Active fire line (Binary). Edge cells of `farea` within one cell of the FEDS active fire line; before the fire's first FEDS active fire line, the whole edge of `farea`.
  - `nfp`: New fire pixels (Binary)
  - `frp`: Fire radiative power density (W/m²)
  - `frpconf`: Fire pixel detection confidence (Categorical: 0 = no fire pixel, 1 = low, 2 = nominal, 3 = high). A cell takes the most frequent VIIRS confidence level among its fire pixels, or the higher level when levels tie.

At time steps without new fire pixels, the `nfp` band is entirely NaN, as is the `fline` band at time steps without a FEDS active fire line after the fire's first one.

#### `low_res_climate`
- Spatial resolution: 9000 m
- Temporal resolution: 1-hour
- Layers:
  - `d2m`: 2-meter dewpoint temperature (Kelvin, K)
  - `sp`: Surface pressure (Pascal, Pa)
  - `t2m`: 2-meter temperature (Kelvin, K)
  - `tp`: Total precipitation (m/hr)

#### `high_res_climate`
- Spatial resolution: 600 m
- Temporal resolution: 1-hour
- Layers:
  - `lh`: Live herbaceous fuel moisture (Percent, %)
  - `lw`: Live woody fuel moisture (Percent, %)
  - `m1`: 1-hour dead fuel moisture (Percent, %)
  - `m10`: 10-hour dead fuel moisture (Percent, %)
  - `m100`: 100-hour dead fuel moisture (Percent, %)
  - `wd`: 10-meter wind direction (Degrees, °), the direction the wind blows from, measured clockwise from grid north of the fire's coordinate reference system
  - `ws`: 10-meter wind speed (Miles per hour, mph)

#### `fuel_structure`
- Spatial resolution: 30 m
- Temporal resolution: Static
- Layers:
  - `cbd`: Canopy bulk density (kg/m³ × 100)
  - `cbh`: Canopy base height (m × 10)
  - `cc`: Canopy cover (Percent, %)
  - `ch`: Canopy height (m × 10)

#### `veg_fm_topo`
- Spatial resolution: 30 m
- Temporal resolution: Static
- Layers:
  - `evt`: Existing vegetation type (Categorical)
  - `fbfm13`: 13 Anderson Fire Behavior Fuel Models (Categorical)
  - `fbfm40`: 40 Scott and Burgan Fire Behavior Fuel Models (Categorical)
  - `roads`: Operational roads (Categorical: 20 = primary, 21 = secondary, 22 = tertiary, 23 = thinned, 0 = no road)
  - `asp`: Topographic aspect (Degrees, °), measured clockwise from grid north of the fire's coordinate reference system; NaN on flat terrain
  - `elev`: Topographic elevation (Meters, m)
  - `slpd`: Topographic slope (Degrees, °)

Data for CONUS fires are recorded using the EPSG:5070 Coordinate Reference System, and data for Alaska fires using EPSG:3338. For a single fire, all data is also recorded within the same spatial bounding box, as defined by the fire's final perimeter, along with some additional padding. Missing values are stored as NaN (see Known Gaps below).

## Known Gaps

Some layers are NaN by definition: `nfp` and `fline` at the time steps described above, and `asp` on flat terrain. Apart from these, the dataset has the following known gaps. All of them come from the source products rather than from processing errors.

#### Alaska
- **No `roads` layer.** The 402 Alaska fires have no `roads` file, since LANDFIRE does not provide a roads product for Alaska.
- **No high resolution climate data in 2012.** High resolution climate data are not available for Alaska in 2012. The 12 Alaska fires from 2012 therefore have no `high_res_climate` files: `AK6410914938720120623`, `AK6574815426420120606`, `AK6593314103320120625`, `AK6644515528820120616`, `AK6665315576720120606`, `AK6703416029120120605`, `AK6733915856620120607`, `AK6781116236520120703`, `AK6785016013320120706`, `AK6788316073320120606`, `AK6820715826220120704`, `AK6919715509920120618`.
- **One missing day of high resolution climate data in 2015.** The source data have no Alaska fields for 29 July 2015. For the 13 Alaska fires burning then, the `wd`, `ws`, `m1`, `m10` and `m100` bands from 00:00 to 23:00 UTC on 29 July 2015 are NaN. The daily live fuel moisture bands (`lh`, `lw`) of that local day, from 09:00 UTC on 29 July to 08:00 UTC on 30 July, are also NaN. The affected fires are `AK6434215802720150622`, `AK6447315729220150623`, `AK6518415621520150623`, `AK6526715621720150619`, `AK6528315480020150626`, `AK6578915762720150620`, `AK6581715876720150620`, `AK6586715326720150622`, `AK6586915468120150622`, `AK6593215816220150620`, `AK6594015130020150620`, `AK6598315436620150619`, `AK6603215302220150621`.

#### High resolution wind in January 2015
- **`LA3212909287220150119`:** the `wd` and `ws` bands are NaN at 43 of its 288 hours between 21 and 23 January 2015 (UTC), for which the source has no wind data. Its fuel moisture layers are complete.

#### ERA5-Land cells over the sea
- **Sea cells are NaN.** ERA5-Land covers land only, so its 9 km cells that lie over the sea are NaN at every hour in `d2m`, `sp`, `t2m` and `tp`. This affects 20 coastal fires.
- **Fires with no ERA5-Land data.** For 5 of them, every cell is over the sea, so their `low_res_climate` layers are entirely NaN: `CA3453012005420160615`, `CA3801812283920200818`, `FL2863508065520120725`, `FL2882408081720120727`, `TX2832009645020180415`.
- **Fires with some sea cells.** The other 15 are `AK6043915096220140520`, `AK6303316298320150621`, `CA3329911746620140515`, `CA3420011896420130502`, `CA3424011870020181108`, `CA3442911910020171205`, `CA3451712013120211011`, `CA3456711995220170708`, `CA3472012055020160918`, `CA3567012100420160813`, `CA3612312160220200819`, `CA3646112190120160722`, `CA3726212222320200816`, `GA3164708116320220611`, `TX2964909413920171017`.

#### LANDFIRE cells outside LANDFIRE's coverage
LANDFIRE has no data beyond the U.S. border or over the sea, so the LANDFIRE layers are NaN in those cells. There, `roads` is NaN rather than 0. This affects 36 fires.

- **Near the Canadian, Mexican or Yukon border (20 fires).**
  - Cells on the far side of the border are NaN in `evt`, `fbfm13`, `fbfm40`, `cbd`, `cbh`, `cc`, `ch` and `roads`. In 5 of these fires, only `roads` is affected: `WA4888111947720230729`, `WA4892812142820220824`, `WA4896112149320220830`, `WA4897712070320220821`, `WA4900011988020230818`.
  - In 12 of the 20 fires the gap reaches the fire area: `AK6593314103320120625`, `AZ3138311045020120521`, `CA3260811624320120517`, `MT4896011593020180729`, `MT4897311544120170811`, `NM3134910867820180516`, `WA4885512041420170723`, `WA4888111947720230729`, `WA4897712070320220821`, `WA4898011805120180811`, `WA4899811993120150702`, `WA4900011988020230818`.
  - In the other 8 it lies outside the fire area: `AZ3143111121820160601`, `AZ3147211145020160506`, `CA3260811664120160619`, `MT4895411473020170902`, `MT4898011397620180823`, `NM3154510871520180422`, `WA4892812142820220824`, `WA4896112149320220830`.
- **On the coast (15 fires).** Cells over the sea are NaN as follows.
  - **7 fires, all LANDFIRE layers:** `elev`, `slpd`, `evt`, `fbfm13`, `fbfm40`, `cbd`, `cbh`, `cc`, `ch` and `roads` are NaN there. The fires are `CA3420011896420130502`, `CA3424011870020181108`, `CA3442911910020171205`, `CA3612312160220200819`, `CA3646112190120160722`, `CA3726212222320200816`, `TX2964909413920171017`.
  - **1 Alaska fire, vegetation, fuel and canopy layers only:** `evt`, `fbfm13`, `fbfm40`, `cbd`, `cbh`, `cc` and `ch` are NaN there; its `elev` and `slpd` are complete. The fire is `AK6303316298320150621`.
  - **7 fires, `elev` only:** `CA3742412156820200816`, `CA3801812283920200818`, `CA3838712252020171009`, `CA3850412233720200817`, `FL2841408093820170526`, `SC3320907951020190526`, `TX2970809391120151004`.
  - **Gap inside the fire area:** only in `CA3424011870020181108`, where 21 `elev` cells of the fire area are NaN.
- **Inland (1 fire).** `AK6594015130020150620` has a few NaN cells in `evt`, `fbfm13` and `fbfm40`, outside the fire area.

## Changes from Version 1.0

- The dataset contains the 2156 fires that pass the quality checks above, instead of 6994 fires.
- Each fire's time series is trimmed to its period of active spread.
- `farea` uses a new rule: a cell is burned when at least 70% of its area lies inside the FEDS fire perimeter. Version 1.0 counted every cell the perimeter touched. `fline`, which lies on the edge of the fire area, changes with it.
- `fire_spread` has a new `frpconf` layer.
- The high resolution climate and LANDFIRE layers are produced directly from the source products listed above, instead of being obtained through the CloudFire Inc. Worldgen Server. Wind speed and direction are at 10 m above ground.
- The `veg_fm_topo` files have the same names for every fire, without the prefixes and suffixes of version 1.0.
