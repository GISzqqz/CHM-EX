# CHM-EX

This repository contains 34 standalone Python scripts for calculating annual climate extreme indices across mainland China from daily China Hydro-Meteorology (CHM) data on a 0.1° grid. It covers the historical calculations only. The repository excludes input data and output NetCDF files.

The common period for all 34 indices is **1961–2025**. The 11 precipitation-only scripts also process 1960 and require that year's input file. Percentile-based indices use a fixed 1961–1990 reference period.

## Indices

Each script is named `compute_<index>.py`. For example, `compute_TX90p.py` calculates the annual percentage of warm days.

| Group | Indices |
| --- | --- |
| Temperature (15) | TX90p, TX10p, TXx, TXn, SU, ID, WSDI, TN90p, TN10p, TNx, TNn, TR, FD, CSDI, DTR |
| Precipitation (11) | CDD, CWD, PRCPTOT, R1mm, R10mm, R20mm, R95p, R99p, RX1day, RX5day, SDII |
| Compound (8) | dry_hot, wet_hot, dry_cold, wet_cold, warm_day_night, cold_day_night, warm_heavy_rain, cold_heavy_rain |

## Run one index

Use Python 3.10 or later. The following commands install the dependencies and calculate dry–hot days from daily maximum temperature and precipitation.

```bash
python -m pip install "numpy>=1.22" netCDF4 numba
python compute_dry_hot.py --input-dir ./daily --output-dir ./annual
```

Run the commands from the repository directory. Replace `./daily` with your CHM input root. Set `--output-dir` to a dedicated results directory. A successful run replaces any existing output with the same name after a read-back check. Use `--scratch` to specify a temporary directory and `--help` to inspect the options for each script.

## Daily inputs

Provide the variables required by the selected index. The scripts expect the original CHM grid (360 latitude rows × 640 longitude columns), daily time coordinates and the following file layout.

```text
daily/
├── CHM_PRE/
│   └── CHM_PRE_V2_daily_<year>.nc
├── CHM_Tmax/V2_EBK/
│   ├── CHM_Tmax_<year>_EBK.nc
│   └── CHM_Tmax_2023_2025_EBK.nc
└── CHM_Tmin/V2_EBK/
    ├── CHM_Tmin_<year>_EBK.nc
    └── CHM_Tmin_2023_2025_EBK.nc
```

Precipitation (`prec`) is stored in annual [CHM_PRE V2.1.1](https://doi.org/10.5281/zenodo.20378336) files. Daily maximum and minimum temperatures (`Tmax` and `Tmin`) are stored in annual files for 1961–2022 and a single file per variable for 2023–2025. The scripts read gridded temperatures directly. Each produces one NetCDF file containing annual values for the selected index.
