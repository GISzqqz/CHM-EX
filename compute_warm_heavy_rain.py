# -*- coding: utf-8 -*-
"""基于 CHM 逐日数据计算 warm_heavy_rain（高温强降水复合事件日数），1961—2025 年，0.1°，单位 d。

在本文件夹执行 python compute_warm_heavy_rain.py 即可独立重算该指标。默认从 E:/Data/CHM/download
读取 CHM 温度 V2_EBK 子目录内的逐日 NC，按需读取原降水 NC，输出到本脚本所在文件夹。原数据只读，回读核验后更新同名结果。
如需改路径，可用 --input-dir、--output-dir、--scratch 指定原始数据根目录、输出目录和临时目录。
依赖 Python 3.10+、NumPy、netCDF4 和 Numba。建议可用内存至少 14 GB，临时空间至少 10 GB。
逐日按 CHM 原日期标签配对，计数单位是发生日，同一天同时满足两个判据记 1 天。
依据 Peng 等（2026）表 1 和 ERA5-EX 官方计算工具，详见 NC 的 Reference2 和 Reference3。
Annual count of days with Tmax > calendar-day Tmax P90 and precipitation > the 90th percentile of baseline wet-day totals at the same grid cell on the same CHM date.
"""
import argparse
import datetime as dt
import tempfile
from contextlib import contextmanager
from pathlib import Path

import netCDF4 as nc
import numpy as np
import numba as nb


INDEX = 'warm_heavy_rain'
CHINESE_NAME = '高温强降水复合事件日数'
LONG_NAME = 'Warm-heavy rain occurrence days'
UNITS = 'd'
METHOD = 'sum'
DEFINITION = 'Annual count of days with Tmax > calendar-day Tmax P90 and precipitation > the 90th percentile of baseline wet-day totals at the same grid cell on the same CHM date.'
FIRST_YEAR = 1961
SOURCES = ['Tmax', 'PRE']
REFERENCE = {'Tmax': [90], 'PRE': [90]}
OUTPUT_NAME = "CHM_ETCCDI_warm_heavy_rain_0.1_annual_1961_2025.nc"
ATTRS = {'Title': 'CHM_ETCCDI: Warm-heavy rain occurrence days (warm_heavy_rain) for mainland China',
 'title': 'CHM_ETCCDI: Warm-heavy rain occurrence days (warm_heavy_rain) for mainland China',
 'Conventions': 'CF-1.10',
 'Summary': 'Annual warm_heavy_rain derived from CHM_Tmax V2_EBK and CHM_PRE V2.1.1 on the native 0.1 degree CHM '
            'grid. Annual count of days with Tmax > calendar-day Tmax P90 and precipitation > the 90th percentile '
            'of baseline wet-day totals at the same grid cell on the same CHM date.',
 'Time_scale': '1961-01-01 to 2025-12-31',
 'Time_resolution': 'annual',
 'Spatial_extent': '18.00 deg N to 54.00 deg N, 72.00 deg E to 136.00 deg E',
 'Spatial_resolution': '0.1 degree',
 'Version': 'V2.0 (derived product, V2_EBK temperature inputs)',
 'Variable name': 'Warm-heavy rain occurrence days (warm_heavy_rain)',
 'Id': 'CHM_ETCCDI/warm_heavy_rain',
 'Keywords': 'CHM, ETCCDI, China, annual, climate extremes, compound events, warm_heavy_rain',
 'source': 'CHM_Tmax V2_EBK and CHM_PRE V2.1.1 daily NetCDF files.',
 'Source_institution': 'Beijing Normal University, Faculty of Geographical Science and Qinghai Normal University, '
                       'College of Geographical Science',
 'Reference1': 'Local CHM temperature data, V2_EBK revision, 1961-2025 (EBK + DEM). CHM_PRE V2.1.1, '
               'https://doi.org/10.5281/zenodo.20378336',
 'Reference2': 'Peng et al. (2026), ERA5-EX methods and Table 1, https://doi.org/10.1038/s41597-026-08312-x',
 'Reference3': 'ERA5-EX author tool, https://doi.org/10.6084/m9.figshare.33127664, warm_heavy_rain_events',
 'Software': 'Python, NumPy, netCDF4, Numba',
 'Index_definition': 'Annual count of days with Tmax > calendar-day Tmax P90 and precipitation > the 90th '
                     'percentile of baseline wet-day totals at the same grid cell on the same CHM date.',
 'Missing_data': '_FillValue = -9999 outside the source grid mask or for incomplete years or undefined '
                 'thresholds. A complete year without occurrences is zero.',
 'Time_aggregation': 'Calendar years (January 1 through December 31). Dates mark the beginning of each year.',
 'Processing': 'Cellwise same-date pairing by original CHM daily labels without time shifting or resampling. '
               'Count occurrence days, not distinct spells.',
 'Source_note': 'Temperature inputs are local CHM V2_EBK fields (1961-2025) interpolated with empirical Bayesian '
                'kriging and DEM-based elevation adjustment. CHM_PRE totals refer to the 24 hours ending at 20:00 '
                'Beijing time. Pairing uses source date labels.',
 'Reference_period': '1961-01-01 to 1990-12-31',
 'Percentile_method': 'Linear interpolation (Hyndman and Fan type 7), fixed thresholds without in-base bootstrap.',
 'Percentile_sample': '5-day centered window (day +/- 2) on a cyclic 366-day month-day calendar. February 29 '
                      'contributes in leap years only. Precipitation P90 pools all days with precipitation >= 1 '
                      'mm during 1961-1990 at each grid cell. Strict > follows Table 1 and the ERA5-EX author '
                      'code.'}


def event_mask(data, q):
    """高温强降水复合事件日数的同日联合判据。"""
    return (data["Tmax"] > q["Tmax90"]) & (data["PRE"] > q["PRE90"])


@contextmanager
def open_member(path, scratch=None):
    """只读打开 NC，保留原有 scratch 参数以兼容批处理。"""
    with nc.Dataset(path, "r") as ds:
        yield ds


def source_files(root, source, start, end):
    """仅使用现行温度 NC，缺文件时报错，避免回退到旧 ZIP。"""
    folder = Path(root) / f"CHM_{source}"
    if source == "PRE":
        paths = [folder / f"CHM_PRE_V2_daily_{year}.nc" for year in range(start, end + 1)]
    elif source in ("Tmax", "Tmin"):
        folder = folder / "V2_EBK"
        paths = [folder / f"CHM_{source}_{year}_EBK.nc" for year in range(start, min(end, 2022) + 1)]
        if end >= 2023 and start <= 2025:
            paths.append(folder / f"CHM_{source}_2023_2025_EBK.nc")
    else:
        raise ValueError(f"不支持的变量 {source}")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        yield path


def grid_definition(root, scratch):
    source = SOURCES[0]
    path = next(source_files(root, source, FIRST_YEAR, FIRST_YEAR), None)
    if not path or not path.exists():
        raise FileNotFoundError(f"在 {root} 下找不到 CHM_{source} 的起始年数据")
    with open_member(path, scratch) as ds:
        lat = np.asarray(ds["lat"][:], dtype=np.float64)
        lon = np.asarray(ds["lon"][:], dtype=np.float64)
        sample = ds["prec" if source == "PRE" else source][0].filled(np.nan).ravel()
    valid = np.flatnonzero(np.isfinite(sample) & (sample > -900))
    if len(valid) == 0 or (len(lat), len(lon)) != (360, 640):
        raise ValueError("CHM 输入网格或有效范围异常")
    return lat, lon, valid


def read_years(root, source, start, end, grid, scratch):
    """按时间编码读取完整自然年，兼容 NaN 和 -9999 两种缺测标识。"""
    lat, lon, valid = grid
    var_name = "prec" if source == "PRE" else source
    expected = start
    for path in source_files(root, source, start, end):
        with open_member(path, scratch) as ds:
            np.testing.assert_allclose(ds["lat"][:], lat, rtol=0, atol=1e-6)
            np.testing.assert_allclose(ds["lon"][:], lon, rtol=0, atol=1e-6)
            daily = ds[var_name]
            if daily.dimensions != ("time", "lat", "lon"):
                raise ValueError(f"维度异常 {path}")
            t = ds["time"]
            dates = nc.num2date(t[:], t.units, calendar=getattr(t, "calendar", "standard"))
            dates = np.array([date.strftime("%Y-%m-%d") for date in dates], dtype="datetime64[D]")
            years = dates.astype("datetime64[Y]").astype(int) + 1970
            for year in np.unique(years):
                if not start <= year <= end:
                    continue
                days = np.flatnonzero(years == year)
                calendar = np.arange(f"{year}-01-01", f"{year+1}-01-01", dtype="datetime64[D]")
                if year != expected or not np.array_equal(dates[days], calendar) or np.any(np.diff(days) != 1):
                    raise ValueError(f"日期缺失、重复或次序异常 {path} {year}")
                annual = np.empty((len(days), len(valid)), dtype=daily.dtype)
                for offset in range(0, len(days), 32):
                    rows = days[offset:offset+32]
                    block = daily[rows[0]:rows[-1]+1].filled(np.nan).reshape(len(rows), -1)
                    block[block <= -900] = np.nan
                    annual[offset:offset+len(rows)] = block[:, valid]
                if source == "PRE":
                    annual[annual < 0] = np.nan
                yield year, calendar, annual
                expected += 1
    if expected != end + 1:
        raise ValueError(f"CHM_{source} 资料仅完整读取至 {expected-1} 年")


def calendar_slots(dates):
    """按月日映射到含 2 月 29 日的 366 个槽位。"""
    template = np.arange("2000-01-01", "2001-01-01", dtype="datetime64[D]")
    positions = {str(day)[5:]: j for j, day in enumerate(template)}
    return np.asarray([positions[str(day)[5:]] for day in dates], dtype=np.int64)


def window_indices(dates):
    """1961—1990 年，按历日提取前后各两天，跨年首尾相接。"""
    np.testing.assert_array_equal(dates, np.arange("1961-01-01", "1991-01-01", dtype="datetime64[D]"))
    slot = calendar_slots(dates)
    table = np.full((366, 150), -1, np.int64)
    for j in range(366):
        ids = np.flatnonzero((slot - j + 2) % 366 < 5)
        table[j, :ids.size] = ids
    return table


# 线性分位数，位置为 (n-1)*p。使用双精度插值，与已有 CHM 单项指标保持一致。
@nb.njit(inline='always')
def quantile_sorted(values, n, fraction):
    location = (n-1)*fraction
    lower = int(location)
    weight = location-lower
    a = np.float64(values[lower])
    b = np.float64(values[min(n-1,lower+1)])
    return a + weight*(b-a) if weight < 0.5 else b - (1-weight)*(b-a)


@nb.njit
def day_quantiles(series, slots, lo, hi):
    values = np.empty(150,dtype=np.float32)
    for j in range(366):
        count = 0
        for k in slots[j]:
            if k<0:
                break
            if np.isfinite(series[k]):
                values[count] = series[k]
                count += 1
        if count:
            values[:count].sort()
            lo[j]=quantile_sorted(values,count,0.10)
            hi[j]=quantile_sorted(values,count,0.90)
        else:
            lo[j]=hi[j]=np.nan


@nb.njit(parallel=True)
def temperature_quantiles(reference, table):
    """输入矩阵为格点×日期。返回各格点历日 P10、P90。"""
    lo = np.empty((reference.shape[0], 366), np.float64)
    hi = np.empty_like(lo)
    for i in nb.prange(reference.shape[0]):
        day_quantiles(reference[i], table, lo[i], hi[i])
    return lo, hi


@nb.njit(parallel=True)
def wet_quantiles(reference):
    """全部基准期湿日合并取第 90 百分位，不为降水使用历日窗。"""
    out = np.full(reference.shape[0], np.nan, np.float64)
    for i in nb.prange(reference.shape[0]):
        cell = reference[i]
        wet = np.sort(cell[np.isfinite(cell) & (cell >= 1.0)])
        if len(wet):
            out[i] = quantile_sorted(wet, len(wet), 0.90)
    return out


def save_annual(destination, annual, lat, lon, valid_cells):
    """先完成写入和回读，再将同目录临时文件原子改名。"""
    years = np.arange(FIRST_YEAR, 2026)
    if annual.shape != (len(years), len(valid_cells)):
        raise ValueError("年数或格点数与输出坐标不匹配")
    origin = np.datetime64(f"{FIRST_YEAR}-01-01")
    edges = np.array([np.datetime64(f"{year}-01-01") for year in range(FIRST_YEAR, 2027)])
    days = (edges - origin).astype(np.int64)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        with nc.Dataset(temporary, "w", format="NETCDF4") as ds:
            ds.setncatts(ATTRS)
            ds.history = f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} Annual {INDEX} calculated from daily CHM data with V2_EBK temperature inputs."
            ds.createDimension("time", len(years))
            ds.createDimension("lat", len(lat))
            ds.createDimension("lon", len(lon))
            ds.createDimension("bnds", 2)
            t = ds.createVariable("time", "i8", ("time",))
            t.standard_name = "time"
            t.long_name = "Start of calendar year"
            t.units = f"days since {FIRST_YEAR}-01-01"
            t.calendar = "proleptic_gregorian"
            t.axis = "T"
            t.bounds = "time_bnds"
            t[:] = days[:-1]
            bounds = ds.createVariable("time_bnds", "i8", ("time", "bnds"))
            bounds.units = t.units
            bounds.calendar = t.calendar
            bounds[:] = np.column_stack([days[:-1], days[1:]])
            for code, label, axis, units, coords in (
                ("lat", "latitude", "Y", "degrees_north", lat),
                ("lon", "longitude", "X", "degrees_east", lon),
            ):
                coordinate = ds.createVariable(code, "f8", (code,))
                coordinate.standard_name = label
                coordinate.long_name = label.title()
                coordinate.units = units
                coordinate.axis = axis
                coordinate[:] = np.round(coords, 2)  # 使用既有 CHM 指数精确到百分之一度的格点中心
            v = ds.createVariable(INDEX, "f4", ("time", "lat", "lon"), fill_value=np.float32(-9999),
                                  zlib=True, complevel=4, shuffle=True, chunksizes=(1, 180, 320))
            v.long_name = LONG_NAME
            v.long_name_zh = CHINESE_NAME
            v.units = UNITS
            v.cell_methods = f"time: {METHOD}"
            v.comment = DEFINITION
            v.missing_value = np.float32(-9999)
            v.actual_range = np.array([np.nanmin(annual), np.nanmax(annual)], dtype=np.float32)
            for year_index, data in enumerate(annual):
                grid = np.full((len(lat), len(lon)), -9999, dtype=np.float32)
                grid.ravel()[valid_cells] = np.where(np.isfinite(data), data, -9999)
                v[year_index] = grid
        with nc.Dataset(temporary) as ds:
            if ds[INDEX].shape != (len(years), len(lat), len(lon)):
                raise ValueError("输出维度错误")
            for j, values in enumerate(annual):
                readback = ds[INDEX][j].filled(np.nan).ravel()[valid_cells]
                np.testing.assert_array_equal(readback, np.asarray(values, dtype=np.float32))
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def fit_reference(root, grid, scratch):
    """按需逐个变量拟合，避免把两份 30 年逐日序列同时留在内存中。"""
    ref_dates = np.arange("1961-01-01", "1991-01-01", dtype="datetime64[D]")
    table = window_indices(ref_dates)
    fitted = {}
    for source, needs in REFERENCE.items():
        print(f"正在拟合 {source} 1961—1990 年阈值", flush=True)
        dtype = np.float64 if source == "PRE" else np.float32
        reference = np.empty((len(grid[2]), len(ref_dates)), dtype=dtype)
        pos = 0
        for year, dates, daily in read_years(root, source, 1961, 1990, grid, scratch):
            np.testing.assert_array_equal(dates, ref_dates[pos:pos+len(dates)])
            reference[:, pos:pos+len(dates)] = daily.T
            pos += len(dates)
            del daily
        if pos != len(ref_dates):
            raise RuntimeError(f"{source} 基准期不完整")
        if source == "PRE":
            fitted["PRE90"] = wet_quantiles(reference)
        else:
            low, high = temperature_quantiles(reference, table)
            for pct in needs:
                fitted[source+str(pct)] = np.ascontiguousarray((low if pct == 10 else high).T)
            del low, high
        del reference
    return fitted


def count_days(daily, slots, fitted, step=32):
    """同时满足两个条件的日期逐日计数。完整资料中无事件为 0。"""
    n = len(slots)
    ncell = daily[SOURCES[0]].shape[1]
    count = np.zeros(ncell, dtype=np.int32)
    complete = np.ones(ncell, dtype=bool)
    for i in range(0, n, step):
        section = slice(i, min(i + step, n))
        data = {k: daily[k][section] for k in SOURCES}
        q = {k: (v[slots[section]] if v.ndim == 2 else v) for k,v in fitted.items()}
        for values in data.values():
            complete &= np.isfinite(values).all(axis=0)
        for threshold in q.values():
            complete &= (np.isfinite(threshold).all(axis=0) if threshold.ndim == 2 else np.isfinite(threshold))
        count += event_mask(data, q).sum(axis=0, dtype=np.int32)
    return np.where(complete, count, np.nan).astype(np.float32)


def calculate(root, destination, scratch=None):
    grid = grid_definition(root, scratch)
    lat, lon, cells = grid
    fitted = fit_reference(root, grid, scratch)
    annual = np.full((2026 - FIRST_YEAR, len(cells)), np.nan, dtype=np.float32)
    streams = [read_years(root, src, FIRST_YEAR, 2025, grid, scratch) for src in SOURCES]
    for pair in zip(*streams, strict=True):
        year, dates, _ = pair[0]
        for yr, labels, _ in pair[1:]:
            if yr != year or not np.array_equal(labels, dates):
                raise RuntimeError(f"{year} 年两个输入日期不一致")
        daily = {src: record[2] for src, record in zip(SOURCES, pair)}
        annual[year-FIRST_YEAR] = count_days(daily, calendar_slots(dates), fitted)
        print(f"{INDEX} {year} 年计算完成", flush=True)
    save_annual(destination, annual, lat, lon, cells)
    print(f"已保存 {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("E:/Data/CHM/download"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--scratch", type=Path, default=None)
    options = parser.parse_args()
    if options.scratch is not None:
        options.scratch.mkdir(parents=True, exist_ok=True)
    calculate(options.input_dir, options.output_dir / OUTPUT_NAME, options.scratch)
