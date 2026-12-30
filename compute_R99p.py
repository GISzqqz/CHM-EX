# -*- coding: utf-8 -*-
"""CHM 年尺度 R99p（极强降水量），1960—2025 年，0.1°，单位 mm。

直接运行 python compute_R99p.py 即可。依赖 Python 3.10+、numpy>=1.22、netCDF4。
默认从 E:/Data/CHM/download 读取 CHM 原始日值，输出到脚本所在目录。
可通过 --input-dir、--output-dir 和 --scratch 分别指定原始数据根目录、输出目录和临时目录。
运行完成并通过回读检查后更新同名 NC。原始输入文件只读。
计算依据为 Peng 等（2026）表 1 和方法部分，https://doi.org/10.1038/s41597-026-08312-x 。
Sum of daily precipitation strictly above the 99th percentile of baseline wet days. Missing in years without exceedances.
"""
import argparse
import datetime as dt
import re
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import netCDF4 as nc
import numpy as np


INDEX = 'R99p'
CHINESE_NAME = '极强降水量'
LONG_NAME = 'Extremely wet day precipitation total'
UNITS = 'mm'
METHOD = 'sum'
DEFINITION = 'Sum of daily precipitation strictly above the 99th percentile of baseline wet days. Missing in years without exceedances.'
FIRST_YEAR = 1960
SOURCES = ['PRE']
OUTPUT_NAME = "CHM_ETCCDI_R99p_0.1_annual_1960_2025.nc"
ATTRS = {'Title': 'CHM_ETCCDI: Extremely wet day precipitation total (R99p) for mainland China',
 'title': 'CHM_ETCCDI: Extremely wet day precipitation total (R99p) for mainland China',
 'Conventions': 'CF-1.10',
 'Summary': 'Annual R99p derived from CHM_PRE V2.1.1 on the native 0.1 degree CHM grid. Sum of daily '
            'precipitation strictly above the 99th percentile of baseline wet days. Missing in years without '
            'exceedances.',
 'Time_scale': '1960-01-01 to 2025-12-31',
 'Time_resolution': 'annual',
 'Spatial_extent': '18.00 deg N to 54.00 deg N, 72.00 deg E to 136.00 deg E',
 'Spatial_resolution': '0.1 degree',
 'Version': 'V1.0 (derived product)',
 'Variable name': 'Extremely wet day precipitation total (R99p)',
 'Id': 'CHM_ETCCDI/R99p',
 'Keywords': 'CHM, ETCCDI, China, annual, climate extremes, R99p',
 'source': 'CHM_PRE V2.1.1 daily data, https://doi.org/10.5281/zenodo.20378336',
 'Source_institution': 'Beijing Normal University, Faculty of Geographical Science',
 'Reference1': 'https://doi.org/10.5281/zenodo.20378336',
 'Reference2': 'Peng et al. (2026), ERA5-EX methods and Table 1, https://doi.org/10.1038/s41597-026-08312-x',
 'Reference3': 'Hu et al. (2025), CHM_PRE, https://doi.org/10.5194/essd-17-3987-2025',
 'Software': 'Python, NumPy, netCDF4',
 'Index_definition': 'Sum of daily precipitation strictly above the 99th percentile of baseline wet days. '
                     'Missing in years without exceedances.',
 'Missing_data': '_FillValue = -9999 outside the source grid mask or with incomplete daily coverage in the '
                 'calendar year. Also missing for years without threshold exceedances or for undefined '
                 'thresholds, following ERA5-EX.',
 'Time_aggregation': 'Calendar years (January 1 through December 31). Dates mark the beginning of each year.',
 'Processing': 'Grid cells processed independently, without spatial resampling. Derived from daily CHM data.',
 'Reference_period': '1961-01-01 to 1990-12-31',
 'Percentile_method': 'Linear interpolation (Hyndman and Fan type 7), fixed thresholds without in-base '
                      'bootstrap.',
 'Percentile_sample': 'All wet days (daily precipitation >= 1 mm) during 1961-1990 at each grid cell.'}


def compute_year(daily, threshold):
    """输入矩阵为（时间，格点），返回当年各格点的极强降水量。"""
    exceedance = daily > threshold
    totals = np.sum(daily, where=exceedance, axis=0, dtype=np.float64)
    # 按 ERA5-EX 约定，无超阈日时记为缺测。
    return np.where(exceedance.any(axis=0), totals, np.nan)


@contextmanager
def open_member(path, scratch):
    """逐包解压，使用完一个时段即释放对应的临时文件。"""
    if path.suffix.lower() == ".nc":
        with nc.Dataset(path) as ds:
            yield ds
        return
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        source = Path(folder) / "daily.nc"
        with zipfile.ZipFile(path) as archive:
            member, = [info for info in archive.infolist() if info.filename.lower().endswith(".nc")]
            with archive.open(member) as compressed, source.open("wb") as output:
                shutil.copyfileobj(compressed, output, 4 * 1024**2)
        with nc.Dataset(source) as ds:
            yield ds


def source_files(root, source, start, end):
    folder = root / f"CHM_{source}"
    if source == "PRE":
        for year in range(start, end + 1):
            yield folder / f"CHM_PRE_V2_daily_{year}.nc"
    else:
        for path in sorted(folder.glob(f"CHM_{source}_*.zip")):
            period = re.fullmatch(r"CHM_\w+?_(\d{4})_(\d{4})(?:_EBK)?\.zip", path.name)
            if period and int(period[2]) >= start and int(period[1]) <= end:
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


def reference_threshold(root, grid, scratch):
    """基准期为 1961—1990 年。分位数采用线性插值，不做基准期自助校正。"""
    dates = np.arange("1961-01-01", "1991-01-01", dtype="datetime64[D]")
    n_cells = len(grid[2])
    dtype = np.float64 if SOURCES[0] == "PRE" else np.float32
    # 逐年载入基准期，减少峰值内存。
    reference = np.empty((len(dates), n_cells), dtype=dtype)
    offset = 0
    for year, calendar, data in read_years(root, SOURCES[0], 1961, 1990, grid, scratch):
        reference[offset:offset+len(data)] = data
        offset += len(data)
    if offset != len(dates):
        raise ValueError("基准期日期不完整")
    return fit_threshold(reference, dates)


def fit_threshold(reference, dates):
    """汇总每格点基准期全部湿日，取第 99 百分位。"""
    threshold = np.full(reference.shape[1], np.nan)
    for cell in range(reference.shape[1]):
        series = reference[:, cell]
        wet = series[series >= 1.0]
        if wet.size:
            threshold[cell] = np.percentile(wet, 99, method="linear")
    return threshold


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
            ds.history = f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} Annual {INDEX} calculated from daily CHM data."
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
                coordinate[:] = coords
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


def calculate(root, destination, scratch=None):
    grid = grid_definition(root, scratch)
    lat, lon, valid = grid
    annual = np.full((2026 - FIRST_YEAR, len(valid)), np.nan, dtype=np.float32)
    print("正在计算 1961—1990 年各格点的参考阈值……", flush=True)
    threshold = reference_threshold(root, grid, scratch)
    for year, dates, daily in read_years(root, SOURCES[0], FIRST_YEAR, 2025, grid, scratch):
        complete = np.isfinite(daily).all(axis=0)
        result = compute_year(daily, threshold)
        annual[year - FIRST_YEAR] = np.where(complete, result, np.nan)
        print(f"{INDEX}  {year} 年完成", flush=True)
    save_annual(destination, annual, lat, lon, valid)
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
