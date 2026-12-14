"""Dựng bộ BRFSS toàn quốc (LLCP 2019/2021/2023/2025) với đúng các đặc trưng của lược đồ 2.0.

Khác bộ SMART (chỉ vùng đô thị, môi trường gắn theo vùng đô thị): bộ toàn quốc có nông thôn và mọi bang, nhưng tệp
công khai không có mã vùng đô thị, nên 5 số đo môi trường được gắn ở cấp BANG, trong 3 năm liền trước khảo
sát: PM2.5, ozone, NO2 và nhiệt độ là trung bình các trạm của bang; tỉ lệ ngày AQI trên 100 là trung bình các vùng
CBSA của bang (vùng trải nhiều bang tính cho bang ghi đầu tiên). Cột ``cbsa`` trong bộ này chứa mã FIPS của bang:
đó là đơn vị chia fold khi kiểm định chéo (không phải CBSA). Đọc từng năm, xoá tệp XPT giải nén ngay sau khi đọc để giữ RAM và ổ đĩa nhẹ.

    python scripts/01b_build_national.py   -> data/processed/national.parquet
"""
from __future__ import annotations

import shutil
import zipfile

import numpy as np
import pandas as pd

from . import config
from .sources import (
    _MONITOR_COLUMNS, _YEAR_VARIABLES, EXPOSURE_WINDOW, ENVIRONMENT, RAW_EPA, REQUIRED, YEARS,
    _read_zip_csv, _yes_no,
)

RAW_NATIONAL = config.DATA_DIR / "raw" / "brfss_national"
NATIONAL_PATH = config.PROCESSED_DIR / "national.parquet"
ENVIRONMENT_BY_STATE_PATH = config.PROCESSED_DIR / "environment_by_state.csv"

COMMON = ["CVDSTRK3", "_AGE80", "_SEX", "_BMI5", "DIABETE4", "CVDINFR4", "CVDCRHD4", "CHCKDNY2", "ADDEPEV3",
          "_SMOKER3", "EXERANY2", "EMPLOY1", "_RACE", "_STATE", "_URBSTAT", "_METSTAT", "_LLCPWT"]
FIPS = {1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC", 12: "FL", 13: "GA",
        15: "HI", 16: "ID", 17: "IL", 18: "IN", 19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA",
        26: "MI", 27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY",
        37: "NC", 38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC", 46: "SD", 47: "TN", 48: "TX",
        49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV", 55: "WI", 56: "WY", 66: "GU", 72: "PR", 78: "VI"}
ABBR = {v: k for k, v in FIPS.items()}


def load_year(year: int) -> pd.DataFrame:
    """Một năm LLCP, đúng lược đồ 2.0 (chưa ghép môi trường)."""
    import pyreadstat

    names = _YEAR_VARIABLES[year]
    folder = RAW_NATIONAL / "x"
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RAW_NATIONAL / f"LLCP{year}XPT.zip") as z:
        member = z.namelist()[0]
        z.extract(member, folder)
    path = folder / member
    try:
        raw, _ = pyreadstat.read_xport(str(path), usecols=COMMON + list(names.values()), encoding="latin1")
    finally:
        path.unlink(missing_ok=True)
    raw.columns = [c.strip() for c in raw.columns]
    out = pd.DataFrame({"year": np.full(len(raw), year, dtype=np.int16)})
    out["cbsa"] = raw["_STATE"].astype(int).to_numpy()  # mã FIPS của bang: đơn vị fold (xem chú thích đầu tệp)
    out["state"] = out["cbsa"]
    out["urban"] = raw["_URBSTAT"].where(raw["_URBSTAT"].isin([1, 2])).to_numpy()   # 1 thành thị, 2 nông thôn
    out["metro"] = raw["_METSTAT"].where(raw["_METSTAT"].isin([1, 2])).to_numpy()   # 1 trong vùng đô thị, 2 ngoài
    out["weight"] = raw["_LLCPWT"].astype("float32").to_numpy()
    out["stroke"] = _yes_no(raw["CVDSTRK3"]).to_numpy()
    out["age"] = raw["_AGE80"].to_numpy()
    out["gender"] = raw["_SEX"].map({1.0: "Male", 2.0: "Female"}).to_numpy()
    out["bmi"] = (raw["_BMI5"] / 100).round(1).to_numpy()
    out["hypertension"] = raw[names["bp"]].map({1.0: 1.0, 2.0: 0.0, 3.0: 0.0, 4.0: 0.0}).to_numpy()
    out["high_cholesterol"] = raw[names["chol"]].map({1.0: "yes", 2.0: "no"}).fillna("Unknown").to_numpy()
    out["diabetes"] = raw["DIABETE4"].map({1.0: "yes", 4.0: "prediabetes", 2.0: "no", 3.0: "no"}).to_numpy()
    out["heart_attack"] = _yes_no(raw["CVDINFR4"]).to_numpy()
    out["coronary_disease"] = _yes_no(raw["CVDCRHD4"]).to_numpy()
    out["kidney_disease"] = _yes_no(raw["CHCKDNY2"]).to_numpy()
    out["copd"] = _yes_no(raw[names["copd"]]).to_numpy()
    out["depression"] = _yes_no(raw["ADDEPEV3"]).to_numpy()
    out["smoking_status"] = raw["_SMOKER3"].map(
        {1.0: "smokes", 2.0: "smokes", 3.0: "formerly smoked", 4.0: "never smoked"}).fillna("Unknown").to_numpy()
    out["heavy_drinking"] = raw[names["heavy"]].map({1.0: "no", 2.0: "yes"}).fillna("Unknown").to_numpy()
    out["physical_activity"] = raw["EXERANY2"].map({1.0: "yes", 2.0: "no"}).fillna("Unknown").to_numpy()
    out["x_employment"] = raw["EMPLOY1"].where(raw["EMPLOY1"].between(1, 8)).to_numpy()
    out["x_race"] = raw["_RACE"].where(raw["_RACE"].between(1, 8)).to_numpy()
    del raw
    return out[out["stroke"].notna()].dropna(subset=REQUIRED)


def _state_site_means(monitors: pd.DataFrame, code: int, standard: str | None) -> pd.Series:
    rows = monitors[(monitors["Parameter Code"] == code) & (monitors["Observation Percent"] >= 50)]
    if standard is not None:
        rows = rows[rows["Pollutant Standard"] == standard]
    rows = rows[rows["Event Type"].isin(["No Events", "Events Included"])]
    site = rows.groupby(["State Code", "County Code", "Site Num"])["Arithmetic Mean"].mean()
    return site.groupby("State Code").mean()


def state_environment_year(year: int) -> pd.DataFrame:
    """Số đo môi trường trung bình của từng bang trong một năm (EPA AQS)."""
    monitors = _read_zip_csv(RAW_EPA / f"annual_conc_by_monitor_{year}.zip", usecols=_MONITOR_COLUMNS)
    monitors = monitors[pd.to_numeric(monitors["State Code"], errors="coerce").notna()]
    monitors["State Code"] = monitors["State Code"].astype(int)
    table = pd.DataFrame({
        "pm25": _state_site_means(monitors, 88101, "PM25 Annual 2012"),
        "ozone": _state_site_means(monitors, 44201, "Ozone 8-hour 2015") * 1000,
        "no2": _state_site_means(monitors, 42602, "NO2 Annual 1971"),
        "temperature": (_state_site_means(monitors, 62101, None) - 32) * 5 / 9,
    })
    aqi = _read_zip_csv(RAW_EPA / f"annual_aqi_by_cbsa_{year}.zip")
    aqi = aqi[aqi["Days with AQI"] >= 180]
    bad = aqi[["Unhealthy for Sensitive Groups Days", "Unhealthy Days", "Very Unhealthy Days", "Hazardous Days"]].sum(axis=1)
    state = aqi["CBSA"].str.extract(r",\s*([A-Z]{2})")[0].map(ABBR)
    table["unhealthy_days"] = (bad / aqi["Days with AQI"] * 100).groupby(state).mean()
    table.index.name = "state"
    table["year"] = year
    return table.reset_index()


def state_environment(years=(2019, 2021, 2023, 2025)) -> pd.DataFrame:
    """Môi trường của từng bang cho mỗi năm khảo sát: trung bình ``EXPOSURE_WINDOW`` năm liền trước."""
    needed = sorted({y - k for y in years for k in range(1, EXPOSURE_WINDOW + 1)})
    annual = pd.concat([state_environment_year(y) for y in needed], ignore_index=True)
    frames = []
    for survey in years:
        window = annual[annual["year"].between(survey - EXPOSURE_WINDOW, survey - 1)]
        mean = window.groupby("state")[ENVIRONMENT].mean()
        mean["survey_year"] = survey
        frames.append(mean.reset_index())
    return pd.concat(frames, ignore_index=True)


def build(cleanup: bool = True, log=print) -> pd.DataFrame:
    """Dựng ``data/processed/national.parquet`` và bảng môi trường theo bang; trả về bộ dữ liệu."""
    config.ensure_dirs()
    env = state_environment()
    env.to_csv(ENVIRONMENT_BY_STATE_PATH, index=False)
    log(f"môi trường theo bang: {len(env)} dòng, thiếu PM2.5 ở {int(env['pm25'].isna().sum())} dòng")
    parts = []
    for year in YEARS:
        frame = load_year(year)
        frame = frame.merge(env[env["survey_year"] == year].drop(columns="survey_year"), on="state", how="left")
        log(f"{year}: {len(frame):,} hồ sơ, {int(frame['stroke'].sum()):,} ca, nông thôn {int((frame['urban'] == 2).sum()):,}")
        parts.append(frame)
    data = pd.concat(parts, ignore_index=True)
    for name in ("stroke", "hypertension", "heart_attack", "coronary_disease", "kidney_disease", "copd", "depression", "age"):
        data[name] = data[name].astype("int8")
    for name in ("bmi", "urban", "metro", "x_employment", "x_race", "cbsa", "state", *ENVIRONMENT):
        data[name] = data[name].astype("float32")
    data["cbsa"] = data["cbsa"].astype("int16")
    data["state"] = data["state"].astype("int16")
    for name in ("gender", "high_cholesterol", "diabetes", "smoking_status", "heavy_drinking", "physical_activity"):
        data[name] = data[name].astype("category")
    data.to_parquet(NATIONAL_PATH, index=False, compression="zstd")
    if cleanup:
        shutil.rmtree(RAW_NATIONAL / "x", ignore_errors=True)
    log(f"xong: {len(data):,} hồ sơ, {int(data['stroke'].sum()):,} ca -> {NATIONAL_PATH.name}")
    return data
