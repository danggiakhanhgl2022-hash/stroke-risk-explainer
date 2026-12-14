"""Phân tích độ nhạy chạy được trên bộ dữ liệu toàn quốc: tập biến thiếu cột bị bỏ qua và được ghi lại.

Không huấn luyện mô hình nào: chỉ kiểm phần quyết định tập biến nào chạy được và biến hiệu chỉnh nào có mặt.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stroke_advisor import sensitivity
from stroke_advisor.data import Split
from stroke_advisor.schema import FEATURE_NAMES

# Cột của data/processed/national.parquet sau khi nạp: 19 đặc trưng + trọng số + hai cột phụ duy nhất của bộ toàn quốc.
NATIONAL_COLUMNS = [*FEATURE_NAMES, "weight", "x_employment", "x_race"]


def _all_columns() -> set[str]:
    return {name for spec in sensitivity.FEATURE_SETS for name in spec.columns} | {"weight"}


def test_national_data_keeps_only_the_sets_whose_columns_exist():
    runnable, skipped = sensitivity.runnable_sets(NATIONAL_COLUMNS)

    assert [spec.key for spec in runnable] == ["individual", sensitivity.REFERENCE_SET]
    assert [item["key"] for item in skipped] == ["other_conditions", "ses", "medication", "consequences"]
    by_key = {item["key"]: item for item in skipped}
    assert by_key["ses"]["missing"] == ["x_education", "x_married", "x_owns_home"]   # x_race, x_employment có mặt
    assert by_key["medication"]["missing"] == ["x_bp_medication", "x_chol_medication"]
    assert all(item["feature_set"] for item in skipped)       # có nhãn để in và ghi vào báo cáo


def test_nothing_is_skipped_when_every_column_exists():
    runnable, skipped = sensitivity.runnable_sets(_all_columns())

    assert [spec.key for spec in runnable] == [spec.key for spec in sensitivity.FEATURE_SETS]
    assert skipped == []


def test_missing_a_column_of_the_deployed_set_stops_the_run_instead_of_skipping_it():
    columns = [name for name in NATIONAL_COLUMNS if name != "pm25"]

    with pytest.raises(ValueError, match="pm25"):
        sensitivity.runnable_sets(columns)


def _split(extra_columns: list[str]) -> Split:
    n = 4
    X = pd.DataFrame({name: np.zeros(n) for name in FEATURE_NAMES})
    extra = pd.DataFrame({name: np.ones(n) for name in extra_columns})
    return Split(X=X, y=pd.Series(np.zeros(n, dtype=int)), groups=np.arange(n), year=np.full(n, 2019), extra=extra)


def test_regression_adjusts_only_for_confounders_the_data_has():
    national = _split(["weight", "x_employment", "x_race"])
    smart = _split(["weight", "x_education", "x_race", "x_owns_home", "x_employment"])

    assert sensitivity.available_confounders(national) == ["x_race"]
    assert sensitivity.available_confounders(smart) == sensitivity.SES_CONFOUNDERS
    assert set(sensitivity.split_columns(national)) == set(NATIONAL_COLUMNS)


def test_report_says_plainly_when_no_excluded_set_could_run():
    only_runnable = pd.DataFrame([
        {"key": "individual", "feature_set": "Chỉ yếu tố cá nhân (14 biến)", "verdict": "Đối chứng"},
        {"key": "deployed", "feature_set": "Cá nhân + môi trường (19 biến)", "verdict": "Triển khai"},
    ]).set_index("key")

    sentence = sensitivity._excluded_sentence(only_runnable)

    assert "chưa có con số" in sentence
    assert "Nâng điểm số" not in sentence and "Không đổi đáng kể" not in sentence
