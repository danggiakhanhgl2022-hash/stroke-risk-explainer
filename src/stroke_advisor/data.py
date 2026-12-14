"""Giai đoạn 0 - Nạp và chia dữ liệu.

Bộ dữ liệu đang dùng ``data/processed/national.parquet`` (``config.DATASET_PATH``) do :mod:`stroke_advisor.national`
dựng từ hai nguồn công khai: dữ liệu toàn quốc hằng năm của khảo sát CDC BRFSS (hồ sơ cá nhân, mọi bang và vùng
lãnh thổ) và mạng quan trắc EPA AQS (môi trường trung bình của bang nơi người đó sống). Bộ SMART cũ theo vùng đô thị
(``config.SMART_DATASET_PATH``) do :mod:`stroke_advisor.sources` dựng. Cách chia dữ liệu trả lời đúng hai câu hỏi
mà một doanh nghiệp sẽ hỏi trước khi dùng mô hình:

* **Dùng được ở nơi khác không?** Kiểm định chéo chia fold theo *bang* (GroupKFold; cột ``cbsa`` chứa mã bang):
  mỗi fold chấm điểm trên những bang mô hình chưa từng thấy, nên yếu tố môi trường không thể "nhớ mặt" từng bang.
* **Dùng được cho năm sau không?** Toàn bộ khảo sát năm 2025 được cất riêng: không mô hình nào học trên nó, luật
  chọn mô hình và hai ngưỡng không đọc nó. Nó được chấm cho mọi ứng viên để đối chiếu và làm mốc hiển thị (xem
  ``training.LADDER_AMENDMENT`` về một lần sửa luật làm sau khi đã in kết quả năm này).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .schema import FEATURE_NAMES, GROUP_COLUMN, TARGET, YEAR_COLUMN, coerce_frame


def load_dataset(path: Path | str = config.DATASET_PATH) -> pd.DataFrame:
    """Bộ dữ liệu đã ghép (mọi năm). Cột ``x_*`` chỉ dùng cho phân tích độ nhạy và kiểm tra công bằng."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path}. {config.BUILD_DATASET_HINT}")
    return pd.read_parquet(path)


def quality_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Bảng chất lượng dữ liệu: kiểu, số giá trị thiếu, số giá trị khác nhau."""
    report = pd.DataFrame(
        {
            "dtype": frame.dtypes.astype(str),
            "missing_count": frame.isna().sum(),
            "missing_percent": (frame.isna().mean() * 100).round(2),
            "n_unique": frame.nunique(dropna=False),
        }
    )
    report.index.name = "column"
    return report


@dataclass(frozen=True)
class Split:
    """Một phần dữ liệu: đặc trưng đúng lược đồ, nhãn, nhóm (bang), năm và các cột phụ."""

    X: pd.DataFrame
    y: pd.Series
    groups: np.ndarray
    year: np.ndarray
    extra: pd.DataFrame      # trọng số khảo sát + các cột x_* (không bao giờ đưa vào mô hình triển khai)

    def __len__(self) -> int:
        return len(self.y)


def _split(frame: pd.DataFrame) -> Split:
    frame = frame.reset_index(drop=True)
    return Split(
        X=coerce_frame(frame[FEATURE_NAMES]),
        y=frame[TARGET].astype(int),
        groups=frame[GROUP_COLUMN].to_numpy(),
        year=frame[YEAR_COLUMN].to_numpy(),
        extra=frame[[c for c in frame.columns if c == "weight" or c.startswith("x_")]],
    )


def load_splits(path: Path | str = config.DATASET_PATH) -> tuple[Split, Split]:
    """(phát triển 2019-2023, kiểm định ngoài 2025)."""
    dataset = load_dataset(path)
    dev = dataset[dataset[YEAR_COLUMN].isin(config.DEV_YEARS)]
    test = dataset[dataset[YEAR_COLUMN] == config.TEST_YEAR]
    return _split(dev), _split(test)


def load_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Dạng rút gọn (X_dev, X_test, y_dev, y_test) cho các bước chỉ cần đặc trưng và nhãn."""
    dev, test = load_splits()
    return dev.X, test.X, dev.y, test.y
