"""Giai đoạn 0b - Dựng bộ BRFSS toàn quốc 2019-2025 × EPA AQS (môi trường theo bang) -> data/processed/national.parquet.

    python scripts/01b_build_national.py   # cần data/raw/brfss_national/LLCP{năm}XPT.zip và data/raw/epa/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stroke_advisor import national  # noqa: E402

if __name__ == "__main__":
    national.build()
