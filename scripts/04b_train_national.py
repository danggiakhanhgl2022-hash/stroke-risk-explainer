"""Giai đoạn 1b - Học mô hình triển khai trên bộ toàn quốc, không chạy lại Optuna.

Mô hình được chọn là LightGBM ràng buộc đơn điệu theo 3 biến ô nhiễm (``lightgbm_env_monotone``). Bộ tham số là
bộ đã tinh chỉnh ở vòng 2 trên dữ liệu toàn quốc 2019-2023, lưu trong kho mã ở ``reports/tables/best_params.json``
(bản gốc của vòng 2 nằm ở ``../_tmp/national/round2_results.json``, khoá ``params_tuned``, chỉ có trên máy tác giả;
hai bản trùng nhau từng số). Bộ tham số được ghi vào bộ lưu đệm trước để ``training.run`` dùng lại thay vì tinh
chỉnh lần nữa. Kịch bản này GHI ĐÈ ``models/prediction_engine.joblib``; không có chế độ ``--fast``.

    python scripts/04b_train_national.py
"""
import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stroke_advisor import config, training  # noqa: E402
from stroke_advisor.modeling import MODEL_SPECS  # noqa: E402

KEY = "lightgbm_env_monotone"
PARAMS = ROOT / "reports" / "tables" / "best_params.json"

if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit(f"Kịch bản này không nhận tham số (nhận được {sys.argv[1:]}); nó học lại và ghi đè mô hình triển khai.")
    params = json.loads(PARAMS.read_text(encoding="utf-8"))[KEY]
    dev, _test, _folds = training._load(False, print)
    spec = MODEL_SPECS[KEY]
    training.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"stamp": training._fingerprint(dev, False), "trials": spec.trials, "sampler_seed": None,
                 "params": params, "best": 0.1584}, training.CACHE_DIR / f"{KEY}.tuned.joblib")
    print(f"Đã ghi tham số vòng 2 vào bộ lưu đệm: {params}", flush=True)
    training.run(models=[KEY])
