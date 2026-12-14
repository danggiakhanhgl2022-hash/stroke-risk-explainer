"""Giai đoạn 8c - So với mức đã công bố: cùng dữ liệu, cùng cách chấm, đổi tập biến rồi đổi cách làm.

Các bài đã công bố về dự đoán đột quỵ trên BRFSS báo điểm cao hơn dự án này. Điểm cao hơn có thể đến từ ba nơi:
thuật toán tốt hơn, thông tin nhiều hơn, hoặc cách chấm dễ hơn. Kịch bản này tách ba thứ đó ra trên CÙNG dữ liệu
phát triển (BRFSS toàn quốc 2019, 2021, 2023; 1.249.085 hồ sơ):

  Phần A - bậc thang thông tin. Giữ thuật toán và cách chấm của dự án (LightGBM, 5 fold theo bang, tỉ lệ ca
    thật), chỉ đổi tập biến: 19 đầu vào; thêm cả nhóm A (đầu vào hợp lệ khác); thêm nhóm B (hậu quả của đột quỵ);
    thêm nhóm C (hoàn cảnh); thêm M, D; và "tất cả" - mọi biến của bảng hỏi. Tập "tất cả" là mốc trên của mọi mô
    hình BRFSS chấm đúng cách.
  Phần B - đúng tập biến của các bộ dữ liệu mà các bài đã công bố hay dùng (không thêm bớt), chấm theo cách của
    dự án.
  Phần C - bậc thang cách làm. Giữ một tập biến đã công bố, đổi dần cách chia và cách lấy mẫu lại, từ cách đúng
    tới các cách sai hay gặp. Các cách sai mang tên bắt đầu bằng SAI_.

LUẬT VIẾT TRƯỚC KHI CHẠY (không sửa sau khi thấy kết quả):
  1. Mọi mô hình ở đây là MỐC SO SÁNH, không phải ứng viên triển khai. Tập biến có nhóm B, M, C, D, S, G, O không
     bao giờ thành mô hình triển khai (luật 3 của 08b). Tập "19 + nhóm A" chỉ cho biết trần của đầu vào hợp lệ;
     muốn đổi mô hình triển khai vẫn phải qua luật ba điều kiện và quyết định của người dùng.
  2. Phần A và B chấm bằng dự đoán ngoài fold trên 5 fold theo bang, ở tỉ lệ ca thật, so với mô hình triển khai
     bằng 500 lần lấy mẫu lại theo bang - đúng như vòng 1 và 2.
  3. Tập có nhiều biến được chạy thêm một cấu hình cây lớn hơn ("large"); báo cả hai và lấy số cao hơn làm mốc.
     Việc chọn này có lợi cho các mốc, không có lợi cho mô hình triển khai: cố ý, vì đây là mốc trên.
  4. Phần C chạy trên một mẫu ngẫu nhiên 300.000 hồ sơ (cố định hạt giống) để các cách lấy mẫu lại chạy được trong
     vài phút. Cách đúng và cách sai dùng cùng mẫu, cùng thuật toán, cùng tham số. Trước khi học, mã "không biết /
     từ chối" được đổi thành ô trống rồi điền trung vị, mã "không có ngày nào" đổi thành 0, như các bộ dữ liệu
     đã công bố đã làm sẵn. Phần A và B giữ mã gốc của CDC như lượt sàng 08b (cây quyết định tự tách được).
  5. Năm 2025 không được đọc ở đây.

    python scripts/08c_published_level.py            # chạy tiếp từ bộ lưu đệm ../_tmp/round3
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location("screen_variables", Path(__file__).with_name("08b_screen_variables.py"))
s8 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = s8          # để tiến trình con tìm lại được các hàm của 08b
_spec.loader.exec_module(s8)

ROOT, CACHE, WORK = s8.ROOT, s8.CACHE, s8.WORK
SCREEN = ROOT / "reports" / "tables" / "round3_variable_screen.json"
OUT = ROOT / "reports" / "tables" / "round3_published_level.json"
POOL = int(os.getenv("STROKE_ADVISOR_POOL") or 5)          # số mô hình học cùng lúc
THREADS = int(os.getenv("STROKE_ADVISOR_THREADS") or 3)    # số luồng của mỗi mô hình
SUBSAMPLE = 300_000                                        # phần C
LARGE = {"n_estimators": 1200, "learning_rate": 0.03, "num_leaves": 48, "min_child_samples": 200,
         "subsample": 0.8, "colsample_bytree": 0.4, "reg_lambda": 5.0}

# Phần B. Tên cột của hai bộ dữ liệu Kaggle dựng từ BRFSS -> biến tương ứng trong tệp LLCP (tên chung của
# 08_wide_data.py). Hai bộ này là nguồn của phần lớn bài "dự đoán bằng học máy trên BRFSS" (xem docs/06 mục 8).
PUBLISHED: dict[str, dict] = {
    "kaggle_2015_health_indicators": {
        "source": "Heart Disease Health Indicators Dataset (BRFSS 2015), 21 biến dự báo khi lấy đột quỵ làm nhãn",
        "columns": {"HighBP": "_RFHYPE", "HighChol": "TOLDHI", "CholCheck": "_CHOLCH", "BMI": "_BMI5",
                    "Smoker": "SMOKE100", "HeartDiseaseorAttack": "_MICHD", "Diabetes": "DIABETE4",
                    "PhysActivity": "_TOTINDA", "Fruits": "_FRTLT1A", "Veggies": "_VEGLT1A",
                    "HvyAlcoholConsump": "_RFDRHV", "AnyHealthcare": "HLTHPLN", "NoDocbcCost": "MEDCOST",
                    "GenHlth": "GENHLTH", "MentHlth": "MENTHLTH", "PhysHlth": "PHYSHLTH", "DiffWalk": "DIFFWALK",
                    "Sex": "_SEX", "Age": "_AGEG5YR", "Education": "EDUCA", "Income": "INCOME"},
        "note": "Fruits và Veggies không được hỏi năm 2023 (để trống); bảng mã thu nhập đổi từ năm 2021.",
    },
    "kaggle_2020_key_indicators": {
        "source": "Personal Key Indicators of Heart Disease (BRFSS 2020), 17 biến dự báo khi lấy đột quỵ làm nhãn",
        "columns": {"BMI": "_BMI5", "Smoking": "SMOKE100", "AlcoholDrinking": "_RFDRHV", "HeartDisease": "_MICHD",
                    "PhysicalHealth": "PHYSHLTH", "MentalHealth": "MENTHLTH", "DiffWalking": "DIFFWALK",
                    "Sex": "_SEX", "AgeCategory": "_AGEG5YR", "Race": "_IMPRACE", "Diabetic": "DIABETE4",
                    "PhysicalActivity": "EXERANY2", "GenHealth": "GENHLTH", "Asthma": "ASTHMA3",
                    "KidneyDisease": "CHCKDNY2", "SkinCancer": "CHCSCNC"},
        "note": "SleepTime không có: BRFSS không hỏi giờ ngủ trong các năm 2019, 2021, 2023.",
    },
}
PROTOCOL_SET = "kaggle_2015_health_indicators"
# Phần C: mã "không biết / từ chối" của từng biến (mặc định 7 và 9) và mã "không có ngày nào" (88 -> 0).
# Bốn biến dưới có 7 và 9 là giá trị thật nên phải khai riêng.
MISSING_CODES = {"PHYSHLTH": (77, 99), "MENTHLTH": (77, 99), "INCOME": (77, 99), "_AGEG5YR": (14,), "_BMI5": ()}
ZERO_CODES = {"PHYSHLTH": 88, "MENTHLTH": 88}
T0 = time.time()


def say(text: str) -> None:
    print(f"[{time.time() - T0:6.0f}s] {text}", flush=True)


def specs() -> dict[str, dict]:
    """Các tập biến của phần A và B: ``base`` = có 19 đầu vào đã tiền xử lý, ``columns`` = biến lấy từ bộ rộng."""
    screen = json.loads(SCREEN.read_text(encoding="utf-8"))
    by_class: dict[str, list[str]] = {}
    for r in screen["results"]:
        if r["name"] not in s8.SYNTHETIC:
            by_class.setdefault(r["class"], []).append(r["name"])
    out = {
        "19+A": {"base": True, "columns": by_class["A"], "what": "19 đầu vào + mọi biến nhóm A (đầu vào hợp lệ khác)"},
        "19+B": {"base": True, "columns": by_class["B"], "what": "19 đầu vào + nhóm B (tình trạng hiện tại, có thể là hậu quả)"},
        "19+B2": {"base": True, "columns": ["GENHLTH", "DIFFWALK"], "what": "19 đầu vào + sức khỏe tự đánh giá + khó đi lại"},
        "19+C": {"base": True, "columns": by_class["C"], "what": "19 đầu vào + nhóm C (hoàn cảnh kinh tế xã hội, nhân khẩu)"},
        "19+M": {"base": True, "columns": by_class["M"], "what": "19 đầu vào + nhóm M (thuốc, chăm sóc sau chẩn đoán)"},
        "19+D": {"base": True, "columns": by_class["D"], "what": "19 đầu vào + nhóm D (dùng dịch vụ y tế)"},
        "19+all": {"base": True, "columns": sorted(n for c, names in by_class.items() if c != "N" for n in names),
                   "what": "19 đầu vào + mọi biến của bảng hỏi đã sàng (mốc trên của BRFSS)"},
    }
    for name, spec in PUBLISHED.items():
        out[name] = {"base": False, "columns": list(spec["columns"].values()), "what": spec["source"]}
    return out


def variants(spec: dict) -> list[str]:
    return ["deployed", "large"] if (len(spec["columns"]) >= 15 or not spec["base"]) else ["deployed"]


# --- Tiến trình con ---------------------------------------------------------------------------------------------
def _matrix(spec: dict, rows: np.ndarray, k: int) -> np.ndarray:
    s = s8._state()
    base = s["base"][k][rows] if spec["base"] else np.empty((len(rows), 0), dtype=np.float32)
    out = np.empty((len(rows), base.shape[1] + len(spec["columns"])), dtype=np.float32)
    out[:, :base.shape[1]] = base
    for j, name in enumerate(spec["columns"]):
        out[:, base.shape[1] + j] = np.asarray(s["wide"][:, s["index"][name]])[rows]
    return out


def _clean(name: str, values: np.ndarray) -> np.ndarray:
    out = values.astype(np.float32, copy=True)
    out[np.isin(out, MISSING_CODES.get(name, (7, 9)))] = np.nan
    if name in ZERO_CODES:
        out[out == ZERO_CODES[name]] = 0
    return out


def fit_set(name: str, spec: dict, variant: str, k: int, threads: int) -> tuple[str, str, int, float]:
    path = WORK / "pred" / f"SET_{name}@{variant}__{k}.npy"
    if path.exists():
        return name, variant, k, 0.0
    from lightgbm import LGBMClassifier

    t0 = time.time()
    s = s8._state()
    train, valid = np.flatnonzero(s["fold_of"] != k), np.flatnonzero(s["fold_of"] == k)
    params = s["params"] if variant == "deployed" else LARGE
    extra = {}
    if spec["base"]:   # giữ ba ràng buộc ô nhiễm của mô hình triển khai; biến thêm vào để tự do
        extra = {"monotone_constraints": list(s["mono"]) + [0] * len(spec["columns"]),
                 "monotone_constraints_method": "advanced"}
    model = LGBMClassifier(random_state=s["seed"], n_jobs=threads, verbose=-1, subsample_freq=1, **params, **extra)
    model.fit(_matrix(spec, train, k), s["y"][train])
    pred = model.predict_proba(_matrix(spec, valid, k))[:, 1].astype(np.float32)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, pred)
    tmp.rename(path)
    return name, variant, k, time.time() - t0


def _scores(y: np.ndarray, proba: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    flag = proba >= 0.5
    tp, fp, fn, tn = (int(np.sum(flag & (y == 1))), int(np.sum(flag & (y == 0))),
                      int(np.sum(~flag & (y == 1))), int(np.sum(~flag & (y == 0))))
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"n_test": int(len(y)), "test_prevalence": float(np.mean(y)), "roc_auc": float(roc_auc_score(y, proba)),
            "auc_pr": float(average_precision_score(y, proba)), "accuracy": float((tp + tn) / len(y)),
            "precision": float(precision), "recall": float(recall),
            "f1": float(2 * precision * recall / max(precision + recall, 1e-12))}


def protocol(name: str, learner: str, threads: int) -> dict:
    """Một bậc của phần C: cùng mẫu, cùng tập biến, cùng thuật toán; chỉ khác cách chia và cách lấy mẫu lại."""
    path = WORK / f"protocol_{name}__{learner}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import train_test_split

    t0 = time.time()
    s = s8._state()
    seed = s["seed"]
    rows = np.sort(np.random.default_rng(seed).choice(len(s["y"]), SUBSAMPLE, replace=False))
    columns = list(PUBLISHED[PROTOCOL_SET]["columns"].values())
    X = np.column_stack([_clean(c, np.asarray(s["wide"][:, s["index"][c]])[rows]) for c in columns])
    y, fold = np.asarray(s["y"][rows]).astype(int), s["fold_of"][rows]
    X = SimpleImputer(strategy="median").fit_transform(X)   # các bài đã công bố dùng bảng đã điền khuyết sẵn

    def split_random(X, y):
        return train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)

    if name == "dung_theo_bang":                       # chia theo bang, học và chấm ở tỉ lệ ca thật
        x_tr, x_te, y_tr, y_te = X[fold != 0], X[fold == 0], y[fold != 0], y[fold == 0]
    elif name == "chia_ngau_nhien":                    # chia ngẫu nhiên 80/20, tỉ lệ ca thật
        x_tr, x_te, y_tr, y_te = split_random(X, y)
    elif name == "smote_chi_tren_phan_hoc":            # đúng: chia trước, SMOTE chỉ phần học, chấm tỉ lệ thật
        x_tr, x_te, y_tr, y_te = split_random(X, y)
        x_tr, y_tr = SMOTE(random_state=seed).fit_resample(x_tr, y_tr)
    elif name == "SAI_giam_mau_roi_moi_chia":          # sai: cân bằng 1:1 cả bộ, rồi mới chia -> chấm trên bộ cân bằng
        x_tr, x_te, y_tr, y_te = split_random(*RandomUnderSampler(random_state=seed).fit_resample(X, y))
    elif name == "SAI_nhan_ban_roi_moi_chia":          # sai: nhân bản ca dương cả bộ, rồi mới chia -> bản sao nằm ở cả hai phía
        x_tr, x_te, y_tr, y_te = split_random(*RandomOverSampler(random_state=seed).fit_resample(X, y))
    elif name == "SAI_smote_roi_moi_chia":             # sai: SMOTE cả bộ, rồi mới chia -> ca tổng hợp nằm ở cả hai phía
        x_tr, x_te, y_tr, y_te = split_random(*SMOTE(random_state=seed).fit_resample(X, y))
    else:
        raise ValueError(name)
    if learner == "random_forest":
        model = RandomForestClassifier(n_estimators=200, n_jobs=threads, random_state=seed)
    else:
        model = LGBMClassifier(random_state=seed, n_jobs=threads, verbose=-1, subsample_freq=1, **s["params"])
    model.fit(x_tr, y_tr)
    result = {"protocol": name, "learner": learner, "n_train": int(len(y_tr)), "train_prevalence": float(np.mean(y_tr)),
              **_scores(np.asarray(y_te), model.predict_proba(x_te)[:, 1]), "seconds": round(time.time() - t0)}
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


PROTOCOLS = ["dung_theo_bang", "chia_ngau_nhien", "smote_chi_tren_phan_hoc", "SAI_giam_mau_roi_moi_chia",
             "SAI_nhan_ban_roi_moi_chia", "SAI_smote_roi_moi_chia"]
LEARNERS = ["random_forest", "lightgbm"]


# --- Tiến trình chính -----------------------------------------------------------------------------------------
def main() -> None:
    if not (WORK / "control_rows.npy").exists():
        raise SystemExit("Chạy scripts/08b_screen_variables.py trước (cần đối chứng và các fold).")
    all_specs = specs()
    meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    missing = sorted({c for spec in all_specs.values() for c in spec["columns"]} - set(meta["index"]))
    if missing:
        raise SystemExit(f"Biến không có trong bộ rộng: {missing}")
    K, fold_of = meta["K"], np.load(WORK / "fold_of.npy")
    tasks = [(name, spec, variant, k, THREADS) for name, spec in sorted(all_specs.items(), key=lambda kv: len(kv[1]["columns"]))
             for variant in variants(spec) for k in range(K)]
    say(f"{len(all_specs)} tập biến, {len(tasks)} lần huấn luyện (phần A, B); {len(PROTOCOLS) * len(LEARNERS)} lần (phần C); "
        f"{POOL} mô hình cùng lúc x {THREADS} luồng")
    with ProcessPoolExecutor(POOL) as pool:
        futures = [pool.submit(protocol, name, learner, THREADS) for name in PROTOCOLS for learner in LEARNERS]
        futures += [pool.submit(fit_set, *task) for task in tasks]
        for future in as_completed(futures):
            r = future.result()
            if isinstance(r, dict):
                say(f"  phần C {r['protocol']:28s} {r['learner']:13s} ROC {r['roc_auc']:.3f} acc {r['accuracy']:.3f} "
                    f"F1 {r['f1']:.3f} (tỉ lệ ca khi chấm {r['test_prevalence']:.3f})")
            elif r[3]:
                say(f"  xong {r[0]}@{r[1]} fold {r[2]} ({r[3]:.0f}s)")

    yv = np.load(WORK / "y.npy").astype(int)
    names = []
    for name, spec in all_specs.items():
        for variant in variants(spec):
            key = f"SET_{name}@{variant}"
            assert s8.assemble(key, fold_of, K), key
            names.append(key)
    say(f"chấm {len(names)} mô hình, {s8.N_BOOT} lần lấy mẫu lại theo bang...")
    with ProcessPoolExecutor(min(POOL * THREADS, len(names))) as pool:
        results = {r["name"]: r for r in pool.map(s8.evaluate_one, names)}
    control = np.load(WORK / "oof_CONTROL.npy").astype(np.float64)
    control_rows = np.load(WORK / "control_rows.npy")
    sets = {"19 (mô hình triển khai)": {"what": "19 đầu vào của mô hình triển khai (đối chứng)", "n_columns": 19, "variant": "deployed",
                                         "auc_pr": float(control_rows[0, 0]), "roc_auc": float(control_rows[0, 1]),
                                         "d_auc_pr": 0.0, "d_roc_auc": 0.0, "extra_cases_per_10k_invited": 0.0,
                                         **{k: v for k, v in _scores(yv, control).items() if k in ("accuracy", "recall", "precision", "f1")}}}
    for name, spec in all_specs.items():
        runs = {variant: results[f"SET_{name}@{variant}"] for variant in variants(spec)}
        best = max(runs, key=lambda v: runs[v]["auc_pr"])
        oof = np.load(WORK / f"oof_SET_{name}@{best}.npy").astype(np.float64)
        sets[name] = {"what": spec["what"], "n_columns": len(spec["columns"]) + (19 if spec["base"] else 0),
                      "columns": spec["columns"], "variant": best,
                      "by_variant": {v: {"auc_pr": r["auc_pr"], "roc_auc": r["roc_auc"]} for v, r in runs.items()},
                      **{k: v for k, v in runs[best].items() if k != "name"},
                      **{k: v for k, v in _scores(yv, oof).items() if k in ("accuracy", "recall", "precision", "f1")}}
    protocols = [protocol(name, learner, THREADS) for name in PROTOCOLS for learner in LEARNERS]
    OUT.write_text(json.dumps({
        "data": {"rows": int(len(yv)), "strokes": int(yv.sum()), "years": [2019, 2021, 2023], "folds": "5 fold theo bang"},
        "large_params": LARGE, "published_sets": PUBLISHED, "sets": sets,
        "protocol_ladder": {"feature_set": PROTOCOL_SET, "subsample": SUBSAMPLE, "results": protocols},
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n{'tập biến':32s} {'số biến':>7s} {'AUC-PR':>7s} {'chênh':>8s} {'ROC-AUC':>8s} {'chênh':>8s} {'ca/10k':>7s} {'acc@0,5':>8s} {'recall@0,5':>10s}")
    for name, r in sets.items():
        print(f"{name:32s} {r['n_columns']:7d} {r['auc_pr']:7.4f} {r['d_auc_pr']:+8.4f} {r['roc_auc']:8.4f} {r['d_roc_auc']:+8.4f} "
              f"{r['extra_cases_per_10k_invited']:+7.1f} {r['accuracy']:8.4f} {r['recall']:10.4f}")
    print(f"\nphần C ({PROTOCOL_SET}, mẫu {SUBSAMPLE:,} hồ sơ):")
    print(f"{'cách làm':28s} {'thuật toán':13s} {'tỉ lệ ca':>8s} {'ROC-AUC':>8s} {'AUC-PR':>7s} {'accuracy':>8s} {'F1':>6s} {'recall':>7s}")
    for r in protocols:
        print(f"{r['protocol']:28s} {r['learner']:13s} {r['test_prevalence']:8.3f} {r['roc_auc']:8.3f} {r['auc_pr']:7.3f} "
              f"{r['accuracy']:8.3f} {r['f1']:6.3f} {r['recall']:7.3f}")
    say(f"-> {OUT}")


if __name__ == "__main__":
    main()
