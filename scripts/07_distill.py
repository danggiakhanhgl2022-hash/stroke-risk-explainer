"""Giai đoạn 7 - Chưng cất mô hình (knowledge distillation), vòng 1.

Câu hỏi: một "thầy" mạnh hơn (ghép nhiều mô hình, hoặc được nhìn thêm biến mà mô hình triển khai không được dùng)
có dạy được "trò" - đúng mô hình đang triển khai, LightGBM ràng buộc 3 biến ô nhiễm, 19 đầu vào, giải thích bằng
TreeSHAP - xếp hạng tốt hơn so với học thẳng từ nhãn 0/1 không?

CHỈ dùng dữ liệu phát triển 2019-2023 và đúng 5 fold theo bang của ``training._load``. Năm 2025 KHÔNG được đọc
điểm số ở đây (xem docs/05: mỗi lần đem ứng viên ra 2025 là một lần rút thăm).

LUẬT VIẾT TRƯỚC KHI CHẠY (không sửa sau khi thấy kết quả):
  Một trò chỉ được coi là "hơn" mô hình triển khai khi CẢ BA điều sau đúng trên dự đoán ngoài fold:
    1. AUC-PR cao hơn đối chứng và khoảng tin cậy 95% (lấy mẫu lại theo bang) không chứa 0;
    2. mời đúng số người đối chứng mời ở ngưỡng tìm 80% số ca thì tìm thêm ÍT NHẤT 10 ca trên 10.000 người mời
       (bài học của lần 13: phải có mức chênh tối thiểu theo đơn vị người dùng hiểu);
    3. con số vẫn khớp thực tế: O/E trong khoảng 0,97 đến 1,03.
  Nhãn mềm hợp lệ duy nhất là nhãn "lồng": với fold ngoài k, hồ sơ ở fold j nhận dự đoán của thầy học trên các
  fold khác cả k lẫn j. Hai cách sai (thầy chấm lại chính dữ liệu nó đã học; nhãn ngoài fold thường, tức thầy đã
  thấy nhãn của fold k) được chạy làm ĐỐI CHỨNG ÂM để đo mức sai, không bao giờ là ứng viên.
  Nếu không trò nào qua luật: giữ mô hình triển khai, không đụng tới năm 2025.

    python scripts/07_distill.py            # chạy tiếp từ bộ lưu đệm _tmp/distill
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lightgbm import LGBMRegressor  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from stroke_advisor import config, evaluation, training  # noqa: E402
from stroke_advisor.modeling import (MODEL_SPECS, MONOTONE_ENVIRONMENT, _lgbm, build_pipeline, cross_validate,  # noqa: E402
                                     monotone_vector, positive_proba)
from stroke_advisor.prediction_engine import PredictionEngine  # noqa: E402
from stroke_advisor.preprocessing import build_generic_preprocessor, build_preprocessor  # noqa: E402
from stroke_advisor.schema import FEATURE_NAMES  # noqa: E402

CACHE = ROOT.parent / "_tmp" / "distill"
OUT = ROOT / "reports" / "tables" / "distill_round1.json"
PRIVILEGED = ["x_employment", "x_race"]      # biến đặc quyền: thầy được nhìn, trò và ứng dụng thì không
MIN_EXTRA_PER_10K = 10.0
N_BOOT = 500
WORKERS = 2
T0 = time.time()


def say(text: str) -> None:
    print(f"[{time.time() - T0:6.0f}s] {text}", flush=True)


def cached(name: str, compute):
    path = CACHE / f"{name}.npy"
    if path.exists():
        return np.load(path)
    value = np.asarray(compute(), dtype=np.float32)
    np.save(path, value)
    return value


def clip(p):
    return np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)


# --- Dữ liệu -------------------------------------------------------------------
dev, _test_not_used, folds = training._load(False, say)
del _test_not_used
X, y, groups = dev.X, dev.y, np.asarray(dev.groups)
yv = y.to_numpy().astype(np.float64)
n, K = len(y), len(folds)
valid = [v for _, v in folds]
X_priv = pd.concat([X, dev.extra[PRIVILEGED].astype("Int64").astype(str).reset_index(drop=True)], axis=1)
PARAMS = PredictionEngine.load().metadata["params"]
MONO = {"monotone_constraints": monotone_vector(MONOTONE_ENVIRONMENT), "monotone_constraints_method": "advanced"}
CACHE.mkdir(parents=True, exist_ok=True)

# --- Thầy ----------------------------------------------------------------------
TEACHERS = {
    "lgbm": (lambda: build_pipeline(_lgbm(PARAMS)), X),                       # cùng tham số, không ràng buộc
    "catboost": (lambda: MODEL_SPECS["catboost"].make(), X),
    "xgboost": (lambda: MODEL_SPECS["xgboost"].make(), X),
    "lupi": (lambda: Pipeline([("preprocess", build_generic_preprocessor(FEATURE_NAMES + PRIVILEGED)),
                               ("clf", _lgbm(PARAMS))]), X_priv),             # thầy có biến đặc quyền
}


def rows_without(*ks: int) -> np.ndarray:
    mask = np.ones(n, dtype=bool)
    for k in ks:
        mask[valid[k]] = False
    return np.flatnonzero(mask)


def teacher_full(member: str, k: int) -> np.ndarray:
    """Thầy học trên mọi fold trừ k, chấm TOÀN BỘ hồ sơ: phần fold k là ngoài mẫu, phần còn lại là trong mẫu."""
    make, frame = TEACHERS[member]
    train = rows_without(k)
    model = make().fit(frame.iloc[train], y.iloc[train])
    return positive_proba(model, frame)


def teacher_pair(member: str, k: int, j: int) -> np.ndarray:
    """Thầy học trên mọi fold trừ k và j, chấm hai fold đó (NaN ở chỗ khác)."""
    make, frame = TEACHERS[member]
    train = rows_without(k, j)
    model = make().fit(frame.iloc[train], y.iloc[train])
    out = np.full(n, np.nan, dtype=np.float32)
    held = np.concatenate([valid[k], valid[j]])
    out[held] = positive_proba(model, frame.iloc[held])
    return out


def run_teachers() -> dict[str, dict[str, np.ndarray]]:
    tasks = []
    for member in TEACHERS:
        tasks += [(f"T_{member}_full{k}", teacher_full, (member, k)) for k in range(K)]
        tasks += [(f"T_{member}_pair{k}{j}", teacher_pair, (member, k, j)) for k, j in combinations(range(K), 2)]

    def work(task):
        name, fn, args = task
        fresh = not (CACHE / f"{name}.npy").exists()
        cached(name, lambda: fn(*args))
        if fresh:
            say(f"  xong {name}")

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(work, tasks))

    out = {}
    for member in TEACHERS:
        full = [np.load(CACHE / f"T_{member}_full{k}.npy") for k in range(K)]
        oof = np.empty(n, dtype=np.float64)           # ngoài fold thường: cũng là điểm thật của thầy
        for k in range(K):
            oof[valid[k]] = full[k][valid[k]]
        insample = np.stack(full).astype(np.float64)  # [k, i]: thầy bỏ fold k chấm hồ sơ i (trong mẫu nếu i ngoài fold k)
        nested = np.full((K, n), np.nan)              # [k, i]: nhãn mềm hợp lệ cho trò của fold ngoài k
        for k, j in combinations(range(K), 2):
            pred = np.load(CACHE / f"T_{member}_pair{k}{j}.npy")
            nested[k, valid[j]] = pred[valid[j]]
            nested[j, valid[k]] = pred[valid[k]]
        out[member] = {"oof": oof, "insample": insample, "nested": nested}
    return out


# --- Trò -----------------------------------------------------------------------
def student(objective: str):
    """Đúng mô hình triển khai (tham số, ràng buộc, tiền xử lý), chỉ khác là học từ nhãn mềm."""
    est = LGBMRegressor(objective=objective, random_state=config.RANDOM_STATE, n_jobs=config.N_JOBS, verbose=-1,
                        subsample_freq=1, **PARAMS, **MONO)
    return Pipeline([("preprocess", build_preprocessor()), ("clf", est)])


def student_cv(name: str, target_for_fold, objective: str = "cross_entropy") -> np.ndarray:
    """Dự đoán ngoài fold của một trò; ``target_for_fold(k)`` trả nhãn mềm (độ dài n) cho fold ngoài k."""
    def one(k: int) -> np.ndarray:
        train = rows_without(k)
        target = np.asarray(target_for_fold(k), dtype=np.float64)[train]
        assert np.isfinite(target).all(), (name, k)
        if objective == "regression":                 # khớp logit của thầy bằng sai số bình phương
            target = np.log(clip(target) / (1 - clip(target)))
        model = student(objective).fit(X.iloc[train], target)
        pred = model.predict(X.iloc[valid[k]])
        return 1 / (1 + np.exp(-pred)) if objective == "regression" else pred

    def compute():
        with ThreadPoolExecutor(WORKERS) as pool:
            parts = list(pool.map(one, range(K)))
        oof = np.empty(n)
        for k in range(K):
            oof[valid[k]] = parts[k]
        assert 0 <= oof.min() and oof.max() <= 1
        return oof

    oof = cached(f"S_{name}", compute).astype(np.float64)
    say(f"  {name}: AUC-PR {average_precision_score(yv, oof):.4f}")
    return oof


# --- Chấm điểm -----------------------------------------------------------------
class Ranker:
    """AUC-PR, ROC-AUC và số ca trong N người đứng đầu, tính nhanh với trọng số (để lấy mẫu lại theo bang)."""

    def __init__(self, score: np.ndarray):
        self.order = np.argsort(-score, kind="stable")
        s = score[self.order]
        self.ends = np.r_[np.flatnonzero(np.diff(s)), n - 1]     # vị trí cuối của mỗi mức điểm trùng nhau
        self.ys = yv[self.order]

    def metrics(self, w: np.ndarray, invited: float) -> tuple[float, float, float]:
        ws = w[self.order]
        tp_all, fp_all = np.cumsum(ws * self.ys), np.cumsum(ws * (1 - self.ys))
        tp, fp = tp_all[self.ends], fp_all[self.ends]
        precision = tp / np.maximum(tp + fp, 1e-12)
        ap = float(np.sum(np.diff(np.r_[0.0, tp]) * precision) / tp[-1])
        auc = float(np.sum(np.diff(np.r_[0.0, fp]) * (tp + np.r_[0.0, tp[:-1]]) / 2) / (tp[-1] * fp[-1]))
        cut = min(int(np.searchsorted(tp_all + fp_all, invited)), n - 1)   # mời đủ `invited` người đứng đầu
        return ap, auc, float(tp_all[cut])


def evaluate(scores: dict[str, np.ndarray], control: str) -> dict[str, dict]:
    rankers = {name: Ranker(s) for name, s in scores.items()}
    threshold = evaluation.threshold_for_recall(yv.astype(int), scores[control], config.TARGET_RECALL)
    flagged = scores[control] >= threshold
    states, state_of = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(config.RANDOM_STATE)
    weights = [np.ones(n)] + [np.bincount(rng.integers(0, len(states), len(states)), minlength=len(states))[state_of]
                              .astype(np.float64) for _ in range(N_BOOT)]
    table = {name: [] for name in scores}
    for w in weights:
        invited = float(w[flagged].sum())
        for name, ranker in rankers.items():
            table[name].append((*ranker.metrics(w, invited), invited))
    base = np.array(table[control])
    out = {}
    for name, rows in table.items():
        rows = np.array(rows)
        d_ap, d_auc = rows[:, 0] - base[:, 0], rows[:, 1] - base[:, 1]
        extra = (rows[:, 2] - base[:, 2]) / rows[:, 3] * 10_000
        ci = lambda v: [float(np.quantile(v[1:], 0.025)), float(np.quantile(v[1:], 0.975))]  # noqa: E731
        per_fold = [average_precision_score(yv[v], scores[name][v]) for v in valid]
        calib = evaluation.calibration_summary(yv, scores[name])
        out[name] = {
            "auc_pr": float(rows[0, 0]), "roc_auc": float(rows[0, 1]),
            "auc_pr_fold_mean": float(np.mean(per_fold)), "auc_pr_fold_std": float(np.std(per_fold, ddof=1)),
            "d_auc_pr": float(d_ap[0]), "d_auc_pr_ci": ci(d_ap), "d_roc_auc": float(d_auc[0]), "d_roc_auc_ci": ci(d_auc),
            "extra_cases_per_10k_invited": float(extra[0]), "extra_cases_ci": ci(extra),
            "observed_expected": calib["observed_expected"], "slope": calib["slope"], "ece": calib["ece"],
        }
    # Kiểm chéo phần tính nhanh với scikit-learn trên đối chứng.
    assert abs(out[control]["auc_pr"] - average_precision_score(yv, scores[control])) < 1e-9
    assert abs(out[control]["roc_auc"] - roc_auc_score(yv, scores[control])) < 1e-9
    return out


if __name__ == "__main__":
    say(f"Thầy: {list(TEACHERS)}; {K} fold theo bang; {N_BOOT} lần lấy mẫu lại theo bang")
    T = run_teachers()
    ensemble = ["lgbm", "catboost", "xgboost"]
    mean = lambda key: np.mean([T[m][key] for m in ensemble], axis=0)  # noqa: E731
    ens = {key: mean(key) for key in ("oof", "insample", "nested")}

    scores = {"control": cached("S_control", lambda: cross_validate(
        lambda: MODEL_SPECS["lightgbm_env_monotone"].make(PARAMS), X, y, folds).oof).astype(np.float64)}
    say(f"  control (mô hình triển khai, nhãn 0/1): AUC-PR {average_precision_score(yv, scores['control']):.4f}")
    for member in TEACHERS:
        scores[f"teacher_{member}"] = T[member]["oof"]
    scores["teacher_ensemble3"] = ens["oof"]

    mix = lambda soft, alpha: (lambda k: alpha * soft[k] + (1 - alpha) * yv)  # noqa: E731
    # Kiểm tra khung: cùng nhãn 0/1 qua đường "trò" phải cho đúng điểm của đối chứng.
    scores["harness_hard_labels"] = student_cv("harness_hard_labels", lambda k: yv)
    # Ứng viên (nhãn lồng).
    scores["distill_ens_a1.0"] = student_cv("distill_ens_a1.0", mix(ens["nested"], 1.0))
    scores["distill_ens_a0.5"] = student_cv("distill_ens_a0.5", mix(ens["nested"], 0.5))
    scores["distill_ens_logit_mse"] = student_cv("distill_ens_logit_mse", mix(ens["nested"], 1.0), "regression")
    scores["distill_self_a0.5"] = student_cv("distill_self_a0.5", mix(T["lgbm"]["nested"], 0.5))
    scores["distill_lupi_a0.5"] = student_cv("distill_lupi_a0.5", mix(T["lupi"]["nested"], 0.5))
    scores["distill_lupi_a1.0"] = student_cv("distill_lupi_a1.0", mix(T["lupi"]["nested"], 1.0))
    # Đối chứng âm (hai cách làm sai).
    scores["WRONG_insample_labels"] = student_cv("WRONG_insample_labels", mix(ens["insample"], 1.0))
    scores["WRONG_leaky_oof_labels"] = student_cv("WRONG_leaky_oof_labels", lambda k: ens["oof"])

    say("Chấm điểm và lấy mẫu lại theo bang...")
    result = evaluate(scores, "control")
    candidates = [name for name in scores if name.startswith("distill_")]
    for name in candidates:
        r = result[name]
        r["passes_rule"] = bool(r["d_auc_pr"] > 0 and r["d_auc_pr_ci"][0] > 0
                                and r["extra_cases_per_10k_invited"] >= MIN_EXTRA_PER_10K
                                and 0.97 <= r["observed_expected"] <= 1.03)
    passed = [name for name in candidates if result[name]["passes_rule"]]
    OUT.write_text(json.dumps({"rule": {"min_extra_cases_per_10k": MIN_EXTRA_PER_10K, "oe_range": [0.97, 1.03],
                                        "n_boot": N_BOOT, "cluster": "bang"},
                               "params": PARAMS, "n": n, "strokes": int(yv.sum()), "passed": passed,
                               "results": result}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{'biến thể':28s} {'AUC-PR':>7s} {'chênh':>8s} {'KTC 95%':>19s} {'ROC':>7s} {'ca/10k':>7s} {'O/E':>6s} {'slope':>6s}")
    for name, r in result.items():
        print(f"{name:28s} {r['auc_pr']:7.4f} {r['d_auc_pr']:+8.4f} ({r['d_auc_pr_ci'][0]:+.4f}, {r['d_auc_pr_ci'][1]:+.4f}) "
              f"{r['roc_auc']:7.4f} {r['extra_cases_per_10k_invited']:+7.1f} {r['observed_expected']:6.3f} {r['slope']:6.3f}")
    say(f"Qua luật: {passed or 'không có'} -> {OUT}")
