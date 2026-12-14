"""Giai đoạn 7c - Chưng cất vòng 3: thầy được nhìn thông tin mà trò không có (thông tin đặc quyền).

Hai vòng trước, thầy và trò nhìn cùng 19 đầu vào, nên thầy không biết gì hơn trò: trò tốt nhất chỉ thêm 0,0009
AUC-PR. Lượt sàng 08b cho thấy thông tin thêm có thật, nhưng nằm ở các biến không được làm đầu vào (hậu quả của
đột quỵ, hoàn cảnh kinh tế xã hội). Vòng này thử cách duy nhất còn lại để dùng thông tin đó mà không đưa nó vào
biểu mẫu: thầy học trên 19 đầu vào CỘNG các biến đặc quyền, trò vẫn chỉ có 19 đầu vào và học theo điểm của thầy.
Đây là "chưng cất tổng quát" (Lopez-Paz và cộng sự, 2016) và "chưng cất đặc trưng đặc quyền" (Xu và cộng sự,
2020); nguồn ghi ở docs/06.

DỰ ĐOÁN GHI TRƯỚC: trò khó khá hơn. Trò chỉ nhìn 19 đầu vào nên thứ tốt nhất nó học được là trung bình điểm của
thầy trong những người có cùng 19 đầu vào, và trung bình đó bằng đúng xác suất mà nhãn 0/1 đã dạy. Nhãn mềm chỉ
giúp khi dữ liệu ít (giảm nhiễu); ở đây có 1,25 triệu hồ sơ. Vòng này chạy để kiểm dự đoán đó bằng số.

LUẬT VIẾT TRƯỚC KHI CHẠY (không sửa sau khi thấy kết quả):
  1. Ba thầy, mỗi thầy là LightGBM trên 19 đầu vào + một nhóm biến của 08b: "A" (đầu vào hợp lệ khác), "B" (tình
     trạng hiện tại), "all" (mọi biến đã sàng). Cấu hình cây của mỗi thầy là cấu hình có AUC-PR ngoài fold cao hơn
     ở 08c cho đúng tập biến đó.
  2. Nhãn mềm lồng nhau: với fold ngoài k, điểm của thầy cho hồ sơ ở fold j (j khác k) đến từ một thầy học trên các
     fold còn lại (không có k, không có j). Không có gì của fold k chạm vào thầy hay trò.
  3. Bảy trò, đều là đúng mô hình triển khai (19 đầu vào, cùng tham số, cùng ba ràng buộc ô nhiễm), chỉ khác nhãn
     học: với mỗi thầy, một trò học 100% điểm thầy và một trò học 50% điểm thầy + 50% nhãn thật; thêm một trò khớp
     logit của thầy "all" bằng sai số bình phương. Một trò thứ tám học nhãn thật qua đúng đường mã này để kiểm khung
     (phải ra gần đối chứng).
  4. Một trò chỉ được đề nghị thay mô hình triển khai khi qua cả ba điều kiện đã dùng từ vòng 1: chênh AUC-PR có
     khoảng tin cậy 95% (500 lần lấy mẫu lại theo bang) nằm trên 0; thêm ít nhất 10 ca trên 10.000 người được mời;
     O/E trong khoảng 0,97 đến 1,03. Bảy trò là bảy lần thử: một trò qua sát nút phải được lặp lại trước khi tin.
  5. Năm 2025 không được đọc ở đây. Nếu có trò qua luật, dừng lại và hỏi người dùng trước khi chấm năm 2025.

    python scripts/07c_distill_round3.py            # cần 08b và 08c đã chạy xong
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
_spec = importlib.util.spec_from_file_location("published_level", Path(__file__).with_name("08c_published_level.py"))
p8 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = p8
_spec.loader.exec_module(p8)
s8 = p8.s8

ROOT, WORK = s8.ROOT, s8.WORK
LEVEL = ROOT / "reports" / "tables" / "round3_published_level.json"
OUT = ROOT / "reports" / "tables" / "distill_round3.json"
POOL, THREADS = p8.POOL, p8.THREADS
TEACHERS = {"A": "19+A", "B": "19+B", "all": "19+all"}          # tên thầy -> tập biến của 08c
STUDENTS = {                                                    # tên trò -> (thầy, phần điểm thầy trong nhãn, hàm mất mát)
    "hard_labels_check": (None, 0.0, "cross_entropy"),
    "pfd_A_100": ("A", 1.0, "cross_entropy"), "pfd_A_50": ("A", 0.5, "cross_entropy"),
    "pfd_B_100": ("B", 1.0, "cross_entropy"), "pfd_B_50": ("B", 0.5, "cross_entropy"),
    "pfd_all_100": ("all", 1.0, "cross_entropy"), "pfd_all_50": ("all", 0.5, "cross_entropy"),
    "pfd_all_logit_mse": ("all", 1.0, "regression"),
}
MIN_EXTRA_PER_10K, OE_RANGE = 10.0, (0.97, 1.03)
T0 = time.time()


def say(text: str) -> None:
    print(f"[{time.time() - T0:6.0f}s] {text}", flush=True)


def teacher_specs() -> dict[str, dict]:
    level = json.loads(LEVEL.read_text(encoding="utf-8"))["sets"]
    return {t: {"base": True, "columns": level[name]["columns"], "variant": level[name]["variant"],
                "oof_auc_pr": level[name]["auc_pr"]} for t, name in TEACHERS.items()}


# --- Tiến trình con ---------------------------------------------------------------------------------------------
def fit_teacher(t: str, spec: dict, k: int, j: int, threads: int) -> tuple[str, int, int, float]:
    """Thầy cho fold ngoài k: học trên các fold khác k và khác j, chấm fold j."""
    path = WORK / "pred" / f"T3_{t}__{k}_{j}.npy"
    if path.exists():
        return t, k, j, 0.0
    from lightgbm import LGBMClassifier

    t0 = time.time()
    s = s8._state()
    fold = s["fold_of"]
    train, valid = np.flatnonzero((fold != k) & (fold != j)), np.flatnonzero(fold == j)
    params = s["params"] if spec["variant"] == "deployed" else p8.LARGE
    model = LGBMClassifier(random_state=s["seed"], n_jobs=threads, verbose=-1, subsample_freq=1, **params,
                           monotone_constraints=list(s["mono"]) + [0] * len(spec["columns"]),
                           monotone_constraints_method="advanced")
    model.fit(p8._matrix(spec, train, k), s["y"][train])
    pred = model.predict_proba(p8._matrix(spec, valid, k))[:, 1].astype(np.float32)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, pred)
    tmp.rename(path)
    return t, k, j, time.time() - t0


def soft_labels(t: str, k: int) -> np.ndarray:
    """Điểm của thầy ``t`` cho mọi hồ sơ ngoài fold k (trong fold k để trống: trò của fold k không được học chúng)."""
    s = s8._state()
    out = np.full(len(s["y"]), np.nan, dtype=np.float64)
    for j in range(s["K"]):
        if j != k:
            out[s["fold_of"] == j] = np.load(WORK / "pred" / f"T3_{t}__{k}_{j}.npy")
    return out


def fit_student(name: str, k: int, threads: int) -> tuple[str, int, float]:
    path = WORK / "pred" / f"S3_{name}__{k}.npy"
    if path.exists():
        return name, k, 0.0
    from lightgbm import LGBMRegressor

    t0 = time.time()
    s = s8._state()
    teacher, alpha, objective = STUDENTS[name]
    train, valid = np.flatnonzero(s["fold_of"] != k), np.flatnonzero(s["fold_of"] == k)
    target = np.asarray(s["y"][train], dtype=np.float64)
    if teacher:
        target = alpha * soft_labels(teacher, k)[train] + (1 - alpha) * target
    assert np.isfinite(target).all() and target.min() >= 0 and target.max() <= 1, (name, k)
    if objective == "regression":                       # khớp logit của thầy bằng sai số bình phương
        clipped = np.clip(target, 1e-6, 1 - 1e-6)
        target = np.log(clipped / (1 - clipped))
    model = LGBMRegressor(objective=objective, random_state=s["seed"], n_jobs=threads, verbose=-1, subsample_freq=1,
                          **s["params"], monotone_constraints=list(s["mono"]), monotone_constraints_method="advanced")
    model.fit(s["base"][k][train], target)
    pred = model.predict(s["base"][k][valid])
    if objective == "regression":
        pred = 1 / (1 + np.exp(-pred))
    assert pred.min() >= 0 and pred.max() <= 1, (name, k)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, pred.astype(np.float32))
    tmp.rename(path)
    return name, k, time.time() - t0


# --- Tiến trình chính -----------------------------------------------------------------------------------------
def main() -> None:
    if not LEVEL.exists():
        raise SystemExit("Chạy scripts/08c_published_level.py trước (cần cấu hình của thầy).")
    specs = teacher_specs()
    meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    K, fold_of = meta["K"], np.load(WORK / "fold_of.npy")
    for t, spec in specs.items():
        say(f"thầy {t}: 19 + {len(spec['columns'])} biến, cấu hình {spec['variant']}, AUC-PR ngoài fold ở 08c {spec['oof_auc_pr']:.4f}")
    # Thầy nhiều biến chạy trước: lần huấn luyện dài nhất không bị dồn về cuối.
    tasks = [(t, specs[t], k, j, THREADS) for t in sorted(specs, key=lambda t: -len(specs[t]["columns"]))
             for k in range(K) for j in range(K) if j != k]
    say(f"{len(tasks)} lần huấn luyện thầy, rồi {len(STUDENTS) * K} lần huấn luyện trò; {POOL} mô hình cùng lúc x {THREADS} luồng")
    with ProcessPoolExecutor(POOL) as pool:
        futures = [pool.submit(fit_teacher, *task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            t, k, j, seconds = future.result()
            if seconds and i % 5 == 0:
                say(f"  thầy {i}/{len(tasks)} (vừa xong {t} fold ngoài {k}, chấm fold {j}, {seconds:.0f}s)")
        futures = [pool.submit(fit_student, name, k, THREADS) for name in STUDENTS for k in range(K)]
        for future in as_completed(futures):
            future.result()

    names = []
    for name in STUDENTS:
        assert s8.assemble(f"S3_{name}", fold_of, K), name
        names.append(f"S3_{name}")
    say(f"chấm {len(names)} trò, {s8.N_BOOT} lần lấy mẫu lại theo bang...")
    with ProcessPoolExecutor(len(names)) as pool:
        results = {r["name"][3:]: r for r in pool.map(s8.evaluate_one, names)}
    control = np.load(WORK / "control_rows.npy")[0]
    for name, r in results.items():
        r.pop("name")
        teacher, alpha, objective = STUDENTS[name]
        r.update(teacher=teacher, teacher_share=alpha, objective=objective)
        r["passes_rule"] = bool(teacher and r["d_auc_pr_ci"][0] > 0 and r["extra_cases_per_10k_invited"] >= MIN_EXTRA_PER_10K
                                and OE_RANGE[0] <= r["observed_expected"] <= OE_RANGE[1])
    check = results["hard_labels_check"]
    passed = [name for name, r in results.items() if r["passes_rule"]]
    OUT.write_text(json.dumps({
        "rule": {"ci": "KTC 95% của chênh AUC-PR nằm trên 0", "min_extra_cases_per_10k": MIN_EXTRA_PER_10K, "oe_range": OE_RANGE,
                 "n_boot": s8.N_BOOT, "tries": len(STUDENTS) - 1},
        "control": {"auc_pr": float(control[0]), "roc_auc": float(control[1])},
        "teachers": {t: {"set": TEACHERS[t], "n_privileged": len(spec["columns"]), "variant": spec["variant"],
                         "oof_auc_pr": spec["oof_auc_pr"]} for t, spec in specs.items()},
        "students": results, "passed": passed,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\nđối chứng: AUC-PR {control[0]:.4f}, ROC-AUC {control[1]:.4f}; kiểm khung (trò học nhãn thật): "
          f"{check['auc_pr']:.4f} ({check['d_auc_pr']:+.4f})")
    print(f"{'trò':20s} {'AUC-PR':>7s} {'chênh':>8s} {'KTC 95%':>20s} {'ca/10k':>7s} {'O/E':>6s}  qua luật")
    for name, r in results.items():
        print(f"{name:20s} {r['auc_pr']:7.4f} {r['d_auc_pr']:+8.4f} ({r['d_auc_pr_ci'][0]:+.4f}, {r['d_auc_pr_ci'][1]:+.4f}) "
              f"{r['extra_cases_per_10k_invited']:+7.1f} {r['observed_expected']:6.3f}  {'CÓ' if r['passes_rule'] else 'không'}")
    say(f"Trò qua luật: {', '.join(passed) if passed else 'không có'} -> {OUT}")


if __name__ == "__main__":
    main()
