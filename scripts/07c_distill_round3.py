"""Giai đoạn 7c - Chưng cất vòng 3: chưng cất ở chỗ dữ liệu ít (việc 4 của docs/06, mục 6).

SỬA THIẾT KẾ TRƯỚC KHI CHẠY. Bản đầu của kịch bản này (commit 8c30ab9, chưa chạy lần nào) cho thầy học thêm nhóm B
và "mọi biến" rồi dạy trò trên toàn bộ dữ liệu. Bản đó vi phạm hai quy tắc đã có trong docs/06:
  - quy tắc 4: thầy có biến đặc quyền đã thử ở vòng 1 trên toàn bộ dữ liệu (thầy +0,0119, trò -0,0001); chỉ được
    thử lại khi dữ liệu ít;
  - quy tắc 12: không chưng cất từ thầy dùng biến là hậu quả của đột quỵ (nhóm B có sức khỏe tự đánh giá, khó đi
    lại; nhóm M có thuốc).
Lỗi này thành quy tắc 18 trong docs/06. Bản dưới đây làm đúng điều quy tắc 4 cho phép.

CÂU HỎI. Một nơi triển khai (doanh nghiệp, một bang) chỉ có vài nghìn hồ sơ có nhãn của riêng mình. Họ nên:
(a) dùng thẳng mô hình toàn quốc; (b) học mô hình riêng trên dữ liệu của mình; hay (c) học mô hình riêng có thầy là
mô hình toàn quốc (chưng cất)? Và thầy được nhìn thêm các đầu vào hợp lệ khác (nhóm A của 08b) có dạy tốt hơn không?
Đây là chỗ lý thuyết nói chưng cất có lợi: dữ liệu ít, nhãn nhiễu (Hinton và cộng sự 2015; Lopez-Paz và cộng sự
2016; nguồn ở docs/06).

THIẾT KẾ. Với mỗi fold theo bang k (khoảng 11 bang, 250.000 hồ sơ): "nơi triển khai" là fold k. Lấy ngẫu nhiên
50.000 hồ sơ của fold k làm kho học của nơi đó; phần còn lại của fold k (khoảng 200.000 hồ sơ) là bộ chấm, dùng
chung cho mọi cỡ. Từ kho học lấy các mẫu lồng nhau 2.000 ⊂ 10.000 ⊂ 50.000 hồ sơ. Lặp với 3 hạt giống.
Thầy không bao giờ thấy fold k:
  - thầy 19 = mô hình triển khai học trên 4 fold kia (chính là dự đoán ngoài fold của đối chứng ở 08b);
  - thầy 19+A = LightGBM trên 19 đầu vào + 62 biến nhóm A, học trên 4 fold kia (dự đoán ngoài fold của tập "19+A"
    ở 08c, cấu hình có AUC-PR cao hơn).
Trò dùng đúng 19 đầu vào và tham số của mô hình triển khai, học trên mẫu của nơi triển khai, với một trong năm nhãn:
nhãn thật; 50% hoặc 100% điểm thầy 19; 50% hoặc 100% điểm thầy 19+A.

LUẬT VIẾT TRƯỚC KHI CHẠY (không sửa sau khi thấy kết quả):
  1. Thước đo: AUC-PR và ROC-AUC trên bộ chấm của từng fold; báo trung bình qua 5 fold x 3 hạt giống, và chênh của
     mỗi trò so với (a) dùng thẳng thầy 19 và (b) trò học nhãn thật cùng cỡ, kèm khoảng min-max qua 15 lần.
  2. "Chưng cất có lợi ở cỡ n" khi trò nhãn mềm hơn trò nhãn thật cùng cỡ ở ít nhất 13 trong 15 lần.
     "Thầy đặc quyền có lợi" khi trò của thầy 19+A hơn trò của thầy 19 (cùng tỉ lệ trộn) ở ít nhất 13 trong 15 lần.
  3. Không thay đổi mô hình triển khai: đây là câu trả lời cho nơi triển khai có dữ liệu riêng, không phải ứng viên.
  4. Năm 2025 không được đọc ở đây.

DỰ ĐOÁN GHI TRƯỚC: dùng thẳng thầy 19 tốt nhất ở mọi cỡ (nơi triển khai ở đây cùng phân bố với phần còn lại của Hoa
Kỳ); chưng cất giúp trò nhãn thật rõ nhất ở 2.000 hồ sơ; thầy 19+A gần như không hơn thầy 19.

    python scripts/07c_distill_round3.py            # cần 08b và 08c đã chạy xong
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location("screen_variables", Path(__file__).with_name("08b_screen_variables.py"))
s8 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = s8
_spec.loader.exec_module(s8)

ROOT, WORK = s8.ROOT, s8.WORK
LEVEL = ROOT / "reports" / "tables" / "round3_published_level.json"
OUT = ROOT / "reports" / "tables" / "distill_round3.json"
WORKERS = int(os.getenv("STROKE_ADVISOR_WORKERS") or os.cpu_count() or 4)
SIZES = (2_000, 10_000, 50_000)
SEEDS = (0, 1, 2)
STUDENTS = {"nhan_that": (None, 0.0), "thay19_50": ("19", 0.5), "thay19_100": ("19", 1.0),
            "thay19A_50": ("19+A", 0.5), "thay19A_100": ("19+A", 1.0)}
T0 = time.time()


def say(text: str) -> None:
    print(f"[{time.time() - T0:6.0f}s] {text}", flush=True)


def teacher_paths() -> dict[str, str]:
    variant = json.loads(LEVEL.read_text(encoding="utf-8"))["sets"]["19+A"]["variant"]
    return {"19": "oof_CONTROL.npy", "19+A": f"oof_SET_19+A@{variant}.npy"}


def split(k: int, seed: int) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Mẫu học lồng nhau theo cỡ và bộ chấm chung của fold k."""
    fold_of = np.load(WORK / "fold_of.npy")
    rows = np.flatnonzero(fold_of == k)
    rng = np.random.default_rng(10_000 * (k + 1) + seed)
    pool = rng.permutation(rows)[:max(SIZES)]
    return {n: np.sort(pool[:n]) for n in SIZES}, np.sort(np.setdiff1d(rows, pool))


def run_one(k: int, seed: int, n: int, name: str, teachers: dict[str, str]) -> dict:
    from lightgbm import LGBMRegressor
    from sklearn.metrics import average_precision_score, roc_auc_score

    s = s8._state()
    samples, test = split(k, seed)
    train = samples[n]
    y = np.asarray(s["y"], dtype=np.float64)
    teacher, alpha = STUDENTS[name]
    target = y[train]
    if teacher:
        target = alpha * np.load(WORK / teachers[teacher])[train].astype(np.float64) + (1 - alpha) * target
    model = LGBMRegressor(objective="cross_entropy", random_state=s["seed"], n_jobs=1, verbose=-1, subsample_freq=1,
                          **s["params"], monotone_constraints=list(s["mono"]), monotone_constraints_method="advanced")
    model.fit(s["base"][k][train], target)
    pred = model.predict(s["base"][k][test])
    return {"fold": k, "seed": seed, "n": n, "student": name, "n_test": int(len(test)), "test_strokes": int(y[test].sum()),
            "auc_pr": float(average_precision_score(y[test], pred)), "roc_auc": float(roc_auc_score(y[test], pred))}


def reference(k: int, seed: int, teachers: dict[str, str]) -> list[dict]:
    """Dùng thẳng thầy trên bộ chấm của nơi triển khai (không học gì thêm)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.load(WORK / "y.npy").astype(np.float64)
    _, test = split(k, seed)
    out = []
    for name, path in teachers.items():
        score = np.load(WORK / path)[test]
        out.append({"fold": k, "seed": seed, "n": 0, "student": f"dung_thang_thay{name.replace('+', '')}",
                    "auc_pr": float(average_precision_score(y[test], score)), "roc_auc": float(roc_auc_score(y[test], score))})
    return out


def main() -> None:
    if not LEVEL.exists():
        raise SystemExit("Chạy scripts/08c_published_level.py trước (cần thầy 19+A).")
    teachers = teacher_paths()
    for path in teachers.values():
        if not (WORK / path).exists():
            raise SystemExit(f"Thiếu {WORK / path}")
    K = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))["K"]
    jobs = [(k, seed, n, name) for n in sorted(SIZES, reverse=True) for k in range(K) for seed in SEEDS for name in STUDENTS]
    say(f"{len(jobs)} trò ({len(SIZES)} cỡ x {K} fold x {len(SEEDS)} hạt giống x {len(STUDENTS)} loại nhãn), {WORKERS} tiến trình")
    rows = [r for k in range(K) for seed in SEEDS for r in reference(k, seed, teachers)]
    with ProcessPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(run_one, *job, teachers) for job in jobs]
        rows += [f.result() for f in futures]
    say("xong; tổng hợp")

    def key(r):
        return r["fold"], r["seed"]

    by = {(r["student"], r["n"]): {} for r in rows}
    for r in rows:
        by[(r["student"], r["n"])][key(r)] = r
    ref19 = by[("dung_thang_thay19", 0)]
    summary = []
    for (name, n), runs in sorted(by.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        ks = sorted(runs)
        ap = np.array([runs[x]["auc_pr"] for x in ks])
        roc = np.array([runs[x]["roc_auc"] for x in ks])
        vs_ref = ap - np.array([ref19[x]["auc_pr"] for x in ks])
        row = {"student": name, "n": n, "runs": len(ks), "auc_pr": float(ap.mean()), "roc_auc": float(roc.mean()),
               "d_vs_teacher19": float(vs_ref.mean()), "d_vs_teacher19_range": [float(vs_ref.min()), float(vs_ref.max())]}
        if n:
            hard = by[("nhan_that", n)]
            vs_hard = ap - np.array([hard[x]["auc_pr"] for x in ks])
            row.update(d_vs_hard=float(vs_hard.mean()), d_vs_hard_range=[float(vs_hard.min()), float(vs_hard.max())],
                       wins_vs_hard=int((vs_hard > 0).sum()))
            teacher, alpha = STUDENTS[name]
            if teacher == "19+A":
                twin = by[(f"thay19_{int(alpha * 100)}", n)]
                vs_twin = ap - np.array([twin[x]["auc_pr"] for x in ks])
                row.update(d_vs_teacher19_same_mix=float(vs_twin.mean()), wins_vs_teacher19_same_mix=int((vs_twin > 0).sum()))
        summary.append(row)
    verdict = {}
    for n in SIZES:
        verdict[str(n)] = {
            "distillation_helps": [r["student"] for r in summary if r["n"] == n and r.get("wins_vs_hard", 0) >= 13],
            "privileged_teacher_helps": [r["student"] for r in summary if r["n"] == n and r.get("wins_vs_teacher19_same_mix", 0) >= 13],
        }
    OUT.write_text(json.dumps({"design": {"sizes": SIZES, "seeds": SEEDS, "folds": K, "test": "phần còn lại của fold, chung cho mọi cỡ",
                                          "teachers": teachers, "students": STUDENTS},
                               "summary": summary, "verdict": verdict, "runs": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{'cỡ':>7s} {'cách làm':22s} {'AUC-PR':>7s} {'ROC-AUC':>8s} {'so với dùng thẳng thầy 19':>28s} {'so với nhãn thật':>24s}")
    for r in summary:
        hard = (f"{r['d_vs_hard']:+.4f} ({r['wins_vs_hard']}/{r['runs']} lần hơn)" if "d_vs_hard" in r else "")
        print(f"{r['n']:7d} {r['student']:22s} {r['auc_pr']:7.4f} {r['roc_auc']:8.4f} "
              f"{r['d_vs_teacher19']:+.4f} ({r['d_vs_teacher19_range'][0]:+.4f}..{r['d_vs_teacher19_range'][1]:+.4f}) {hard:>24s}")
    for n, v in verdict.items():
        say(f"cỡ {n}: chưng cất có lợi: {v['distillation_helps'] or 'không'}; thầy đặc quyền có lợi: {v['privileged_teacher_helps'] or 'không'}")
    say(f"-> {OUT}")


if __name__ == "__main__":
    main()
