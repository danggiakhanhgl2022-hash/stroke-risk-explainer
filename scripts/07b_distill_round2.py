"""Giai đoạn 7b - Chưng cất mô hình, vòng 2: thầy khác họ (FT-Transformer, MLP).

Dùng lại toàn bộ khung của ``07_distill.py`` (dữ liệu, fold, nhãn lồng, cách chấm, bộ lưu đệm ``_tmp/distill``).
Đọc docs/06 mục 5 trước khi sửa tệp này.

LUẬT VIẾT TRƯỚC KHI CHẠY (không sửa sau khi thấy kết quả):
  Bước A - đo thầy trước (quy tắc 3). Hai thầy ứng viên, chấm ngoài fold trên 5 fold theo bang:
      deep2 = trung bình LightGBM không ràng buộc + FT-Transformer
      all5  = trung bình LightGBM + CatBoost + XGBoost + FT-Transformer + MLP
    Thầy "qua cổng" khi AUC-PR cao hơn mô hình triển khai và khoảng tin cậy 95% theo bang không chứa 0.
    Không thầy nào qua cổng -> DỪNG, không huấn luyện trò. Nhiều thầy qua -> lấy thầy AUC-PR cao nhất.
  Bước B - chỉ chạy khi có thầy qua cổng. Trò học nhãn lồng của thầy đó:
      a0.5, a0.8          : đúng tham số mô hình triển khai, trộn 50% / 80% nhãn mềm
      wide_a0.5           : trò rộng gấp đôi (num_leaves x2), trộn 50%
      wide_hard (đối chứng): cùng tham số rộng, nhãn 0/1 - để tách phần do tham số khỏi phần do chưng cất (quy tắc 11)
    Luật nhận giống vòng 1, so với mô hình triển khai: (1) AUC-PR hơn, khoảng tin cậy không chứa 0;
    (2) tìm thêm ít nhất 10 ca trên 10.000 người mời; (3) O/E trong 0,97 đến 1,03.
  Năm 2025 không được chấm ở đây.

    STROKE_ADVISOR_JOBS=7 python scripts/07b_distill_round2.py
"""
from __future__ import annotations

import importlib.util
import json
from itertools import combinations
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("distill_round1", Path(__file__).with_name("07_distill.py"))
d1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d1)

OUT = d1.ROOT / "reports" / "tables" / "distill_round2.json"
DEEP = ["ft_transformer", "mlp"]
for _key in DEEP:
    d1.TEACHERS[_key] = (d1.MODEL_SPECS[_key].make, d1.X)
CANDIDATE_TEACHERS = {"deep2": ["lgbm", "ft_transformer"],
                      "all5": ["lgbm", "catboost", "xgboost", "ft_transformer", "mlp"]}
K, n, valid, yv, say = d1.K, d1.n, d1.valid, d1.yv, d1.say


def full(member: str) -> np.ndarray:
    """Dự đoán ngoài fold của một thầy (5 lần học; học sâu chạy lần lượt vì chỉ có một GPU)."""
    oof = np.empty(n)
    for k in range(K):
        pred = d1.cached(f"T_{member}_full{k}", lambda k=k: d1.teacher_full(member, k))
        oof[valid[k]] = pred[valid[k]]
        say(f"  thầy {member} fold {k + 1}/{K} xong")
    return oof


def nested(member: str) -> np.ndarray:
    out = np.full((K, n), np.nan)
    for k, j in combinations(range(K), 2):
        pred = d1.cached(f"T_{member}_pair{k}{j}", lambda k=k, j=j: d1.teacher_pair(member, k, j))
        out[k, valid[j]], out[j, valid[k]] = pred[valid[j]], pred[valid[k]]
        say(f"  thầy {member} cặp ({k},{j}) xong")
    return out


def table(result: dict) -> None:
    print(f"\n{'biến thể':24s} {'AUC-PR':>7s} {'chênh':>8s} {'KTC 95%':>19s} {'ROC':>7s} {'ca/10k':>7s} {'O/E':>6s}")
    for name, r in result.items():
        print(f"{name:24s} {r['auc_pr']:7.4f} {r['d_auc_pr']:+8.4f} ({r['d_auc_pr_ci'][0]:+.4f}, "
              f"{r['d_auc_pr_ci'][1]:+.4f}) {r['roc_auc']:7.4f} {r['extra_cases_per_10k_invited']:+7.1f} "
              f"{r['observed_expected']:6.3f}", flush=True)


if __name__ == "__main__":
    control = np.load(d1.CACHE / "S_control.npy").astype(np.float64)
    members = sorted({m for group in CANDIDATE_TEACHERS.values() for m in group})
    oofs = {m: full(m) for m in members}
    scores = {"control": control, **{f"teacher_{m}": oofs[m] for m in members}}
    for name, group in CANDIDATE_TEACHERS.items():
        scores[f"teacher_{name}"] = np.mean([oofs[m] for m in group], axis=0)
    say("Bước A: chấm thầy...")
    stage_a = d1.evaluate(scores, "control")
    table(stage_a)
    gate = {name: bool(stage_a[f"teacher_{name}"]["d_auc_pr"] > 0 and stage_a[f"teacher_{name}"]["d_auc_pr_ci"][0] > 0)
            for name in CANDIDATE_TEACHERS}
    chosen = max((name for name in gate if gate[name]), key=lambda t: stage_a[f"teacher_{t}"]["auc_pr"], default=None)
    report = {"stage_a": stage_a, "gate": gate, "chosen_teacher": chosen, "stage_b": None, "passed": []}
    say(f"Cổng thầy: {gate}; chọn: {chosen}")

    if chosen:
        soft = np.mean([nested(m) for m in CANDIDATE_TEACHERS[chosen]], axis=0)
        mix = lambda alpha: (lambda k: alpha * soft[k] + (1 - alpha) * yv)  # noqa: E731
        students = {"control": control, f"teacher_{chosen}": scores[f"teacher_{chosen}"]}
        students["distill2_a0.5"] = d1.student_cv(f"r2_{chosen}_a0.5", mix(0.5))
        students["distill2_a0.8"] = d1.student_cv(f"r2_{chosen}_a0.8", mix(0.8))
        narrow = d1.PARAMS
        d1.PARAMS = {**narrow, "num_leaves": narrow["num_leaves"] * 2}
        students["wide_hard"] = d1.student_cv("r2_wide_hard", lambda k: yv)
        students["distill2_wide_a0.5"] = d1.student_cv(f"r2_{chosen}_wide_a0.5", mix(0.5))
        d1.PARAMS = narrow
        say("Bước B: chấm trò...")
        stage_b = d1.evaluate(students, "control")
        for name, r in stage_b.items():
            if name.startswith("distill2_"):
                r["passes_rule"] = bool(r["d_auc_pr"] > 0 and r["d_auc_pr_ci"][0] > 0
                                        and r["extra_cases_per_10k_invited"] >= d1.MIN_EXTRA_PER_10K
                                        and 0.97 <= r["observed_expected"] <= 1.03)
        table(stage_b)
        report["stage_b"] = stage_b
        report["passed"] = [name for name, r in stage_b.items() if r.get("passes_rule")]

    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    say(f"Qua luật: {report['passed'] or 'không có'} -> {OUT}")
