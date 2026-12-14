"""Giai đoạn 8d - Vòng 4: vài câu hỏi hợp lệ thêm vào biểu mẫu, chọn lồng trong kiểm định chéo.

Ở 08c, tập "19 + mọi biến nhóm A" (62 biến) là tập biến hợp lệ đầu tiên của dự án qua cả ba điều kiện của luật
trên dữ liệu phát triển: AUC-PR +0,0086 (khoảng tin cậy +0,0075 đến +0,0097), 13,6 ca trên 10.000 người mời,
O/E 0,994. Nhưng 62 biến không phải một biểu mẫu dùng được, và nhiều biến trong đó chỉ được hỏi ở một hoặc hai trong
ba năm (bộ câu hỏi luân phiên của BRFSS), nên chỗ thiếu của chúng mang theo thông tin "năm nào", thứ không có ở nơi
triển khai. Vòng này hỏi: vài nhóm câu hỏi nào giữ được phần lớn mức tăng đó?

Vì đã thấy kết quả sàng từng biến (08b) và kết quả 08c, chọn tay một tập con rồi chấm trên cùng các fold sẽ lạc
quan. Vì vậy việc chọn được làm LỒNG: với mỗi fold ngoài k, chỉ dữ liệu của 4 fold còn lại được dùng để xếp hạng
nhóm câu hỏi, rồi mô hình của tập đã chọn chấm fold k. Con số báo cáo là dự đoán ngoài fold của cả thủ tục chọn.

LUẬT VIẾT TRƯỚC KHI CHẠY (không sửa sau khi thấy kết quả):
  1. Nhóm câu hỏi (FAMILIES) là cách biểu mẫu sẽ hỏi: mỗi nhóm gồm các biến BRFSS sinh ra từ cùng một hoặc vài câu
     hỏi. Chỉ biến nhóm A đã sàng ở 08b, và chỉ biến được hỏi ở cả ba năm 2019, 2021, 2023 với độ phủ năm thấp nhất
     ít nhất bằng nửa năm cao nhất (ELIGIBLE_RATIO). Biến hỏi luân phiên bị loại (hoạt động thể lực chi tiết, ăn
     uống, thuốc lá điện tử, viêm gan, COVID).
  2. Hai nhánh: "chan_doan" = chỉ chẩn đoán và nhân trắc (hen, ung thư, viêm khớp, tuổi phát hiện đái tháo đường,
     chiều cao và cân nặng, có thai); "tat_ca" = thêm rượu và thuốc lá chi tiết. Rượu và thuốc lá là hành vi có thể
     đổi SAU đột quỵ (người bệnh bỏ rượu, bỏ thuốc), nên số đo cắt ngang của chúng có thể là nhân quả ngược.
  3. Thủ tục chọn trong mỗi fold ngoài k: học LightGBM (tham số triển khai, ba ràng buộc ô nhiễm, biến thêm không
     ràng buộc) trên 4 fold kia với 19 đầu vào + mọi biến của nhánh; cộng độ lợi (gain) của các biến theo nhóm; lấy
     K nhóm đứng đầu; học lại với 19 + các biến của K nhóm đó; chấm fold k. K thuộc KS; K bằng số nhóm của nhánh là
     chính mô hình đủ nhóm.
  4. Mỗi (nhánh, K) là một ứng viên, chấm bằng luật ba điều kiện như mọi vòng: khoảng tin cậy 95% của chênh AUC-PR
     (500 lần lấy mẫu lại theo bang) nằm trên 0; ít nhất 10 ca thêm trên 10.000 người mời; O/E trong 0,97 đến 1,03.
     Có 8 ứng viên, tức 8 lần thử.
  5. Ứng viên được đề nghị: trong các ứng viên qua luật, ưu tiên nhánh "chan_doan", rồi K nhỏ nhất, và chỉ khi K
     nhóm được chọn giống nhau ở ít nhất 4 trong 5 fold (thủ tục chọn ổn định). Nếu không có ứng viên như vậy thì
     không đề nghị gì.
  6. Không đổi mô hình triển khai, không chấm năm 2025. Nếu có ứng viên được đề nghị: dừng, trình người dùng (thêm
     câu hỏi là đổi biểu mẫu và ứng dụng), và chỉ chấm 2025 một lần khi người dùng đồng ý.

    python scripts/08d_compact_inputs.py            # cần 08b đã chạy (fold, đối chứng)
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

ROOT, CACHE, WORK = s8.ROOT, s8.CACHE, s8.WORK
SCREEN = ROOT / "reports" / "tables" / "round3_variable_screen.json"
OUT = ROOT / "reports" / "tables" / "round4_compact_inputs.json"
POOL, THREADS = p8.POOL, p8.THREADS
ELIGIBLE_RATIO = 0.5
FAMILIES = {
    "ruou": "ALCDAY AVEDRNK3 DRNK3GE5 MAXDRNKS DRNKANY DROCDY _DRNKWK _RFBING",
    "thuoc_la_chi_tiet": "SMOKE100 SMOKDAY2 LASTSMK2 STOPSMK2 USENOW3 ECIGNOW CURECIG LCSFIRST LCSLAST LCSNUMCG MENTCIGS",
    "hen": "ASTHMA3 ASTHNOW _ASTHMS1 _CASTHM1 _LTASTH1",
    "ung_thu": "CHCOCNC CHCSCNC CNCRAGE CNCRDIFF CNCRTYP",
    "viem_khop": "HAVARTH _DRDXAR",
    "dai_thao_duong_chi_tiet": "DIABAGE DIABTYPE DIABEYE FEETSORE",
    "nhan_trac": "HTIN4 WTKG3",
    "co_thai": "PREGNANT",
    "viem_gan": "TOLDHEPC HAVEHEPB",
    "covid": "COVIDPO1",
    "the_luc_chi_tiet": "PAMIN PAVIGM _PA150R _PA3002 _PA300R _PACAT _PAINDX _PAREC _PASTAE _PASTRNG STRENGTH STRFREQ_ FC601_",
    "an_uong": "FRUTDA2_ FTJUDA2_ GRENDA1_ FRNCHDA_ POTADA1_ VEGEDA2_ _FRUTSU1 _VEGESU1 _FRTLT1A _VEGLT1A",
}
BEHAVIOUR = {"ruou", "thuoc_la_chi_tiet"}
KS = (1, 2, 3)
T0 = time.time()


def say(text: str) -> None:
    print(f"[{time.time() - T0:6.0f}s] {text}", flush=True)


def arms() -> tuple[dict[str, dict[str, list[str]]], dict]:
    """Nhóm câu hỏi dùng được của mỗi nhánh, sau khi bỏ biến không được hỏi đủ ba năm."""
    screened = {r["name"] for r in json.loads(SCREEN.read_text(encoding="utf-8"))["results"] if r["class"] == "A"}
    info = {c["name"]: c for c in json.loads((CACHE / "wide_dev_columns.json").read_text(encoding="utf-8"))["columns"]}
    family_of = {v: f for f, names in FAMILIES.items() for v in names.split()}
    unassigned = sorted(screened - set(family_of))
    if unassigned:
        raise SystemExit(f"Biến nhóm A chưa có nhóm câu hỏi: {unassigned}")
    kept, dropped = {}, {}
    for f, names in FAMILIES.items():
        for v in names.split():
            if v not in screened:
                dropped[v] = "không được sàng ở 08b (độ phủ dưới 2%)"
                continue
            by_year = list(info[v]["coverage_by_year"].values())
            if min(by_year) <= 0 or min(by_year) < ELIGIBLE_RATIO * max(by_year):
                dropped[v] = f"không hỏi đủ ba năm (độ phủ theo năm {info[v]['coverage_by_year']})"
                continue
            kept.setdefault(f, []).append(v)
    out = {"tat_ca": kept, "chan_doan": {f: v for f, v in kept.items() if f not in BEHAVIOUR}}
    return out, dropped


def _fit(columns: list[str], train: np.ndarray, valid: np.ndarray, k: int, threads: int):
    from lightgbm import LGBMClassifier

    s = s8._state()
    spec = {"base": True, "columns": columns}
    model = LGBMClassifier(random_state=s["seed"], n_jobs=threads, verbose=-1, subsample_freq=1, **s["params"],
                           monotone_constraints=list(s["mono"]) + [0] * len(columns), monotone_constraints_method="advanced")
    model.fit(p8._matrix(spec, train, k), s["y"][train])
    return model, model.predict_proba(p8._matrix(spec, valid, k))[:, 1].astype(np.float32)


def _save(name: str, k: int, pred: np.ndarray) -> None:
    path = WORK / "pred" / f"{name}__{k}.npy"
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, pred)
    tmp.rename(path)


def select_and_fit(arm: str, families: dict[str, list[str]], k: int, threads: int) -> dict:
    """Thủ tục chọn lồng cho fold ngoài k: xếp hạng nhóm câu hỏi chỉ trên 4 fold kia."""
    record = WORK / f"round4_{arm}__{k}.json"
    if record.exists():
        return json.loads(record.read_text(encoding="utf-8"))
    t0 = time.time()
    s = s8._state()
    train, valid = np.flatnonzero(s["fold_of"] != k), np.flatnonzero(s["fold_of"] == k)
    columns = [v for names in families.values() for v in names]
    model, pred = _fit(columns, train, valid, k, threads)
    _save(f"R4_{arm}_K{len(families)}", k, pred)
    gain = model.booster_.feature_importance(importance_type="gain")[-len(columns):]
    by_family = {f: float(sum(g for v, g in zip(columns, gain) if v in names)) for f, names in families.items()}
    ranking = sorted(by_family, key=lambda f: -by_family[f])
    for K in KS:
        if K < len(families):
            chosen = [v for f in ranking[:K] for v in families[f]]
            _save(f"R4_{arm}_K{K}", k, _fit(chosen, train, valid, k, threads)[1])
    out = {"arm": arm, "fold": k, "gain_by_family": by_family, "ranking": ranking, "seconds": round(time.time() - t0)}
    record.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    if not (WORK / "control_rows.npy").exists():
        raise SystemExit("Chạy scripts/08b_screen_variables.py trước (cần đối chứng và các fold).")
    arm_families, dropped = arms()
    K = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))["K"]
    for arm, fams in arm_families.items():
        say(f"nhánh {arm}: {len(fams)} nhóm, {sum(map(len, fams.values()))} biến: "
            + "; ".join(f"{f} ({' '.join(v)})" for f, v in fams.items()))
    say(f"bỏ {len(dropped)} biến: " + ", ".join(sorted(dropped)))
    with ProcessPoolExecutor(POOL) as pool:
        futures = [pool.submit(select_and_fit, arm, fams, k, THREADS) for arm, fams in arm_families.items() for k in range(K)]
        records = []
        for future in as_completed(futures):
            r = future.result()
            records.append(r)
            say(f"  xong {r['arm']} fold {r['fold']}: thứ hạng {' > '.join(r['ranking'])} ({r['seconds']}s)")

    fold_of = np.load(WORK / "fold_of.npy")
    names, meta = [], {}
    for arm, fams in arm_families.items():
        ranks = [r["ranking"] for r in sorted(records, key=lambda r: r["fold"]) if r["arm"] == arm]
        for Kc in sorted({*[x for x in KS if x < len(fams)], len(fams)}):
            name = f"R4_{arm}_K{Kc}"
            assert s8.assemble(name, fold_of, K), name
            chosen = [tuple(sorted(r[:Kc])) for r in ranks]
            modal = max(set(chosen), key=chosen.count)
            meta[name] = {"arm": arm, "K": Kc, "chosen_by_fold": [list(c) for c in chosen], "modal_set": list(modal),
                          "folds_with_modal_set": chosen.count(modal),
                          "n_columns": 19 + sum(len(fams[f]) for f in modal)}
            names.append(name)
    say(f"chấm {len(names)} ứng viên, {s8.N_BOOT} lần lấy mẫu lại theo bang...")
    with ProcessPoolExecutor(len(names)) as pool:
        results = {r["name"]: r for r in pool.map(s8.evaluate_one, names)}
    for name, r in results.items():
        r.update(meta[name])
        r["passes_rule"] = bool(r["d_auc_pr_ci"][0] > 0 and r["extra_cases_per_10k_invited"] >= s8.MIN_EXTRA_PER_10K
                                and 0.97 <= r["observed_expected"] <= 1.03)
        r["stable"] = r["folds_with_modal_set"] >= 4
    order = sorted(results.values(), key=lambda r: (r["arm"] != "chan_doan", r["K"]))
    proposal = next((r["name"] for r in order if r["passes_rule"] and r["stable"]), None)
    control = np.load(WORK / "control_rows.npy")[0]
    OUT.write_text(json.dumps({
        "rule": {"min_extra_cases_per_10k": s8.MIN_EXTRA_PER_10K, "oe_range": [0.97, 1.03], "n_boot": s8.N_BOOT,
                 "eligible_ratio": ELIGIBLE_RATIO, "ks": KS, "tries": len(names), "stable_if_folds_at_least": 4},
        "control": {"auc_pr": float(control[0]), "roc_auc": float(control[1])},
        "arms": arm_families, "dropped": dropped, "selection": records, "candidates": results, "proposal": proposal,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\nđối chứng: AUC-PR {control[0]:.4f}, ROC-AUC {control[1]:.4f}")
    print(f"{'ứng viên':24s} {'số biến':>7s} {'AUC-PR':>7s} {'chênh':>8s} {'KTC 95%':>20s} {'ROC':>7s} {'ca/10k':>7s} {'O/E':>6s} {'ổn định':>8s}  qua luật  nhóm chọn nhiều nhất")
    for r in order:
        print(f"{r['name']:24s} {r['n_columns']:7d} {r['auc_pr']:7.4f} {r['d_auc_pr']:+8.4f} ({r['d_auc_pr_ci'][0]:+.4f}, {r['d_auc_pr_ci'][1]:+.4f}) "
              f"{r['roc_auc']:7.4f} {r['extra_cases_per_10k_invited']:+7.1f} {r['observed_expected']:6.3f} {r['folds_with_modal_set']:>6d}/5  "
              f"{'CÓ' if r['passes_rule'] else 'không':8s} {', '.join(r['modal_set'])}")
    say(f"Ứng viên được đề nghị: {proposal or 'không có'} -> {OUT}")


if __name__ == "__main__":
    main()
