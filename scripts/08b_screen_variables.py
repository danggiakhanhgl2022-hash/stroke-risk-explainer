"""Giai đoạn 8b - Sàng toàn bộ biến của BRFSS: mỗi biến thêm bao nhiêu thông tin khi đặt cạnh 19 đầu vào?

Mười bốn lần huấn luyện và hai vòng chưng cất cho cùng một kết luận: với 19 đầu vào, đổi cách học không thêm
được gì đáng kể. Thứ duy nhất còn có thể nâng kết quả là THÔNG TIN MỚI. Kịch bản này đo lần lượt từng biến
của bảng hỏi BRFSS: giữ nguyên mô hình triển khai (tham số, ràng buộc, tiền xử lý), thêm đúng MỘT biến, chấm
ngoài fold trên 5 fold theo bang, so với mô hình triển khai.

CHỈ dùng dữ liệu phát triển 2019-2023. Năm 2025 không được đọc ở đây.

LUẬT VIẾT TRƯỚC KHI CHẠY (không sửa sau khi thấy kết quả):
  1. Mỗi biến được xếp vào một nhóm TRƯỚC khi đo (bảng ``CLASSES`` bên dưới, xếp theo nội dung câu hỏi):
       A0  đã nằm trong 19 đầu vào, hoặc là biến CDC tính lại từ chúng (kỳ vọng: gần 0; dùng để kiểm khung)
       A   đầu vào hợp lệ: bệnh mạn tính được chẩn đoán, thói quen, nhân trắc - có trước đột quỵ và hỏi được
           khi khám sức khỏe định kỳ
       B   tình trạng sức khỏe và chức năng hiện tại (tự đánh giá sức khỏe, số ngày không khỏe, khó đi lại,
           khó nhớ, té ngã...): có thể là HẬU QUẢ của đột quỵ
       M   thuốc và việc chăm sóc sau chẩn đoán (thuốc huyết áp, thuốc mỡ máu, aspirin, lời dặn của bác sĩ)
       C   hoàn cảnh kinh tế xã hội và nhân khẩu (học vấn, thu nhập, việc làm, hôn nhân, nhà ở, bảo hiểm,
           chủng tộc...)
       D   tiếp cận và dùng dịch vụ y tế (khám định kỳ, tiêm chủng, tầm soát)
       S   tiền sử nhạy cảm, không hỏi được ở nơi làm việc (trải nghiệm tuổi thơ, cần sa, súng trong nhà...)
       G   địa lý (bang, thành thị hay nông thôn)
       O   hành vi khác, không có cơ sở y văn là yếu tố nguy cơ đột quỵ
       N   đối chứng âm: tháng lập tệp, cột nhiễu ngẫu nhiên, cột xáo trộn - không thể mang thông tin
     Biến có độ phủ dưới 2% số hồ sơ, biến hành chính và bản thô của biến đã có bản tính sẵn không được sàng.
  2. Kết quả sàng là một BẢN ĐỒ THÔNG TIN, không phải danh sách ứng viên. Chỉ biến nhóm A mới có thể được đề
     xuất đưa vào mô hình, và phải qua đủ luật của vòng 1 và 2 khi so với mô hình triển khai:
       (1) AUC-PR cao hơn, khoảng tin cậy 95% (lấy mẫu lại theo bang) không chứa 0;
       (2) tìm thêm ít nhất 10 ca trên 10.000 người mời, khi mời đúng số người đối chứng mời ở ngưỡng 80%;
       (3) O/E trong khoảng 0,97 đến 1,03.
     Sàng hơn 200 biến thì sẽ có biến "thắng" nhờ may. Vì vậy một biến nhóm A chỉ được coi là có tín hiệu khi
     chênh AUC-PR của nó còn LỚN HƠN mức cao nhất trong các đối chứng âm (nhóm N).
  3. Biến nhóm B, M, C, D, S, G, O không bao giờ thành đầu vào của mô hình triển khai, dù điểm tăng bao nhiêu:
     con số của chúng chỉ để biết các bài đã công bố lấy điểm từ đâu.
  4. Không biến nào qua luật: giữ mô hình triển khai, không đụng tới năm 2025.

    python scripts/08_wide_data.py                       # một lần, dựng bộ rộng
    python scripts/08b_screen_variables.py               # sàng; chạy lại thì tiếp tục từ chỗ dừng
    python scripts/08b_screen_variables.py --report      # chỉ chấm những biến đã xong đủ 5 fold
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CACHE = ROOT.parent / "_tmp" / "round3"
WORK = CACHE / "screen"
OUT = ROOT / "reports" / "tables" / "round3_variable_screen.json"
MIN_COVERAGE = 0.02
N_BOOT = 500
MIN_EXTRA_PER_10K = 10.0
WORKERS = int(os.getenv("STROKE_ADVISOR_WORKERS") or os.cpu_count() or 4)
SYNTHETIC = ("NOISE1", "NOISE2", "NOISE3", "SHUFFLE1", "SHUFFLE2")   # đối chứng âm dựng thêm
SHUFFLE_SOURCE = "GENHLTH"                                             # cột bị xáo trộn để làm đối chứng âm

CLASS_LABELS = {
    "A0": "đã có trong 19 đầu vào hoặc tính lại từ chúng",
    "A": "đầu vào hợp lệ: bệnh mạn tính, thói quen, nhân trắc",
    "B": "tình trạng sức khỏe và chức năng hiện tại (có thể là hậu quả của đột quỵ)",
    "M": "thuốc và chăm sóc sau chẩn đoán",
    "C": "hoàn cảnh kinh tế xã hội và nhân khẩu",
    "D": "tiếp cận và dùng dịch vụ y tế",
    "S": "tiền sử nhạy cảm, không hỏi được ở nơi làm việc",
    "G": "địa lý",
    "O": "hành vi khác, không có cơ sở y văn",
    "N": "đối chứng âm",
}
ELIGIBLE = ("A",)   # chỉ nhóm này mới có thể thành đầu vào

# Bảng phân loại, viết TRƯỚC khi chạy. Tên là tên chung của 08_wide_data.py (đã bỏ số đuôi đổi theo năm).
CLASSES: dict[str, str] = {
    "A0": """ADDEPEV3 BPHIGH CHCCOPD CHCKDNY2 CVDCRHD4 CVDINFR4 DIABETE4 EXERANY2 TOLDHI SEXVAR _SEX BIRTHSEX _AGE80
             _AGEG5YR _AGE65YR _AGE_G _BMI5 _BMI5CAT _RFBMI5 _MICHD _RFHYPE _RFCHOL _RFDRHV _SMOKER3 _RFSMOK3 _TOTINDA
             PREDIAB MAXVO21_""",
    "A": """ASTHMA3 ASTHNOW _ASTHMS1 _CASTHM1 _LTASTH1 HAVARTH _DRDXAR CHCOCNC CHCSCNC CNCRAGE CNCRDIFF CNCRTYP TOLDHEPC
            HAVEHEPB DIABAGE DIABTYPE DIABEYE FEETSORE COVIDPO1 SMOKE100 SMOKDAY2 LASTSMK2 STOPSMK2 USENOW3 ECIGNOW
            CURECIG LCSFIRST LCSLAST LCSNUMCG MENTCIGS ALCDAY AVEDRNK3 DRNK3GE5 MAXDRNKS DRNKANY DROCDY _DRNKWK _RFBING
            PAMIN PAVIGM _PA150R _PA3002 _PA300R _PACAT _PAINDX _PAREC _PASTAE _PASTRNG STRENGTH STRFREQ_ FC601_
            FRUTDA2_ FTJUDA2_ GRENDA1_ FRNCHDA_ POTADA1_ VEGEDA2_ _FRUTSU1 _VEGESU1 _FRTLT1A _VEGLT1A HTIN4 WTKG3
            PREGNANT""",
    "B": """GENHLTH _RFHLTH PHYSHLTH _PHYS14D MENTHLTH _MENT14D POORHLTH BLIND DEAF DECIDE DIFFWALK DIFFDRES DIFFALON
            CIMEMLO FALL12MN FALLINJ5 LMTJOIN3 ARTHDIS2 JOINPAI2 _LMTACT _LMTWRK COVIDACT COVIDSM1 LSATISFY CDDISCU1
            CDHOUS1 CDSOCIA1 CDWORRY""",
    "M": """BPMEDS CHOLMED ASPIRIN INSULIN1 DRADVISE WTCHSALT HOMBPCHK HOMRGCHK WHEREBP SHAREBP CHKHEMO3 EYEEXAM1
            FEETCHK FEETCHK3 DOCTDIAB BLDSUGAR DIABEDU DIABEYE1 ARTHEXER ARTHEDU""",
    "C": """EDUCA _EDUCAG EMPLOY1 INCOME _INCOMG MARITAL RENTHOM1 VETERAN3 CHILDREN _CHLDCNT HHADULT NUMADULT NUMMEN
            NUMWOMEN HLTHPLN _HCVU65 HLTHCVR1 PRIMINS MEDCOST FOODSTMP SDHBILLS SDHEMPLY SDHFOOD1 SDHSTRE1 SDHTRNSP
            SDHUTILS SDLONELY EMTSUPRT CAREGIV1 CRGVALZD CRGVEXPT CRGVHOU1 CRGVHRS1 CRGVLNG1 CRGVPER1 CRGVPRB3 CRGVREL4
            _RACE _RACEG21 _RACEGR3 _RACEPRV _RACE_G1 _MRACE1 _PRACE1 _HISPANC _IMPRACE RRATWRK2 RRCLASS3 RRCOGNT2
            RRHCARE4 RRPHYSM2 RRTREAT SOMALE SOFEMALE TRNSGNDR QSTLANG""",
    "D": """CHECKUP1 PERSDOC CHOLCHK _CHOLCH FLUSHOT7 _FLSHOT7 PNEUVAC4 _PNEUMO3 SHINGLE2 TETANUS1 HIVTST7 _AIDTST4
            HPVADVC COVIDVA1 COVIDNU2 COVACGE1 IMFVPLA2 LCSCTSCN LCSCTSC1 HADSIGM PSATEST1 PCSTALK PDIABTST PDIABTS1
            ASBIADVC ASBIALCH ASBIBING ASBIDRNK ASBIRDUC""",
    "S": """ACEADNED ACEADSAF ACEDEPRS ACEDIVRC ACEDRINK ACEDRUGS ACEHURT1 ACEHVSEX ACEPRISN ACEPUNCH ACESWEAR ACETOUCH
            ACETTHEM HIVRISK5 MARIJAN1 USEMRJN FIREARM5 GUNLOAD DRNKDRI2 _DRNKDRV PFPPRVN3 TYPCNTR8""",
    "G": "_STATE _METSTAT _URBSTAT MSCODE",
    "O": "SEATBELT _RFSEAT2 _RFSEAT3 HEATTBCO",
    "N": "FMONTH " + " ".join(SYNTHETIC),
}
# Không sàng: biến hành chính, cờ thiếu dữ liệu, và bản thô của biến đã có bản CDC tính sẵn (đã sàng bản tính sẵn).
NOT_SCREENED = set("""CELLFON5 LANDLINE _DUALUSE PAMISS2_ PAMISS3_ _FRT16A _VEG23A _FRTRES1 _VEGRES1 _FRUITE1
    _VEGETE1 _MISFRT1 _MISVEG1 _CPRACE1 FRUIT2 FRUITJU2 FVGREEN1 FRENCHF1 POTATOE1 VEGETAB2 EXERHMM1 EXERHMM2
    EXEROFT1 EXEROFT2 EXRACT11 EXRACT12 EXRACT21 EXRACT22 PADUR1_ PADUR2_ PAFREQ1_ PAFREQ2_ PAMIN12_ PAMIN13_
    PAMIN22_ PAMIN23_ PAVIG12_ PAVIG13_ PAVIG22_ PAVIG23_ _MINAC11 _MINAC12 _MINAC21 _MINAC22 ACTIN12_ ACTIN13_
    ACTIN22_ ACTIN23_ METVL11_ METVL12_ METVL21_ METVL22_""".split())
CLASS_OF = {name: cls for cls, names in CLASSES.items() for name in names.split()}
T0 = time.time()


def say(text: str) -> None:
    print(f"[{time.time() - T0:6.0f}s] {text}", flush=True)


# --- Phần chạy trong tiến trình con (không nạp gói của dự án: chỉ numpy và lightgbm) --------------------------
_S: dict = {}


def _state() -> dict:
    if not _S:
        meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
        _S.update(meta)
        _S["wide"] = np.load(CACHE / "wide_dev.npy", mmap_mode="r")
        _S["y"] = np.load(WORK / "y.npy")
        _S["fold_of"] = np.load(WORK / "fold_of.npy")
        _S["base"] = [np.load(WORK / f"base_{k}.npy", mmap_mode="r") for k in range(meta["K"])]
    return _S


def column(name: str) -> np.ndarray | None:
    """Giá trị của một biến trên toàn bộ dữ liệu phát triển; ``CONTROL`` = không thêm biến nào."""
    s = _state()
    if name == "CONTROL":
        return None
    if name.startswith("NOISE"):
        return np.random.default_rng(1000 + int(name[-1])).standard_normal(len(s["y"])).astype(np.float32)
    if name.startswith("SHUFFLE"):
        source = np.asarray(s["wide"][:, s["index"][SHUFFLE_SOURCE]], dtype=np.float32)
        return np.random.default_rng(2000 + int(name[-1])).permutation(source)
    return np.asarray(s["wide"][:, s["index"][name]], dtype=np.float32)


def fit_fold(name: str, k: int) -> tuple[str, int, float]:
    """Mô hình triển khai + một biến, học trên mọi fold trừ k, chấm fold k."""
    path = WORK / "pred" / f"{name}__{k}.npy"
    if path.exists():
        return name, k, 0.0
    from lightgbm import LGBMClassifier

    t0 = time.time()
    s = _state()
    train, valid = np.flatnonzero(s["fold_of"] != k), np.flatnonzero(s["fold_of"] == k)
    base, extra, mono = s["base"][k], column(name), list(s["mono"])
    if extra is None:
        x_train, x_valid = base[train], base[valid]
    else:
        x_train, x_valid = np.column_stack([base[train], extra[train]]), np.column_stack([base[valid], extra[valid]])
        mono.append(0)
    model = LGBMClassifier(random_state=s["seed"], n_jobs=1, verbose=-1, subsample_freq=1, **s["params"],
                           monotone_constraints=mono, monotone_constraints_method="advanced")
    model.fit(x_train, s["y"][train])
    pred = model.predict_proba(x_valid)[:, 1].astype(np.float32)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, pred)
    tmp.rename(path)
    return name, k, time.time() - t0


def _prep(score: np.ndarray, y: np.ndarray):
    order = np.argsort(-score, kind="stable")
    sorted_score = score[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_score)), len(score) - 1]   # vị trí cuối của mỗi mức điểm trùng nhau
    return order, ends, y[order]


def _metrics(prep, w: np.ndarray, invited: float) -> tuple[float, float, float]:
    """AUC-PR, ROC-AUC và số ca trong ``invited`` người đứng đầu, có trọng số (cùng công thức với 07_distill.py)."""
    order, ends, ys = prep
    ws = w[order]
    tp_all, fp_all = np.cumsum(ws * ys), np.cumsum(ws * (1 - ys))
    tp, fp = tp_all[ends], fp_all[ends]
    precision = tp / np.maximum(tp + fp, 1e-12)
    ap = float(np.sum(np.diff(np.r_[0.0, tp]) * precision) / tp[-1])
    auc = float(np.sum(np.diff(np.r_[0.0, fp]) * (tp + np.r_[0.0, tp[:-1]]) / 2) / (tp[-1] * fp[-1]))
    cut = min(int(np.searchsorted(tp_all + fp_all, invited)), len(ys) - 1)
    return ap, auc, float(tp_all[cut])


def _weights(b: int) -> np.ndarray:
    s = _S
    return np.ones(len(s["yv"])) if b == 0 else s["counts"][b - 1][s["state_of"]].astype(np.float64)


def _eval_state() -> dict:
    if "yv" not in _S:
        _S["yv"] = np.load(WORK / "y.npy").astype(np.float64)
        _S["state_of"] = np.load(WORK / "state_of.npy")
        _S["counts"] = np.load(WORK / "boot_counts.npy")
        _S["fold_of"] = np.load(WORK / "fold_of.npy")
        control = WORK / "control_rows.npy"
        _S["control_rows"] = np.load(control) if control.exists() else None
    return _S


def control_rows() -> np.ndarray:
    """Với mỗi bộ trọng số: AUC-PR, ROC-AUC, số ca tìm được và số người mời của đối chứng ở ngưỡng 80%."""
    s = _eval_state()
    score = np.load(WORK / "oof_CONTROL.npy").astype(np.float64)
    prep = _prep(score, s["yv"])
    # Ngưỡng cao nhất mà đối chứng vẫn tìm được 80% số ca (cùng định nghĩa với evaluation.threshold_for_recall).
    order, _, ys = prep
    need = int(np.searchsorted(np.cumsum(ys), 0.80 * ys.sum()))
    flagged = score >= score[order][need]
    rows = []
    for b in range(N_BOOT + 1):
        w = _weights(b)
        invited = float(w[flagged].sum())
        rows.append((*_metrics(prep, w, invited), invited))
    return np.array(rows)


def evaluate_one(name: str) -> dict:
    s = _eval_state()
    base = s["control_rows"]
    score = np.load(WORK / f"oof_{name}.npy").astype(np.float64)
    prep = _prep(score, s["yv"])
    rows = np.array([_metrics(prep, _weights(b), base[b, 3]) for b in range(N_BOOT + 1)])
    d_ap, d_auc = rows[:, 0] - base[:, 0], rows[:, 1] - base[:, 1]
    extra = (rows[:, 2] - base[:, 2]) / base[:, 3] * 10_000
    ci = lambda v: [float(np.quantile(v[1:], 0.025)), float(np.quantile(v[1:], 0.975))]  # noqa: E731
    return {"name": name, "auc_pr": float(rows[0, 0]), "roc_auc": float(rows[0, 1]),
            "d_auc_pr": float(d_ap[0]), "d_auc_pr_ci": ci(d_ap), "d_roc_auc": float(d_auc[0]), "d_roc_auc_ci": ci(d_auc),
            "extra_cases_per_10k_invited": float(extra[0]), "extra_cases_ci": ci(extra),
            "observed_expected": float(s["yv"].sum() / score.sum())}


# --- Phần chạy trong tiến trình chính ------------------------------------------------------------------------
def prepare() -> dict:
    """Ghi ra đĩa những gì tiến trình con cần: nhãn, fold, 19 đầu vào đã tiền xử lý theo từng fold, tham số."""
    from stroke_advisor import config, training
    from stroke_advisor.modeling import MONOTONE_ENVIRONMENT, monotone_vector
    from stroke_advisor.prediction_engine import PredictionEngine
    from stroke_advisor.preprocessing import build_preprocessor

    info = json.loads((CACHE / "wide_dev_columns.json").read_text(encoding="utf-8"))
    columns = {c["name"]: c for c in info["columns"]}
    (WORK / "pred").mkdir(parents=True, exist_ok=True)
    index = {c["name"]: i for i, c in enumerate(info["columns"])}
    absent = sorted(n for n in CLASS_OF if n not in columns and n not in SYNTHETIC)
    if absent:
        raise SystemExit(f"Tên trong bảng phân loại không có trong bộ rộng (gõ sai?): {' '.join(absent)}")
    if (WORK / "meta.json").exists():
        if json.loads((WORK / "meta.json").read_text(encoding="utf-8"))["index"] != index:
            raise SystemExit(f"Bộ rộng đã đổi sau khi bắt đầu sàng: xoá {WORK} rồi chạy lại.")
    else:
        dev, _test_not_used, folds = training._load(False, say)
        del _test_not_used
        assert len(dev) == info["rows"]
        fold_of = np.empty(len(dev), dtype=np.int8)
        for k, (_, valid) in enumerate(folds):
            fold_of[valid] = k
        for k, (train, _) in enumerate(folds):
            pre = build_preprocessor().fit(dev.X.iloc[train])
            np.save(WORK / f"base_{k}.npy", pre.transform(dev.X).astype(np.float32))
        states, state_of = np.unique(np.asarray(dev.groups), return_inverse=True)
        rng = np.random.default_rng(config.RANDOM_STATE)
        counts = np.stack([np.bincount(rng.integers(0, len(states), len(states)), minlength=len(states))
                           for _ in range(N_BOOT)])
        np.save(WORK / "y.npy", dev.y.to_numpy().astype(np.int8))
        np.save(WORK / "fold_of.npy", fold_of)
        np.save(WORK / "state_of.npy", state_of.astype(np.int16))
        np.save(WORK / "boot_counts.npy", counts.astype(np.int16))
        meta = {"K": len(folds), "seed": config.RANDOM_STATE, "params": PredictionEngine.load().metadata["params"],
                "mono": monotone_vector(MONOTONE_ENVIRONMENT), "index": index}
        (WORK / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return columns


def screening_list(columns: dict) -> list[str]:
    usable = {name for name, c in columns.items() if c["coverage"] >= MIN_COVERAGE and name not in NOT_SCREENED}
    unclassified = sorted(usable - set(CLASS_OF))
    if unclassified:
        raise SystemExit(f"Chưa phân loại (phải xếp nhóm TRƯỚC khi đo): {' '.join(unclassified)}")
    order = {cls: i for i, cls in enumerate(["N", "A0", "A", "B", "M", "C", "D", "G", "O", "S"])}
    names = [n for n in CLASS_OF if n in usable or n in SYNTHETIC]
    # Biến phủ đủ dữ liệu chạy trước, để báo cáo giữa chừng có những biến quan trọng nhất.
    return sorted(names, key=lambda n: (order[CLASS_OF[n]], -(columns[n]["coverage"] if n in columns else 1.0), n))


def assemble(name: str, fold_of: np.ndarray, K: int) -> bool:
    parts = [WORK / "pred" / f"{name}__{k}.npy" for k in range(K)]
    if not all(p.exists() for p in parts):
        return False
    oof = np.empty(len(fold_of), dtype=np.float32)
    for k, p in enumerate(parts):
        oof[fold_of == k] = np.load(p)
    np.save(WORK / f"oof_{name}.npy", oof)
    return True


def main() -> None:
    report_only = "--report" in sys.argv
    columns = prepare()
    names = screening_list(columns)
    meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    K, fold_of = meta["K"], np.load(WORK / "fold_of.npy")
    say(f"{len(names)} biến được sàng ({', '.join(f'{c}: {sum(CLASS_OF[n] == c for n in names)}' for c in CLASSES)}); "
        f"{K} fold theo bang; {WORKERS} tiến trình")

    if not report_only:
        tasks = [(name, k) for name in ["CONTROL", *names] for k in range(K)
                 if not (WORK / "pred" / f"{name}__{k}.npy").exists()]
        say(f"còn {len(tasks)} lần huấn luyện")
        done, spent = 0, []
        with ProcessPoolExecutor(WORKERS) as pool:
            for future in as_completed([pool.submit(fit_fold, *task) for task in tasks]):
                name, k, seconds = future.result()
                done += 1
                spent.append(seconds)
                if done in (1, 5) or done % 50 == 0 or done == len(tasks):
                    left = (len(tasks) - done) * float(np.mean(spent)) / WORKERS
                    say(f"  {done}/{len(tasks)} xong (vừa xong {name} fold {k}, {seconds:.0f}s mỗi lần); còn khoảng {left / 60:.0f} phút")

    ready = [name for name in ["CONTROL", *names] if assemble(name, fold_of, K)]
    if "CONTROL" not in ready:
        raise SystemExit("Đối chứng chưa xong.")
    ready.remove("CONTROL")
    # Kiểm khung: đối chứng dựng lại ở đây phải cho đúng điểm của mô hình triển khai đã chấm ở vòng 1.
    from sklearn.metrics import average_precision_score, roc_auc_score

    yv = np.load(WORK / "y.npy")
    control = np.load(WORK / "oof_CONTROL.npy").astype(np.float64)
    rows = control_rows()
    np.save(WORK / "control_rows.npy", rows)
    assert abs(rows[0, 0] - average_precision_score(yv, control)) < 1e-9
    assert abs(rows[0, 1] - roc_auc_score(yv, control)) < 1e-9
    reference = ROOT.parent / "_tmp" / "distill" / "S_control.npy"
    harness = None
    if reference.exists():
        harness = float(average_precision_score(yv, np.load(reference)))
        say(f"kiểm khung: đối chứng ở đây AUC-PR {rows[0, 0]:.4f}, ở vòng 1 là {harness:.4f}")
        assert abs(rows[0, 0] - harness) < 5e-4, "đối chứng lệch khỏi mô hình triển khai: dừng, tìm lỗi trước"
    say(f"chấm {len(ready)} biến, {N_BOOT} lần lấy mẫu lại theo bang...")
    _S.clear()
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(evaluate_one, ready, chunksize=2))

    noise = [r["d_auc_pr"] for r in results if CLASS_OF[r["name"]] == "N"]
    floor = max(noise) if noise else 0.0
    for r in results:
        name = r["name"]
        c = columns.get(name, {})
        r.update({"class": CLASS_OF[name], "label": c.get("label", "đối chứng âm dựng thêm"),
                  "coverage": c.get("coverage", 1.0), "coverage_by_year": c.get("coverage_by_year"),
                  "codes_differ": c.get("codes_differ", False)})
        r["above_noise_floor"] = bool(r["d_auc_pr"] > floor and r["d_auc_pr_ci"][0] > 0)
        r["passes_rule"] = bool(r["class"] in ELIGIBLE and r["above_noise_floor"]
                                and r["extra_cases_per_10k_invited"] >= MIN_EXTRA_PER_10K
                                and 0.97 <= r["observed_expected"] <= 1.03)
    results.sort(key=lambda r: -r["d_auc_pr"])
    by_class = {}
    for cls in CLASSES:
        rows_c = [r for r in results if r["class"] == cls]
        if rows_c:
            best = rows_c[0]
            by_class[cls] = {"label": CLASS_LABELS[cls], "n": len(rows_c), "best": best["name"],
                             "best_d_auc_pr": best["d_auc_pr"], "best_d_roc_auc": best["d_roc_auc"],
                             "median_d_auc_pr": float(np.median([r["d_auc_pr"] for r in rows_c])),
                             "n_above_noise_floor": sum(r["above_noise_floor"] for r in rows_c)}
    passed = [r["name"] for r in results if r["passes_rule"]]
    OUT.write_text(json.dumps({
        "rule": {"eligible_classes": list(ELIGIBLE), "min_extra_cases_per_10k": MIN_EXTRA_PER_10K,
                 "oe_range": [0.97, 1.03], "n_boot": N_BOOT, "cluster": "bang", "min_coverage": MIN_COVERAGE},
        "complete": len(ready) == len(names), "n_screened": len(ready), "n_planned": len(names),
        "control": {"auc_pr": float(rows[0, 0]), "roc_auc": float(rows[0, 1]), "auc_pr_round1": harness},
        "noise_floor_d_auc_pr": floor, "negative_controls": {r["name"]: r["d_auc_pr"] for r in results if r["class"] == "N"},
        "class_labels": CLASS_LABELS, "by_class": by_class, "passed": passed, "results": results,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\nđối chứng: AUC-PR {rows[0, 0]:.4f}, ROC-AUC {rows[0, 1]:.4f}; mức nhiễu (đối chứng âm cao nhất): {floor:+.4f}")
    print(f"{'biến':9s} {'nhóm':>4s} {'phủ':>5s} {'chênh AUC-PR':>12s} {'KTC 95%':>19s} {'chênh ROC':>9s} {'ca/10k':>7s}  câu hỏi")
    for r in results[:45]:
        print(f"{r['name']:9s} {r['class']:>4s} {r['coverage']:5.2f} {r['d_auc_pr']:+12.4f} ({r['d_auc_pr_ci'][0]:+.4f}, "
              f"{r['d_auc_pr_ci'][1]:+.4f}) {r['d_roc_auc']:+9.4f} {r['extra_cases_per_10k_invited']:+7.1f}  {r['label'][:44]}")
    print("\ntheo nhóm:")
    for cls, b in by_class.items():
        print(f"  {cls:2s} {b['n']:3d} biến | tốt nhất {b['best']:9s} {b['best_d_auc_pr']:+.4f} | trung vị {b['median_d_auc_pr']:+.4f} "
              f"| vượt mức nhiễu: {b['n_above_noise_floor']:3d} | {b['label']}")
    say(f"Biến nhóm A qua luật: {passed or 'không có'} -> {OUT}")


if __name__ == "__main__":
    main()
