"""Giai đoạn 8a - Bộ "rộng": mọi biến số của BRFSS toàn quốc cho ba năm PHÁT TRIỂN (2019, 2021, 2023).

Bộ ``national.parquet`` chỉ giữ 19 đầu vào của mô hình và vài cột phụ. Để trả lời hai câu hỏi của vòng 3
(docs/06 mục 4c) cần toàn bộ bảng hỏi:

* từng biến của BRFSS thêm được bao nhiêu thông tin khi đặt cạnh 19 đầu vào (``08b_screen_variables.py``);
* dựng lại đúng tập biến của các bài đã công bố để so cùng điều kiện (``08c_published_level.py``).

Mỗi dòng của bộ rộng là ĐÚNG một dòng của phần phát triển trong ``national.parquet``, cùng thứ tự (kịch bản tự
kiểm bằng tuổi, BMI và trọng số khảo sát; lệch một dòng là dừng). Giá trị giữ nguyên MÃ GỐC của CDC (ví dụ 7 =
không biết, 9 = từ chối, 88 = không ngày nào): bộ này chỉ để phân tích, không mô hình triển khai nào đọc nó.

NĂM 2025 KHÔNG ĐƯỢC ĐỌC Ở ĐÂY: mọi việc của vòng 3 chỉ dùng dữ liệu phát triển.

    python scripts/08_wide_data.py     ->  ../_tmp/round3/wide_dev.npy và wide_dev_columns.json (ngoài kho mã)
"""
from __future__ import annotations

import json
import re
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stroke_advisor import config  # noqa: E402
from stroke_advisor.national import RAW_NATIONAL  # noqa: E402
from stroke_advisor.sources import _YEAR_VARIABLES, DEV_YEARS, REQUIRED, _yes_no  # noqa: E402

CACHE = ROOT.parent / "_tmp" / "round3"
MATRIX = CACHE / "wide_dev.npy"
COLUMNS = CACHE / "wide_dev_columns.json"

# CDC đánh số lại tên biến khi sửa câu hỏi. Mỗi dòng: tên chung -> các tên theo năm. Chỉ ghép khi nhãn câu hỏi
# giống nhau; ``codes_differ`` đánh dấu những biến mà bảng mã trả lời đổi theo năm (thu nhập, lần xét nghiệm mỡ
# máu gần nhất): vẫn sàng được bằng mô hình cây, nhưng không được diễn giải từng mức.
RENAMED: dict[str, tuple[str, ...]] = {
    "ALCDAY": ("ALCDAY5", "ALCDAY4"), "BPHIGH": ("BPHIGH4", "BPHIGH6"), "BPMEDS": ("BPMEDS", "BPMEDS1"),
    "CHCCOPD": ("CHCCOPD2", "CHCCOPD3"), "CHOLCHK": ("CHOLCHK2", "CHOLCHK3"), "CHOLMED": ("CHOLMED2", "CHOLMED3"),
    "CNCRTYP": ("CNCRTYP1", "CNCRTYP2"), "DIABAGE": ("DIABAGE3", "DIABAGE4"), "DIABEDU": ("DIABEDU", "DIABEDU1"),
    "DRNKANY": ("DRNKANY5", "DRNKANY6"), "HADSIGM": ("HADSIGM3", "HADSIGM4"), "HAVARTH": ("HAVARTH4", "HAVARTH5"),
    "HPVADVC": ("HPVADVC3", "HPVADVC4"), "INCOME": ("INCOME2", "INCOME3"), "MEDCOST": ("MEDCOST", "MEDCOST1"),
    "PERSDOC": ("PERSDOC2", "PERSDOC3"), "PREDIAB": ("PREDIAB1", "PREDIAB2"), "PSATIME": ("PSATIME", "PSATIME1"),
    "TOLDHI": ("TOLDHI2", "TOLDHI3"), "USEMRJN": ("USEMRJN2", "USEMRJN3", "USEMRJN4"),
    "_CHOLCH": ("_CHOLCH2", "_CHOLCH3"), "_DRDXAR": ("_DRDXAR2", "_DRDXAR3"), "_DRNKWK": ("_DRNKWK1", "_DRNKWK2"),
    "_HCVU65": ("_HCVU651", "_HCVU652", "_HCVU653"), "_INCOMG": ("_INCOMG", "_INCOMG1"),
    "_RFBING": ("_RFBING5", "_RFBING6"), "_RFCHOL": ("_RFCHOL2", "_RFCHOL3"), "_RFDRHV": ("_RFDRHV7", "_RFDRHV8"),
    "_RFHYPE": ("_RFHYPE5", "_RFHYPE6"),
    # Cùng câu hỏi, CDC đổi hẳn tên (không chỉ số đuôi).
    "CHCSCNC": ("CHCSCNCR", "CHCSCNC1"), "CHCOCNC": ("CHCOCNCR", "CHCOCNC1"),
    "HLTHPLN": ("HLTHPLN1", "_HLTHPLN", "_HLTHPL1"), "CIMEMLO": ("CIMEMLOS", "CIMEMLO1"),
    "DROCDY": ("DROCDY3_", "DROCDY4_"), "PAMIN": ("PA2MIN_", "PA3MIN_"), "PAVIGM": ("PA2VIGM_", "PA3VIGM_"),
    "ECIGNOW": ("ECIGNOW1", "ECIGNOW2"), "CURECIG": ("_CURECI1", "_CURECI2"), "PRIMINS": ("PRIMINSR", "PRIMINS1"),
    "PCSTALK": ("PCSTALK", "PCSTALK2"), "_LMTACT": ("_LMTACT2", "_LMTACT3"), "_LMTWRK": ("_LMTWRK2", "_LMTWRK3"),
    "_PA150R": ("_PA150R3", "_PA150R4"), "_PA3002": ("_PA30022", "_PA30023"), "_PA300R": ("_PA300R3", "_PA300R4"),
    "_PACAT": ("_PACAT2", "_PACAT3"), "_PAINDX": ("_PAINDX2", "_PAINDX3"), "_PAREC": ("_PAREC2", "_PAREC3"),
    "_PASTAE": ("_PASTAE2", "_PASTAE3"),
}
CODES_DIFFER = {"CHOLCHK", "INCOME", "_INCOMG", "CHCSCNC", "CHCOCNC", "HLTHPLN", "CIMEMLO", "CNCRTYP", "USEMRJN",
                "ECIGNOW", "PRIMINS"}
# Biến hành chính của cuộc phỏng vấn và của trẻ em trong hộ: không phải thông tin về người trả lời. Một số được
# GIỮ LẠI có chủ ý làm "đối chứng âm" khi sàng (ngày và tháng phỏng vấn không thể báo trước đột quỵ).
DROPPED = {
    "SEQNO", "_PSU", "DISPCODE", "IDATE", "IYEAR", "CTELENM1", "PVTRESD1", "COLGHOUS", "STATERE1", "LADULT1",
    "SAFETIME", "CTELNUM1", "CADULT1", "PVTRESD3", "CCLGHOUS", "CSTATE1", "QSTVER", "_STSTR", "_STRWT", "_RAWRAKE",
    "_WT2RAKE", "_DUALCOR", "_LLCPWT2", "_LLCPWT", "_CLLCPWT", "_CHISPNC", "_CRACE1", "_CPRACE", "RCSRLTN2",
    "CASTHDX2", "CASTHNO2", "RCSGENDR", "RCSGEND1", "RCSXBRTH", "CAGEG", "CVDSTRK3", "RESPSLCT", "RESPSLC1",
    "CELLSEX", "CELLSEX2", "LANDSEX", "LANDSEX2", "COLGSEX", "CELSXBRT", "LNDSXBRT", "NUMHHOL3", "NUMHHOL4",
    "NUMPHON3", "NUMPHON4", "CPDEMO1B", "CPDEMO1C", "CELPHONE", "CELPHON1", "HIVTSTD3", "FLSHTMY3", "WEIGHT2",
    "HEIGHT3", "HTM4",
}
CANON = {old: new for new, olds in RENAMED.items() for old in olds}


def _xpt(year: int) -> Path:
    folder = CACHE / "xpt" / str(year)
    found = [p for p in folder.glob("*") if p.suffix.strip().lower() == ".xpt"] if folder.exists() else []
    if not found:
        with zipfile.ZipFile(RAW_NATIONAL / f"LLCP{year}XPT.zip") as z:
            z.extractall(folder)
        found = [p for p in folder.glob("*") if p.suffix.strip().lower() == ".xpt"]
    return found[0]


def load_year(year: int) -> tuple[pd.DataFrame, dict[str, str], pd.DataFrame]:
    """Mọi cột số của một năm, đúng các dòng mà ``national.load_year`` giữ lại, tên cột đã quy về tên chung.

    Trả thêm bảng ``check`` (nhãn, tuổi, BMI, trọng số) để đối chiếu từng dòng với ``national.parquet``.
    """
    import pyreadstat

    raw, meta = pyreadstat.read_xport(str(_xpt(year)), encoding="latin1")
    raw.columns = [c.strip() for c in raw.columns]
    labels = {name.strip(): (label or "").strip() for name, label in zip(meta.column_names, meta.column_labels)}
    names = _YEAR_VARIABLES[year]
    # Đúng bộ lọc của national.load_year: có nhãn đột quỵ và đủ các mục bắt buộc.
    base = pd.DataFrame({
        "stroke": _yes_no(raw["CVDSTRK3"]), "age": raw["_AGE80"], "gender": raw["_SEX"].map({1.0: "Male", 2.0: "Female"}),
        "hypertension": raw[names["bp"]].map({1.0: 1.0, 2.0: 0.0, 3.0: 0.0, 4.0: 0.0}),
        "diabetes": raw["DIABETE4"].map({1.0: "yes", 4.0: "prediabetes", 2.0: "no", 3.0: "no"}),
        "heart_attack": _yes_no(raw["CVDINFR4"]), "coronary_disease": _yes_no(raw["CVDCRHD4"]),
        "kidney_disease": _yes_no(raw["CHCKDNY2"]), "copd": _yes_no(raw[names["copd"]]),
        "depression": _yes_no(raw["ADDEPEV3"]),
    })
    keep = base[REQUIRED].notna().all(axis=1).to_numpy()
    numeric = raw.select_dtypes("number")
    numeric = numeric[[c for c in numeric.columns if c not in DROPPED]].loc[keep]
    numeric = numeric.rename(columns=lambda c: CANON.get(c, c)).astype("float32").reset_index(drop=True)
    assert not numeric.columns.duplicated().any(), numeric.columns[numeric.columns.duplicated()].tolist()
    check = pd.DataFrame({"stroke": base.loc[keep, "stroke"].to_numpy(), "age": raw.loc[keep, "_AGE80"].to_numpy(),
                          "bmi": (raw.loc[keep, "_BMI5"] / 100).round(1).to_numpy(),
                          "weight": raw.loc[keep, "_LLCPWT"].astype("float32").to_numpy()})
    return numeric, {CANON.get(k, k): v for k, v in labels.items() if CANON.get(k, k) in numeric.columns}, check


def _one(year: int):
    t0 = time.time()
    frame, labels, check = load_year(year)
    frame.to_parquet(CACHE / f"wide_{year}.parquet", index=False, compression="zstd")
    check.to_parquet(CACHE / f"check_{year}.parquet", index=False)
    return year, len(frame), frame.shape[1], labels, round(time.time() - t0)


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(len(DEV_YEARS)) as pool:
        done = list(pool.map(_one, DEV_YEARS))
    labels: dict[str, str] = {}
    for year, rows, cols, year_labels, seconds in done:
        print(f"{year}: {rows:,} dòng, {cols} cột số ({seconds}s)", flush=True)
        labels.update(year_labels)
    frames = {year: pd.read_parquet(CACHE / f"wide_{year}.parquet") for year in DEV_YEARS}
    columns = sorted(set().union(*[f.columns for f in frames.values()]))
    wide = pd.concat([frames[year].reindex(columns=columns) for year in DEV_YEARS], ignore_index=True)
    year_of = np.concatenate([np.full(len(frames[year]), year) for year in DEV_YEARS])
    del frames

    # Kiểm: cùng số dòng, cùng thứ tự với phần phát triển của national.parquet.
    national = pd.read_parquet(config.DATASET_PATH, columns=["year", "stroke", "age", "bmi", "weight"])
    national = national[national["year"].isin(DEV_YEARS)].reset_index(drop=True)
    check = pd.concat([pd.read_parquet(CACHE / f"check_{year}.parquet") for year in DEV_YEARS], ignore_index=True)
    assert len(check) == len(national) == len(wide), (len(check), len(national), len(wide))
    assert (national["year"].to_numpy() == year_of).all()
    for name in ("stroke", "age", "bmi", "weight"):
        a, b = national[name].to_numpy(dtype="float64"), check[name].to_numpy(dtype="float64")
        same = (a == b) | (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) < 1e-3 * np.maximum(1, np.abs(a)))
        assert same.all(), f"lệch dòng ở cột {name}: {int((~same).sum())} dòng"
    print(f"khớp từng dòng với national.parquet: {len(wide):,} dòng, {int(national['stroke'].sum()):,} ca", flush=True)

    info = []
    for name in columns:
        col = wide[name]
        by_year = {int(y): round(float(col[year_of == y].notna().mean()), 4) for y in DEV_YEARS}
        info.append({"name": name, "label": labels.get(name, ""), "coverage": round(float(col.notna().mean()), 4),
                     "coverage_by_year": by_year, "n_unique": int(col.nunique(dropna=True)),
                     "renamed": name in RENAMED, "codes_differ": name in CODES_DIFFER})
    # Lưu theo cột (thứ tự Fortran): đọc một biến từ tệp ánh xạ bộ nhớ là đọc một khối liền nhau.
    np.save(MATRIX, np.asfortranarray(wide.to_numpy(dtype=np.float32)))
    COLUMNS.write_text(json.dumps({"rows": len(wide), "years": list(DEV_YEARS), "columns": info},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
    for year in DEV_YEARS:
        (CACHE / f"wide_{year}.parquet").unlink()
        (CACHE / f"check_{year}.parquet").unlink()
    print(f"xong: {wide.shape[0]:,} x {wide.shape[1]} -> {MATRIX}", flush=True)


if __name__ == "__main__":
    main()
