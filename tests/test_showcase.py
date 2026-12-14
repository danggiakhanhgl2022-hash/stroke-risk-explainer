"""Trang kết quả (KET_QUA.md) và model card chỉ in số của mô hình đang triển khai.

Dùng metadata giả dạng mô hình toàn quốc (một ứng viên, môi trường theo bang) và thư mục bảng tạm, nên không đọc
mô hình thật hay dữ liệu năm kiểm định.
"""

from __future__ import annotations

import types

import pandas as pd
import pytest

from stroke_advisor import config, showcase, training
from stroke_advisor.schema import FEATURE_NAMES

N_TEST, MEAN_PREDICTED = 1000, 0.04


def _bands() -> list[dict]:
    return [{"band": "low", "share_of_people": 0.63, "observed_rate": 0.014, "share_of_strokes": 0.2},
            {"band": "moderate", "share_of_people": 0.22, "observed_rate": 0.062, "share_of_strokes": 0.3},
            {"band": "high", "share_of_people": 0.15, "observed_rate": 0.146, "share_of_strokes": 0.5}]


def _view(recall: float, invite: float, precision: float, oe: float, strokes: int = 27) -> dict:
    return {"n": 480, "strokes": strokes, "prevalence": 0.016, "recall": recall, "invite_share": invite,
            "precision": precision, "observed_expected": oe,
            "band_rates": {"low": 0.009, "moderate": 0.039, "high": 0.105}}


def national_metadata(**changes) -> dict:
    """Metadata đủ khoá cho ``showcase.build`` và ``training.model_card_text``, dạng mô hình toàn quốc."""
    row = {"key": "lightgbm_env_monotone", "model": "LightGBM ràng buộc đơn điệu (môi trường)", "family": "tree",
           "cv_auc_pr_mean": 0.1664, "cv_auc_pr_std": 0.012, "cv_roc_auc_mean": 0.81, "cv_brier_mean": 0.036,
           "test_auc_pr": 0.169, "test_roc_auc": 0.8015}
    metadata = {
        "trained_on": "2026-12-09", "fast": False, "model_key": row["key"], "model_label": row["model"],
        "monotone": ["pm25", "no2", "unhealthy_days"], "features": list(FEATURE_NAMES),
        "data_source": "CDC BRFSS toàn quốc LLCP 2019-2025 (hồ sơ cá nhân) + EPA AQS 2013-2024 (môi trường theo bang)",
        "dev_years": [2019, 2021, 2023], "test_year": 2025,
        "n_train": 3000, "n_test": N_TEST, "train_strokes": 120, "test_strokes": 44,
        "n_areas_train": 54, "n_areas_test": 50, "prevalence": 0.04, "test_prevalence": 0.044, "target_recall": 0.8,
        "test_mean_predicted": MEAN_PREDICTED,
        "cv_folds": [{"fold": k} for k in range(5)],
        "test": {"auc_pr": {"estimate": 0.169, "ci_lower": 0.165, "ci_upper": 0.174},
                 "roc_auc": {"estimate": 0.8015, "ci_lower": 0.798, "ci_upper": 0.805},
                 "brier": {"estimate": 0.0393, "ci_lower": 0.0392, "ci_upper": 0.0394}},
        "test_at_screening": {"threshold": 0.0377, "recall": 0.802, "precision": 0.096, "specificity": 0.652,
                              "flagged_share": 0.368, "tp": 35, "fn": 9},
        "test_at_high": {"threshold": 0.0835, "recall": 0.497, "precision": 0.146, "flagged_share": 0.15},
        "test_calibration": {"mean_predicted": 0.0424, "observed_rate": 0.0441, "observed_expected": 1.04,
                             "slope": 0.985, "ece": 0.0019},
        "cv_calibration": {"mean_predicted": 0.0407, "observed_rate": 0.0404, "observed_expected": 0.99,
                           "slope": 1.015, "ece": 0.0009},
        "bands": _bands(),
        "gains": [{"share_of_people": share, "cumulative_share_of_strokes": share * 3, "cumulative_lift": 3.0}
                  for share in (0.1, 0.2, 0.3)],
        "comparison": [row],
        "selection": {"chosen": row["key"], "reason": "mô hình cây có AUC-PR kiểm định chéo cao nhất",
                      "best_tree": row["key"], "ladder": [{"key": row["key"], "label": row["model"], "features": 3,
                                                           "gap": 0.0, "within": True}],
                      "tolerance": 0.001, "amendment": training.LADDER_AMENDMENT},
        "threshold_sets": {"employed": {"screening": 0.0152, "high": 0.0438, "codes": [1, 2],
                                        "test": _view(0.8014, 0.3716, 0.0352, 0.766),
                                        "test_with_general": _view(0.5432, 0.1533, 0.0578, 0.766)}},
    }
    metadata.update(changes)
    return metadata


def _subgroups(n_total: int = N_TEST, mean: float = MEAN_PREDICTED) -> pd.DataFrame:
    """Bảng phân nhóm dạng ``subgroups_test.csv``: khớp metadata khi n và dự đoán trung bình khớp."""
    rows = [
        {"group": "Nữ", "dimension": "Giới", "n": n_total // 2, "strokes": 22, "mean_predicted": mean,
         "observed_expected": 1.0},
        {"group": "Nam", "dimension": "Giới", "n": n_total - n_total // 2, "strokes": 22, "mean_predicted": mean,
         "observed_expected": 1.0},
        {"group": "1.0", "dimension": "Chủng tộc", "n": 700, "strokes": 300, "mean_predicted": mean,
         "observed_expected": 0.99},
        {"group": "3.0", "dimension": "Chủng tộc", "n": 50, "strokes": 292, "mean_predicted": mean,
         "observed_expected": 1.378},
        {"group": "2.0", "dimension": "Chủng tộc", "n": 150, "strokes": 1414, "mean_predicted": mean,
         "observed_expected": 1.293},
        {"group": "5.0", "dimension": "Chủng tộc", "n": 10, "strokes": 12, "mean_predicted": mean,
         "observed_expected": 2.5},                                   # dưới 30 ca: không được nêu tên
        {"group": "Không rõ", "dimension": "Chủng tộc", "n": 90, "strokes": 40, "mean_predicted": mean,
         "observed_expected": 1.5},                                   # không phải một nhóm chủng tộc
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def tables(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TABLES_DIR", tmp_path)
    return tmp_path


def _engine(metadata: dict):
    return types.SimpleNamespace(metadata=metadata, threshold_sets=metadata.get("threshold_sets") or {})


# --- Trang kết quả -------------------------------------------------------------
def test_race_line_names_groups_from_brfss_codes_and_skips_small_or_unknown_groups(tables):
    _subgroups().to_csv(tables / "subgroups_test.csv", index=False)

    [line] = showcase._race_limit(national_metadata())

    assert "người bản địa Mỹ hoặc Alaska 1,38 (292 ca)" in line
    assert "da đen 1,29 (1.414 ca)" in line
    assert line.index("Alaska") < line.index("da đen")                 # xếp từ lệch nhiều nhất
    assert "Hawaii" not in line and "Không rõ" not in line and "không rõ" not in line


def test_subgroup_table_of_another_model_is_not_used(tables):
    _subgroups(n_total=162_637).to_csv(tables / "subgroups_test.csv", index=False)       # bộ SMART cũ
    assert showcase._race_limit(national_metadata()) == []
    _subgroups(mean=0.0386).to_csv(tables / "subgroups_test.csv", index=False)           # cùng n, khác mô hình
    assert showcase._race_limit(national_metadata()) == []


def test_employed_workers_line_comes_from_the_deployed_models_threshold_sets():
    [line] = showcase._workforce_limit(national_metadata())

    assert "ngưỡng chung chỉ đưa 54% số ca" in line and "mời 15% danh sách" in line
    assert "khoảng 1,3 lần" in line
    assert "bộ này tìm 80% số ca" in line and "phải mời 37% danh sách" in line
    assert "369" not in line and "162" not in line
    assert "chưa tính lại" in line                                    # không có phép so với xếp theo tuổi


def test_single_candidate_page_describes_the_national_model_not_a_comparison():
    text = "\n".join(showcase._models(national_metadata()))

    assert "## Mô hình triển khai" in text
    assert "ứng viên, một luật chọn" not in text and "cao nhất" not in text
    assert "Lần huấn luyện này chỉ có một ứng viên" in text
    assert "kiểm định chéo theo bang" in text
    assert "docs/05_tong_ket_cac_lan_huan_luyen.md" in text
    assert "07_model_comparison.png" not in text


def test_age_comparison_sentence_appears_only_when_the_comparison_exists():
    text = "\n".join(showcase._then_and_now(national_metadata()))

    assert "dòng cuối của bảng" not in text
    assert "chưa tính lại" in text
    assert "5.110 hồ sơ (5.109 sau làm sạch)" in text
    assert "54 bang và lãnh thổ" in text and "vùng đô thị" not in text


def test_screenshots_and_shap_figures_older_than_the_model_are_labelled(monkeypatch):
    metadata = national_metadata()
    web, explain = "\n".join(showcase._web(metadata)), "\n".join(showcase._explain(metadata))
    if any((showcase.SCREENS_DIR / name).exists() for name, _ in showcase.SCREENS):
        assert "chụp ngày 08/12/2026" in web and "mô hình SMART trước đó" in web
    assert "sinh ngày 08/12/2026 cho mô hình SMART trước đó" in explain

    monkeypatch.setitem(showcase.MADE_ON, "screenshots", "2026-12-20")
    monkeypatch.setitem(showcase.MADE_ON, "shap", "2026-12-20")
    assert "trước đó" not in "\n".join(showcase._web(metadata)) + "\n".join(showcase._explain(metadata))


def test_whole_page_mentions_metro_areas_only_as_smart_history(tables):
    _subgroups().to_csv(tables / "subgroups_test.csv", index=False)

    page = showcase.build(national_metadata(), tests=10)

    for line in page.splitlines():
        if "vùng đô thị" in line:
            assert "SMART" in line, line
    for stale in ("_MMSAWT", "97 vùng", "City and County Data, 2019", "42dadf769ce0816cb68bf00b5a2d2890"):
        assert stale not in page
    assert showcase.NOTION_URL in page and "Notion portfolio của tác giả" in page
    assert "BRFSS" in page and "LLCP" in page


# --- Model card ------------------------------------------------------------------
def test_data_source_names_the_epa_years_actually_used():
    assert training.epa_years([2019, 2021, 2023, 2025]) == (2016, 2024)
    text = training.data_source_text([2025, 2019, 2021, 2023])
    assert "LLCP các năm 2019, 2021, 2023, 2025" in text and "EPA AQS 2016-2024" in text and "theo bang" in text


def test_race_codes_follow_the_brfss_codebook():
    assert training.race_label("2.0") == "Da đen, không gốc Hispanic"
    assert training.race_label(3) == "Người bản địa Mỹ hoặc Alaska, không gốc Hispanic"
    assert training.race_label("8.0") == "Gốc Hispanic"
    assert training.race_label("Không rõ") == "Không rõ"


def test_model_card_shows_only_numbers_of_the_deployed_model(tables):
    _subgroups().to_csv(tables / "subgroups_test.csv", index=False)
    # Bảng của mô hình SMART cũ nằm cùng thư mục: không được in.
    pd.DataFrame([{"metric": "roc_auc", "estimate": 0.8101, "cluster_ci_lower": 0.804, "cluster_ci_upper": 0.816,
                   "clusters": 97, "rounds": 1000}]).to_csv(tables / "test_2025_ci_clustered.csv", index=False)
    pd.DataFrame([{"data": "2025", "weighting": "không trọng số", "roc_auc": 0.8101, "prevalence": 0.039,
                   "observed_expected": 1.02, "recall": 0.801, "invite_share": 0.349, "auc_pr": 0.165}]).to_csv(
        tables / "test_2025_weighted.csv", index=False)

    card = training.model_card_text(_engine(national_metadata()))

    assert "EPA AQS 2016-2024" in card and "2013" not in card
    assert "54 bang và lãnh thổ" in card and "50 bang và lãnh thổ" in card
    assert "0,804–0,816" not in card and "97" not in card and "_MMSAWT" not in card
    assert "lấy mẫu lại theo bang sẽ rộng hơn; khoảng đó chưa tính cho mô hình này" in card
    assert "`_LLCPWT`) chưa tính cho mô hình này" in card
    assert "**54,3%** số ca" in card and "khoảng 1,3 lần" in card
    assert "Người bản địa Mỹ hoặc Alaska, không gốc Hispanic 1,38 (292 ca)" in card
    assert "Theo học vấn:** chưa tính" in card
    assert "## 2. Mô hình và cách chọn" in card and "**(được chọn)**" not in card
    assert "Bậc thang ràng buộc đơn điệu" not in card
    for line in card.splitlines():
        if "vùng đô thị" in line:
            assert "SMART" in line, line


def test_rigor_section_says_how_often_the_test_year_was_read():
    text = "\n".join(showcase._rigor(national_metadata()))

    assert "đọc một lần" not in text
    assert "lần 11" in text and "lần 13 chấm mô hình này" in text and "không đổi luật" in text
    assert "không còn hoàn toàn chưa được nhìn" in text
    assert "chỉ tính nó cho chênh lệch" in text

    other = national_metadata(test={**national_metadata()["test"],
                                     "auc_pr": {"estimate": 0.175, "ci_lower": 0.17, "ci_upper": 0.18}})
    text = "\n".join(showcase._rigor(other))
    assert "lần 13 chấm mô hình này" not in text and "chỉ tính nó cho chênh lệch" not in text


def test_state_environment_wording_matches_how_the_state_values_are_built(tables):
    page = showcase.build(national_metadata())
    card = training.model_card_text(_engine(national_metadata()))

    for text in (page, card):
        assert training.STATE_ENVIRONMENT in text
        assert "trung bình các trạm EPA trong bang)" not in text
    assert "vùng CBSA" in training.STATE_ENVIRONMENT and "AQI trên 100" in training.STATE_ENVIRONMENT


def test_test_count_tile_only_when_a_count_is_given():
    assert "bài kiểm thử" not in showcase.build(national_metadata())
    assert "**12**" in showcase.build(national_metadata(), tests=12)


def test_model_card_cites_round_13_group_numbers_only_for_that_model(tables):
    card = training.model_card_text(_engine(national_metadata()))

    assert training.is_national_finalist(national_metadata())
    assert "ROC-AUC của riêng nhóm này không tính trong bước huấn luyện" in card
    assert "0,7945 (AUC-PR 0,0874) ở người đang đi làm" in card
    assert "0,8325 (AUC-PR 0,1593) ở mọi người 18-64 tuổi" in card
    assert "phép so với cách xếp theo tuổi chưa tính" in card
    assert "Lần 13 chỉ tính khoảng theo bang cho chênh lệch" in card

    retrained = national_metadata(test={**national_metadata()["test"],
                                        "roc_auc": {"estimate": 0.8031, "ci_lower": 0.799, "ci_upper": 0.807}})
    card = training.model_card_text(_engine(retrained))
    assert not training.is_national_finalist(retrained)
    assert "0,7945" not in card and "0,8325" not in card and "Lần 13 chỉ tính" not in card
    assert "kết quả riêng của người 18-64 tuổi và phép so với cách xếp theo tuổi chưa tính cho mô hình này" in card
