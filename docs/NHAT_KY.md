# Nhật ký phát triển theo ngày

Mỗi ngày làm việc một mục, ngày mới nhất ở trên. Mỗi mục ghi: đã làm gì, kết quả đo được, việc không thành, và
bằng chứng (commit, tệp kết quả, tài liệu). Nhật ký thay đổi theo phiên bản nằm ở [CHANGELOG.md](../CHANGELOG.md).

Cách ghi một ngày mới: thêm mục `## năm-tháng-ngày` ở trên cùng, giữ đủ bốn dòng **Đã làm**, **Kết quả**,
**Không thành hoặc còn dở**, **Bằng chứng**. Con số phải lấy từ tệp kết quả, không gõ theo trí nhớ. Số commit lấy
bằng `git log --date=short --pretty='%ad' | sort | uniq -c`.

| Ngày | Việc chính | Commit |
| --- | --- | --- |
| 2026-12-14 | Chưng cất mô hình (2 vòng), quản lý trợ lý AI, README theo chuẩn | gộp trong commit ngày 2026-12-14 |
| 2026-12-09 | Học lại trên BRFSS toàn quốc, tổng kết 14 lần huấn luyện | gộp trong commit ngày 2026-12-14 |
| 2026-12-08 | Bản 2.0: dữ liệu mới, 12 mô hình, web cho bác sĩ, ngưỡng cho người đi làm | 3 |
| 2026-12-07 | Web doanh nghiệp theo đợt khám | 19 |
| 2026-12-06 | Phần đầu README | 1 |
| 2026-12-05 | Bản 1.2.0, lần đầu lên GitHub | 6 |

## 2026-12-14

**Đã làm.**

- Chưng cất mô hình vòng 1: đọc 12 bài về chưng cất, viết `scripts/07_distill.py` với luật chọn viết trước, nhãn mềm
  "lồng" và hai đối chứng âm; chỉ dùng dữ liệu phát triển.
- Chưng cất vòng 2: cho học sâu chạy trên GPU của Mac, đo thầy FT-Transformer và MLP trước khi dạy trò.
- Trợ lý AI: giới hạn công cụ (`ToolPolicy`), vết cho mỗi câu hỏi (`tracing.py`), lệnh `stroke-advisor trace`.
- README viết lại theo Standard Readme; thêm `CHANGELOG.md` theo Keep a Changelog và nhật ký này.
- Thêm giấy phép MIT (tệp `LICENSE`) và mục Giấy phép chi tiết trong README.

**Kết quả.**

- Vòng 1: không biến thể nào hơn mô hình triển khai. Tốt nhất +0,0002 AUC-PR (khoảng tin cậy −0,0003 đến +0,0007).
  Nhãn mềm rò rỉ cho mức tăng giả +0,0025.
- Vòng 2, bước đo thầy: mô hình ghép 5 thầy (LightGBM, CatBoost, XGBoost, FT-Transformer, MLP) hơn mô hình triển
  khai +0,0006 AUC-PR (+0,0002 đến +0,0011), qua cổng thầy. FT-Transformer đứng riêng kém hơn (−0,0016).
- Vòng 2, bước dạy trò: trò rộng gấp đôi học 50% nhãn mềm đạt +0,0009 (+0,0004 đến +0,0014), nhưng chỉ tìm thêm
  1,4 ca trên 10.000 người mời (luật cần 10). Không trò nào qua luật; mô hình triển khai giữ nguyên.
- Bộ kiểm thử: 351 bài, đạt hết (thêm 9 bài cho vết và giới hạn công cụ).

**Không thành hoặc còn dở.**

- Chưng cất không cải thiện được mô hình ở mức có ý nghĩa thực tế: trần đo được khoảng +0,001 AUC-PR trên 19 đầu vào.
- Chưa đẩy được vào kho gốc `giakhanh22102004abcd-cmyk/stroke-risk-explainer` (tài khoản trên máy không có quyền
  ghi). Mã của ngày này nằm ở bản fork `danggiakhanhgl2022-hash/stroke-risk-explainer`, nhánh `main`.
- Trợ lý AI và đọc ảnh bệnh án chưa chạy với API thật.
- Không đọc được bảng kiểm TRIPOD+AI (trang bài báo chặn truy cập), nên README không nhận là theo chuẩn đó.

**Bằng chứng.** [docs/06](06_chung_cat_mo_hinh.md), [docs/07](07_quan_ly_tro_ly_ai.md),
`reports/tables/distill_round1.json`, `reports/tables/distill_round2.json`, `tests/test_tracing.py`.

## 2026-12-09

**Đã làm.** Tải bộ BRFSS toàn quốc (mọi bang, cả nông thôn), dựng `national.parquet` (1.590.705 hồ sơ), học lại mô
hình trên bộ này qua ba vòng có luật viết trước; viết bản tổng kết mọi lần huấn luyện.

**Kết quả.** Ứng viên toàn quốc qua luật: trên năm 2025 AUC-PR +0,0009 (+0,0001 đến +0,0018) so với mô hình cũ,
tức tìm thêm 26 ca trên 130.127 người mời. Mô hình chỉ học người thành phố vẫn tìm 83% số ca ở nông thôn.

**Không thành hoặc còn dở.** Ràng buộc tuổi mất 0,0026; học có trọng số khảo sát kém hơn 0,0025. Luật chọn thiếu
mức chênh tối thiểu, nên một mức chênh rất nhỏ vẫn "qua luật".

**Bằng chứng.** [docs/05](05_tong_ket_cac_lan_huan_luyen.md) lần 11 đến 14.

## 2026-12-08

**Đã làm.** Bản 2.0: dữ liệu CDC BRFSS ghép EPA, 19 đầu vào, kiểm định chéo theo vùng, so 12 mô hình, kiểm định
ngoài năm 2025, web cho bác sĩ, đọc ảnh bệnh án, bộ ngưỡng riêng cho người đang đi làm.

**Kết quả.** Trên bộ vùng đô thị năm 2025: ROC-AUC 0,810, AUC-PR 0,165, tìm 80,1% số ca khi mời 34,9% danh sách.
Ngưỡng riêng cho người đang đi làm: tìm 79% thay vì 55% số ca của nhóm này. 342 bài kiểm thử qua.

**Không thành hoặc còn dở.** Lần huấn luyện đầu chết ở CatBoost vì hết bộ nhớ. Luật chọn bị sửa hai lần, lần hai
sau khi đã thấy số của năm 2025. Tinh chỉnh sâu, thêm dữ liệu, ghép mô hình đều không hơn được mô hình đã chọn.

**Bằng chứng.** Commit `916f065`, `74b0ce3`, `3ee4736`; [docs/02](02_huan_luyen_va_kiem_dinh.md);
[docs/05](05_tong_ket_cac_lan_huan_luyen.md) lần 2 đến 10.

## 2026-12-07

**Đã làm.** Web doanh nghiệp theo đợt khám: tải tệp Excel tiếng Việt, xếp nhóm, trang hồ sơ và "thử thay đổi",
trang Phân tích đợt khám, ghi kết quả khám chuyên sâu, so với đợt trước.

**Kết quả.** 19 commit trong ngày; 165 bài kiểm thử sau nhóm thay đổi đầu.

**Không thành hoặc còn dở.** Mô hình vẫn là bản 1.x trên bộ Kaggle, gần như chỉ xếp theo tuổi; đây là lý do dựng
lại dữ liệu ở ngày hôm sau.

**Bằng chứng.** Commit `4005d97` đến `0e50326`; [docs/03](03_web_va_quy_trinh.md).

## 2026-12-06

**Đã làm.** Viết lại phần đầu README theo kiểu bài báo. **Bằng chứng.** 1 commit.

## 2026-12-05

**Đã làm.** Đưa bản 1.2.0 lên GitHub lần đầu: mô hình trên bộ Kaggle 5.110 hồ sơ, SHAP, trợ lý AI, Streamlit.

**Kết quả.** Tập kiểm thử 1.022 hồ sơ (50 ca): ROC-AUC 0,833, AUC-PR 0,229.

**Không thành hoặc còn dở.** Riêng tuổi đã đạt ROC-AUC 0,835; ở người 18 đến 60 tuổi mô hình tìm 2/11 ca.

**Bằng chứng.** 6 commit; [docs/05](05_tong_ket_cac_lan_huan_luyen.md) lần 1.
