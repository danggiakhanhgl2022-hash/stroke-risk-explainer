# Nhật ký thay đổi

Mọi thay đổi đáng kể của dự án được ghi ở đây, bản mới nhất ở trên cùng.

Định dạng theo [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/); số phiên bản theo
[Semantic Versioning](https://semver.org/). Ngày viết theo ISO 8601 (năm-tháng-ngày). Nhật ký làm việc chi tiết
từng ngày (đã thử gì, kết quả ra sao, kể cả việc không thành) nằm ở [docs/NHAT_KY.md](docs/NHAT_KY.md).

## [Chưa phát hành]

Các thay đổi sau bản 2.0.0, chưa gắn số phiên bản.

### Thêm

- 2026-12-14: Mục "Cấu trúc thư mục" trong README; bộ kiểm thử 424 bài (thêm `tests/test_sensitivity.py`,
  `tests/test_showcase.py` và các bài cho những lỗi do agent soát tìm ra).
- 2026-12-14: Giới hạn công cụ của trợ lý AI (`agent.ToolPolicy`): số lần gọi công cụ mỗi câu hỏi, số yếu tố mỗi
  kịch bản, hạn mức token của phiên; đổi được trong `.env`.
- 2026-12-14: Vết của trợ lý AI (`tracing.py`) và lệnh `stroke-advisor trace summary | list | show`. Mặc định vết
  không chứa dữ liệu sức khoẻ, tự xoá sau 30 ngày.
- 2026-12-14: Thí nghiệm chưng cất mô hình (`scripts/07_distill.py`, `scripts/07b_distill_round2.py`) và sổ tay
  `docs/06_chung_cat_mo_hinh.md` có bảng "Quy tắc: không được làm" (26 quy tắc sau vòng 4). Kết quả hai vòng: không
  biến thể nào qua luật chọn (tốt nhất +0,0009 AUC-PR, 1,4 ca trên 10.000 người mời), mô hình triển khai không đổi.
  Số liệu: `reports/tables/distill_round1.json`, `distill_round2.json`.
- 2026-12-14: Vòng 3 và 4 (`scripts/08_wide_data.py`, `08b_screen_variables.py`, `08c_published_level.py`,
  `07c_distill_round3.py`, `08d_compact_inputs.py`), mỗi kịch bản có luật viết trước và commit trước khi chạy:
  sàng 263 biến của bảng hỏi (không biến hợp lệ nào qua luật); bậc thang so với mức đã công bố (19 + 62 biến hợp lệ
  qua luật, +13,6 ca, chỉ làm mốc; tạo ca tổng hợp trước khi chia đẩy ROC-AUC lên 0,99); chưng cất với dữ liệu ít
  (nhãn mềm thắng nhãn 0/1 ở 15/15 lần, mô hình toàn quốc vẫn tốt hơn); chọn lồng vài nhóm câu hỏi (tốt nhất
  +9,9 ca, không qua). Mô hình triển khai không đổi, năm 2025 không bị chấm. Số liệu:
  `reports/tables/round3_variable_screen.json`, `round3_published_level.json`, `distill_round3.json`,
  `round4_compact_inputs.json`; tài liệu: `docs/06` mục 4c đến 4f và mục 8 (so với mức đã công bố, có nguồn).
- 2026-12-14: Tệp `THIRD_PARTY_NOTICES.md`: nguyên văn giấy phép của bộ giao diện (MIT) và biểu tượng Lucide (ISC,
  hai biểu tượng gốc Feather theo MIT); đi kèm gói cài đặt (`license-files`) và ảnh Docker.
- 2026-12-14: Tài liệu `docs/07_quan_ly_tro_ly_ai.md`, tệp `CHANGELOG.md`, `docs/NHAT_KY.md`, `KET_QUA.md`.
- 2026-12-14: Tệp `LICENSE` (giấy phép MIT) và mục Giấy phép chi tiết trong README: phạm vi áp dụng, điều kiện
  dùng lại dữ liệu CDC và EPA, giấy phép của thư viện bên thứ ba.
- 2026-12-14: Mô hình học sâu chạy được trên GPU của máy Mac chip Apple (MPS).
- 2026-12-09: Bộ dữ liệu BRFSS toàn quốc (`scripts/01b_build_national.py`, `national.py`) và kịch bản học mô hình
  triển khai trên bộ này (`scripts/04b_train_national.py`).
- 2026-12-09: Tài liệu `docs/05_tong_ket_cac_lan_huan_luyen.md`: 14 lần huấn luyện, những gì không cần thử lại.

### Đổi

- 2026-12-14: `README.md` viết tay theo Standard Readme; trang kết quả tự sinh chuyển sang `KET_QUA.md`
  (`python -m stroke_advisor.showcase` không còn ghi đè README).
- 2026-12-09: Mô hình triển khai học trên bộ toàn quốc 2019 đến 2023 (1.249.085 hồ sơ) thay cho bộ vùng đô thị;
  môi trường gắn theo bang. Trên năm 2025: ROC-AUC 0,802, AUC-PR 0,169.
- 2026-12-14: Khoảng "mô hình đã học" của 5 số đo môi trường tính lại trên bộ toàn quốc (phân vị 0,5 đến 99,5 của
  các năm phát triển, làm tròn ra ngoài): PM2.5 3,1 đến 10,6; ozone 11,2 đến 48,6; NO2 0,8 đến 15,4; ngày không khí
  xấu 0 đến 11 (trước là 52,6); nhiệt độ −2,1 đến 23,2. Chỉ đổi cảnh báo "ngoài khoảng đã học", không đổi con số
  nguy cơ. Hồ sơ mẫu "vùng ô nhiễm" đổi thành 10,4 / 46 / 13 / 9,5 / 17,5 để nằm trong khoảng mới.
- 2026-12-14: scikit-learn ghim đúng bản đã lưu mô hình (`==1.5.0`), nên cần Python 3.10 đến 3.12; torch tối thiểu
  2.5 (bản đầu hỗ trợ autocast trên GPU của Mac).

### Sửa

- 2026-12-14: Vết của trợ lý AI không còn chép chữ do mô hình viết (giá trị bị từ chối, tên công cụ lạ, khoá lạ)
  khi lời gọi công cụ bị từ chối; trước đó điều này trái với mô tả "vết không chứa dữ liệu sức khoẻ".
- 2026-12-14: `scripts/04b_train_national.py` đọc tham số từ `reports/tables/best_params.json` thay vì thư mục tạm
  ngoài kho mã.
- 2026-12-14: Tài liệu: phần của chưng cất ở vòng 2 (+0,0005) có khoảng tin cậy chứa 0, không phải "bằng chứng
  chưng cất có chạy"; một phần ba hồ sơ (không phải "phần lớn") có nguy cơ dưới 1%; mục "Cấu hình tốt nhất hiện có"
  của `docs/05` và đầu `docs/02` nay nói đúng mô hình toàn quốc đang triển khai.
- 2026-12-14: Câu chữ của ứng dụng, trợ lý AI, báo cáo in, dòng lệnh và trang kết quả còn nói mô hình học từ vùng đô
  thị Hoa Kỳ (bộ SMART cũ): nay ghi đúng BRFSS toàn quốc, môi trường theo bang; đơn vị chia fold lấy từ siêu dữ
  liệu của mô hình. Thông báo thiếu dữ liệu chỉ tới `scripts/01b_build_national.py`.
- 2026-12-14: `KET_QUA.md` và `reports/model_card.md` sinh lại từ siêu dữ liệu của mô hình đang triển khai, không học
  lại: số liệu người đi làm (ngưỡng chung tìm 54%, không phải 55%) và chủng tộc (tới 1,38, không phải 1,34) lấy từ
  mô hình này; năm EPA 2016-2024; bảng của mô hình SMART cũ không còn bị in như của mô hình mới; ghi rõ năm 2025 đã
  được nhìn khi chọn mô hình. Phân tích độ nhạy bỏ qua tập biến thiếu cột thay vì dừng.
- 2026-12-14: Trợ lý AI và vết: trần token của phiên tính cả token bộ nhớ đệm và được kiểm trước mỗi lần gọi API;
  giá trị gõ sai chặn gọi API thay vì lặng lẽ bỏ trần. Vết đọc ảnh bệnh án ghi đúng kết quả (từ chối, bị cắt, sai
  định dạng) thay vì luôn "trả lời được". Mã yêu cầu của API có trong vết của lời gọi dạng luồng. Giới hạn số vòng
  được ghi vào vết. Lệnh `trace`: `--as-json` theo `--errors`, `--limit`; báo lỗi khi tiền tố mã khớp nhiều vết;
  kiểm `--days`, `--limit`; bỏ qua dòng vết hỏng; tổng hợp có token bộ nhớ đệm. Công tắc ghi nội dung chỉ bật với
  giá trị bật rõ ràng.

## [2.0.0] - 2026-12-08

### Thêm

- Dữ liệu CDC SMART BRFSS 2019, 2021, 2023, 2025 ghép số đo không khí EPA; 19 đầu vào, có 5 yếu tố môi trường.
- Kiểm định chéo theo vùng đô thị và kiểm định ngoài trên năm 2025; luật chọn mô hình viết trước.
- So 12 mô hình (hồi quy logistic, boosting, MLP, FT-Transformer, ghép mô hình); mô hình triển khai là LightGBM
  ràng buộc đơn điệu ở ba biến ô nhiễm.
- Web nhiều người dùng: đợt khám (tải tệp Excel tiếng Việt, trang Phân tích đợt khám, ghi kết quả khám chuyên sâu;
  phần này làm ngày 07/12/2026), phân quyền, nhật ký thao tác, API, phòng khám cho bác sĩ.
- Đọc ảnh bệnh án thành hồ sơ (cần khoá Anthropic API).
- Bộ ngưỡng riêng cho người đang đi làm, chọn theo từng đợt khám.
- Nhãn và cảnh báo cho hồ sơ hiếm gặp; giới hạn kích thước gửi lên, giới hạn đăng nhập theo IP, chặn công thức
  khi xuất CSV và Excel.

### Đổi

- Thay bộ dữ liệu Kaggle 5.110 hồ sơ của bản 1.x.
- Trợ lý AI chuyển sang lược đồ 19 yếu tố.

### Gỡ

- Giao diện Streamlit và các notebook của bản 1.x.

## [1.2.0] - 2026-12-05

### Thêm

- Phiên bản đầu tiên trên GitHub: mô hình trên bộ Kaggle "Stroke Prediction Dataset", giải thích bằng SHAP, trợ
  lý AI, giao diện Streamlit.

[Chưa phát hành]: https://github.com/giakhanh22102004abcd-cmyk/stroke-risk-explainer/compare/3ee4736...HEAD
[2.0.0]: https://github.com/giakhanh22102004abcd-cmyk/stroke-risk-explainer/commit/3ee4736
[1.2.0]: https://github.com/giakhanh22102004abcd-cmyk/stroke-risk-explainer/commit/e7c9ffc
