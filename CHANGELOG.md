# Nhật ký thay đổi

Mọi thay đổi đáng kể của dự án được ghi ở đây, bản mới nhất ở trên cùng.

Định dạng theo [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/); số phiên bản theo
[Semantic Versioning](https://semver.org/). Ngày viết theo ISO 8601 (năm-tháng-ngày). Nhật ký làm việc chi tiết
từng ngày (đã thử gì, kết quả ra sao, kể cả việc không thành) nằm ở [docs/NHAT_KY.md](docs/NHAT_KY.md).

## [Chưa phát hành]

Các thay đổi sau bản 2.0.0, chưa gắn số phiên bản.

### Thêm

- 2026-12-14: Giới hạn công cụ của trợ lý AI (`agent.ToolPolicy`): số lần gọi công cụ mỗi câu hỏi, số yếu tố mỗi
  kịch bản, hạn mức token của phiên; đổi được trong `.env`.
- 2026-12-14: Vết của trợ lý AI (`tracing.py`) và lệnh `stroke-advisor trace summary | list | show`. Mặc định vết
  không chứa dữ liệu sức khoẻ, tự xoá sau 30 ngày.
- 2026-12-14: Thí nghiệm chưng cất mô hình (`scripts/07_distill.py`, `scripts/07b_distill_round2.py`) và sổ tay
  `docs/06_chung_cat_mo_hinh.md` có bảng "Quy tắc: không được làm" (17 quy tắc). Kết quả hai vòng: không biến thể
  nào qua luật chọn (tốt nhất +0,0009 AUC-PR, 1,4 ca trên 10.000 người mời), mô hình triển khai không đổi.
  Số liệu: `reports/tables/distill_round1.json`, `distill_round2.json`.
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

## [2.0.0] - 2026-12-08

### Thêm

- Dữ liệu CDC SMART BRFSS 2019, 2021, 2023, 2025 ghép số đo không khí EPA; 19 đầu vào, có 5 yếu tố môi trường.
- Kiểm định chéo theo vùng đô thị và kiểm định ngoài trên năm 2025; luật chọn mô hình viết trước.
- So 12 mô hình (hồi quy logistic, boosting, MLP, FT-Transformer, ghép mô hình); mô hình triển khai là LightGBM
  ràng buộc đơn điệu ở ba biến ô nhiễm.
- Web nhiều người dùng: đợt khám, phân quyền, nhật ký thao tác, API, phòng khám cho bác sĩ.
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
- 2026-12-07 (sau bản 1.2.0, trước bản 2.0.0): web doanh nghiệp theo đợt khám, tải tệp Excel tiếng Việt, trang
  Phân tích đợt khám, ghi kết quả khám chuyên sâu.

[Chưa phát hành]: https://github.com/giakhanh22102004abcd-cmyk/stroke-risk-explainer/compare/3ee4736...HEAD
[2.0.0]: https://github.com/giakhanh22102004abcd-cmyk/stroke-risk-explainer/commit/3ee4736
[1.2.0]: https://github.com/giakhanh22102004abcd-cmyk/stroke-risk-explainer/commits/main
