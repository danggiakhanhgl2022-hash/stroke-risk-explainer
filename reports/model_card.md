# Model card - Stroke Risk Explainer 2.0

*Sinh tự động bởi `stroke_advisor.training` từ metadata của mô hình huấn luyện ngày 2026-12-09; ghi lại ngày 2026-12-14, không huấn luyện lại.*

## 1. Mô hình và dữ liệu

- Mô hình triển khai: **LightGBM ràng buộc đơn điệu (môi trường)** - LightGBM, bị cấm cho con số giảm khi bụi mịn PM2.5, khí NO2 hoặc ngày không khí xấu tăng. Thuật toán, mức ràng buộc và bộ tham số được chọn ở các lần trước, xem mục 2.
- Dữ liệu: CDC BRFSS toàn quốc, tệp LLCP các năm 2019, 2021, 2023, 2025 (hồ sơ cá nhân) + EPA AQS 2016-2024 (môi trường theo bang, trung bình 3 năm liền trước năm khảo sát).
- Phát triển: khảo sát 2019, 2021, 2023 - 1.249.085 người trưởng thành, 50.429 ca từng đột quỵ (4,0%), 54 bang và lãnh thổ.
- Kiểm định ngoài: khảo sát 2025 - 341.620 người, 15.078 ca (4,4%), 50 bang và lãnh thổ. Huấn luyện, tinh chỉnh tham số và hai ngưỡng chỉ dùng dữ liệu phát triển. Năm 2025 được dùng: để báo cáo kết quả ở mục 3 và 4; trước khi có mô hình này, để chấm một bản học toàn quốc cùng thuật toán với tham số cũ (`docs/05_tong_ket_cac_lan_huan_luyen.md`, lần 11); để quyết định đưa mô hình này vào thay mô hình SMART trước đó (luật thay viết trước khi chấm, xem mục 2), rồi đo thêm vài con số mà không đổi luật (lần 13). Vì thế năm này không còn hoàn toàn chưa được nhìn khi chọn mô hình. Năm này còn làm mốc hiển thị cho người dùng (phân vị và nguy cơ trung bình, tỉ lệ đột quỵ quan sát của từng nhóm, bảng người cùng giới cùng lứa tuổi).
- 19 đặc trưng: tuổi, giới tính, chỉ số khối cơ thể (BMI), tăng huyết áp, mỡ máu cao, đái tháo đường, từng nhồi máu cơ tim, bệnh mạch vành, bệnh thận mạn, bệnh phổi tắc nghẽn mạn tính, rối loạn trầm cảm, hút thuốc, uống rượu bia nhiều, vận động thể lực, bụi mịn PM2.5, ozone mặt đất, khí NO2, ngày không khí xấu, nhiệt độ trung bình năm.
- Mọi con số trong tệp này tính trên mẫu khảo sát, mỗi người trả lời được tính như nhau; không dùng trọng số khảo sát. Con số có trọng số khảo sát (`_LLCPWT`) chưa tính cho mô hình này.

## 2. Mô hình và cách chọn

Lần huấn luyện này chỉ có một ứng viên, nên không có bảng so sánh mô hình.

- Họ mô hình và mức ràng buộc được chọn trên bộ SMART (chỉ vùng đô thị), trước khi có bộ toàn quốc: 12 ứng viên (hồi quy logistic, bốn mô hình cây, ba mức ràng buộc đơn điệu của LightGBM, MLP, FT-Transformer, hai cách ghép), kiểm định chéo theo vùng đô thị, luật chọn viết trước. Con số của phép so đó là của các mô hình SMART, không phải của mô hình trong tệp này (`docs/05_tong_ket_cac_lan_huan_luyen.md`, lần 4).
- Trên dữ liệu phát triển toàn quốc, vòng 2 thử lại mức ràng buộc thêm tuổi (bị loại vì kém quá dung sai 0,001 AUC-PR) và tinh chỉnh lại tham số bằng Optuna (được nhận vì AUC-PR ngoài fold cao hơn); vòng này không đọc năm 2025. Bộ tham số nằm ở `reports/tables/best_params.json`; chi tiết ở `docs/05_tong_ket_cac_lan_huan_luyen.md`, lần 12.
- Mô hình này được đưa vào thay mô hình SMART sau khi cả hai được chấm trên năm 2025 theo luật thay viết trước khi chấm (docs/05, lần 13). Luật đó chỉ đòi khoảng tin cậy của chênh lệch không chứa 0, không đòi mức chênh tối thiểu; cái được ghi ở đó là khoảng 1 ca tìm thêm trên 5.000 người mời.

Kiểm định chéo 5 fold chia theo bang (mỗi fold chấm trên các bang mô hình chưa từng thấy). Cột 2025 chỉ để đối chiếu.

| Mô hình | Họ | AUC-PR (CV) | ROC-AUC (CV) | Brier (CV) | AUC-PR (2025) | ROC-AUC (2025) |
|---|---|---|---|---|---|---|
| LightGBM ràng buộc đơn điệu (môi trường) | cây (boosting) | 0,1664 ± 0,0120 | 0,8100 | 0,03616 | 0,1690 | 0,8015 |

*Ghi chú về luật chọn trên bộ SMART:* Luật ban đầu chỉ có một mức ràng buộc (10 yếu tố). Sau khi kiểm định chéo cho thấy mức đó vượt dung sai, mức 'chỉ ràng buộc 3 biến ô nhiễm' được bổ sung - vì bản không ràng buộc có thể học ngược y văn đúng ở nhóm biến môi trường (tín hiệu yếu, đo ở cấp vùng). Khi soi kết quả trên hồ sơ mẫu, bản 3 biến đó cho con số giảm khi tuổi tăng ở hồ sơ có rất nhiều bệnh nền (dữ liệu khảo sát có những người trẻ trả lời 'có' cho mọi câu hỏi), nên mức 'tuổi + 3 biến ô nhiễm' được bổ sung vào giữa. Dung sai 0,001 giữ nguyên qua cả hai lần sửa, và luật chọn chỉ đọc kết quả kiểm định chéo của dữ liệu phát triển. Dù vậy, lần sửa thứ hai được làm sau một lần chạy đầy đủ đã chấm và in kết quả năm 2025 của mô hình đang được chọn, nên không thể nói năm 2025 chưa được nhìn thấy khi sửa luật; mức mới vượt dung sai nên mô hình triển khai không đổi. Nhật ký huấn luyện không cho thấy kết quả năm 2025 nào được in trước lần sửa thứ nhất.

**Soi hướng tuổi.** Lấy 250.035 hồ sơ năm 2025 (những hồ sơ mà thêm 10 tuổi vẫn không quá 80), giữ nguyên mọi mục khác và thêm 10 tuổi: **5.467 hồ sơ (2,2%)** có con số giảm, trong đó 4.265 hồ sơ thuộc nhóm Cao; **58 hồ sơ (0,023%)** tụt xuống nhóm thấp hơn. Mức giảm trung vị 0,43 điểm phần trăm, lớn nhất 18,9 điểm phần trăm.

Con số giảm khi tuổi tăng xuất hiện ở hồ sơ có nhiều bệnh nền nặng: trong dữ liệu khảo sát, người trẻ khai rất nhiều bệnh nền có tỉ lệ từng đột quỵ cao hơn người lớn tuổi khai như vậy. Mức ràng buộc theo tuổi đã được thử trên bộ SMART và trên bộ toàn quốc, và bị loại vì kém quá dung sai (`docs/05_tong_ket_cac_lan_huan_luyen.md`, lần 4, 7 và 12). Hệ quả thực tế: thứ tự giữa những người cùng ở nhóm Cao có thể không theo tuổi; việc ai thuộc nhóm nào gần như không đổi.

## 3. Kết quả kiểm định ngoài (năm 2025)

| Thước đo | Giá trị (KTC 95% lấy mẫu lại từng hồ sơ, 1.000 lần, phân tầng theo nhãn) |
|---|---|
| AUC-PR | 0,169 (0,165–0,174) - gấp 3,8 lần đoán ngẫu nhiên |
| ROC-AUC | 0,802 (0,798–0,805) |
| Brier | 0,0393 (0,0392–0,0394) |

Khoảng tin cậy ở bảng trên coi mọi người là độc lập. Người cùng bang có chung số đo môi trường và giống nhau ở nhiều mặt, nên khoảng tin cậy lấy mẫu lại theo bang sẽ rộng hơn; khoảng đó chưa tính cho mô hình này. Lần 13 chỉ tính khoảng theo bang cho chênh lệch giữa mô hình này và mô hình SMART trước đó.

Tại ngưỡng sàng lọc **3,8%** (chọn trên dữ liệu phát triển để bắt 80% số ca): bắt được **80,2%** số ca (12.093/15.078), cần mời 36,8% số người, precision 9,6%, specificity 65,2%.
Tại ngưỡng nhóm cao **8,3%**: 15,0% số người chứa 49,7% số ca, precision 14,6%.

| Nhóm nguy cơ | Tỉ lệ người | Tỉ lệ đột quỵ quan sát | Phần số ca rơi vào nhóm |
|---|---|---|---|
| Thấp | 63,2% | 1,4% | 19,8% |
| Cần lưu ý | 21,8% | 6,2% | 30,5% |
| Cao | 15,0% | 14,6% | 49,7% |

Ưu tiên theo mô hình: 10% người nguy cơ cao nhất chứa 38,7% số ca (lift 3,9×); 20% chứa 58,8%; 30% chứa 73,0%.

**Người đang đi làm.** Con số ở trên là của toàn bộ người trưởng thành, gồm cả người nghỉ hưu và người không thể làm việc. Ở người đang đi làm (làm công hoặc tự làm chủ, mã `EMPLOY1` 1, 2: 164.449 người năm 2025, 2.684 ca, tỉ lệ từng đột quỵ 1,63%), ngưỡng sàng lọc chung chỉ tìm được **54,3%** số ca khi mời 15,3% số người, precision 5,8%. Quan sát/kỳ vọng là 0,766: con số hiển thị cao hơn tỉ lệ thật khoảng 1,3 lần. Tỉ lệ đột quỵ quan sát theo nhóm ở người đang đi làm (theo ngưỡng chung): Thấp 0,88%, Cần lưu ý 3,90%, Cao 10,54%. ROC-AUC của riêng nhóm này không tính trong bước huấn luyện; lần 13 (`docs/05_tong_ket_cac_lan_huan_luyen.md`) đo trên năm 2025 cho đúng mô hình này: ROC-AUC 0,7945 (AUC-PR 0,0874) ở người đang đi làm và 0,8325 (AUC-PR 0,1593) ở mọi người 18-64 tuổi. Khoảng tin cậy theo bang của hai con số này và phép so với cách xếp theo tuổi chưa tính.

**Bộ ngưỡng cho người đang đi làm.** Ứng dụng có bộ ngưỡng thứ hai, chọn theo từng đợt khám (đợt mới mặc định dùng bộ này): mời khám từ 1,52%, nhóm Cao từ 4,38%. Hai ngưỡng chọn theo đúng luật của bộ chung (tìm 80% và 50% số ca) nhưng chỉ trên người đang đi làm của dữ liệu phát triển (dự đoán ngoài fold), không nhìn năm 2025. Trên người đang đi làm năm 2025: tìm được **80,1%** số ca khi mời 37,2% số người, precision 3,5%; tỉ lệ đột quỵ quan sát theo nhóm Thấp 0,52%, Cần lưu ý 2,04%, Cao 6,40%. Con số nguy cơ, phân vị và lời giải thích không đổi; chỉ hai vạch chia nhóm và tỉ lệ quan sát của từng nhóm đổi. Mọi trang của một đợt khám (danh sách, phân tích, phòng khám, báo cáo, tệp xuất) dùng bộ của đợt đó; Chấm nhanh và API mặc định dùng bộ chung.

**Theo chủng tộc** (không phải đặc trưng của mô hình; mã `_RACE` của BRFSS; nhóm dưới 30 ca không ghi). Quan sát/Kỳ vọng năm 2025: Da trắng, không gốc Hispanic 1,00 (11.280 ca); Da đen, không gốc Hispanic 1,29 (1.414 ca); Người bản địa Mỹ hoặc Alaska, không gốc Hispanic 1,38 (292 ca); Người châu Á, không gốc Hispanic 0,87 (188 ca); Người bản địa Hawaii hoặc đảo Thái Bình Dương, không gốc Hispanic 1,33 (100 ca); Chủng tộc khác, không gốc Hispanic 1,21 (141 ca); Đa chủng tộc, không gốc Hispanic 1,32 (404 ca); Gốc Hispanic 1,06 (874 ca); Không rõ 1,22 (385 ca). Dưới 1 là mô hình ước tính cao hơn thực tế, trên 1 là thấp hơn. Bảng đầy đủ: `reports/tables/subgroups_test.csv`.

**Theo học vấn:** chưa tính cho mô hình này; bộ dữ liệu toàn quốc không giữ cột học vấn (`_EDUCAG`).

## 4. Hiệu chuẩn xác suất

| | Dự đoán trung bình | Tỉ lệ quan sát | Quan sát/Kỳ vọng | Hệ số góc | ECE |
|---|---|---|---|---|---|
| Kiểm định chéo 2019-2023 | 4,07% | 4,04% | 0,992 | 1,015 | 0,0009 |
| Kiểm định ngoài 2025 | 4,24% | 4,41% | 1,041 | 0,985 | 0,0019 |

Mô hình học trên phân bố thật (không lấy mẫu lại, không trọng số lớp) nên xác suất không cần hiệu chuẩn thêm.

## 5. Giới hạn cần biết

- Nhãn là *đã từng được chẩn đoán đột quỵ* (tự khai), không phải *sẽ đột quỵ trong N năm tới*: mô hình xếp hạng mức độ giống với người đã từng đột quỵ, dùng để ưu tiên khám tầm soát, không dùng để chẩn đoán.
- Dữ liệu là người trưởng thành ở các bang và vùng lãnh thổ của Hoa Kỳ, cả thành thị và nông thôn. Dùng cho quần thể khác (ví dụ Việt Nam) cần kiểm định lại; nồng độ bụi mịn ở nhiều thành phố châu Á nằm ngoài khoảng mô hình đã thấy và ứng dụng sẽ cảnh báo.
- Yếu tố môi trường đo ở cấp bang, trung bình 3 năm trước khảo sát: PM2.5, ozone, NO2 và nhiệt độ là trung bình các trạm đo EPA trong bang; tỉ lệ ngày không khí xấu (AQI trên 100) là trung bình các vùng CBSA trong bảng AQI hằng năm của EPA, vùng nằm trên nhiều bang chỉ được tính cho bang ghi đầu tiên trong tên vùng. Đó không phải phơi nhiễm cá nhân. Mô hình học trên số trung bình của cả bang; số đo của một địa bàn mà người dùng nhập có thể chi tiết hơn loại số mô hình đã học.
- Mô hình không dùng thu nhập, học vấn, chủng tộc, thuốc đang dùng hay các biến *hiển nhiên* là *hậu quả* của đột quỵ (sức khỏe tự đánh giá, khó đi lại, tình trạng việc làm) - xem phân tích độ nhạy trong `reports/sensitivity_report.md` (làm trên bộ SMART, chưa chạy lại cho mô hình toàn quốc). Vì nhãn là tỉ lệ hiện mắc, một số đặc trưng được giữ vẫn có thể một phần là hậu quả của đột quỵ đã xảy ra: rối loạn trầm cảm, không vận động, uống ít rượu bia, đã bỏ thuốc, BMI thấp hơn. Lời giải thích nêu các yếu tố này cho biết hồ sơ giống người từng đột quỵ ở điểm nào, không phải nguyên nhân.
- Ô trống của BMI và số đo môi trường được điền bằng trung vị của dữ liệu phát triển bên trong pipeline; mô hình không tự xử lý ô trống.
- Mốc hiển thị cho người dùng (phân vị, nguy cơ trung bình, tỉ lệ đột quỵ quan sát của từng nhóm, bảng cùng giới cùng lứa tuổi) lấy từ toàn bộ người trưởng thành năm 2025. Với lực lượng lao động của một doanh nghiệp, tỉ lệ thật thấp hơn; bộ ngưỡng riêng cho người đang đi làm (mục 3) chỉ thay vạch chia nhóm và tỉ lệ quan sát của nhóm, các mốc còn lại vẫn của toàn bộ người trưởng thành.
