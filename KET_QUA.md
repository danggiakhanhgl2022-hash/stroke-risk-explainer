<div align="center">

# Stroke Risk Explainer 2.0

**Xếp thứ tự mời khám đột quỵ cho doanh nghiệp: học từ hồ sơ thật, tính cả không khí nơi làm việc, và giải thích được từng người**

[Notion portfolio của tác giả](https://app.notion.com/p/ng-Gia-Kh-nh-Portfolio-AI-Engineer-c419a2d4506983d0a53b01bd12ce4331) · [GitHub của tác giả](https://github.com/giakhanh22102004abcd-cmyk) · Vai trò: **Trưởng nhóm**

| **1.590.705** | **0,802** | **80%** | **424** |
|:---:|:---:|:---:|:---:|
| hồ sơ sức khỏe thật<br>CDC BRFSS + EPA | ROC-AUC trên năm 2025<br>không dùng để học | số ca được đưa vào diện mời khám<br>khi mời 37% danh sách | bài kiểm thử tự động<br>đều qua |

</div>

## Một danh sách nhân viên vào, một thứ tự mời khám ra

Doanh nghiệp tải lên tệp khám sức khỏe định kỳ. Vài giây sau, mỗi người có một điểm nguy cơ, một nhóm ưu tiên và lời giải thích vì sao. Đo trên toàn bộ 341.620 hồ sơ của năm 2025 - năm không dùng để học, tinh chỉnh hay chọn ngưỡng:

- Mời **37%** danh sách (nhóm *Cao* và *Cần lưu ý*) là gặp **80%** số người từng đột quỵ.
- Riêng nhóm *Cao* chỉ chiếm **15%** danh sách nhưng chứa **50%** số ca.
- Hai ngưỡng chia nhóm được chốt trên dữ liệu 2019-2023 rồi giữ nguyên; sang 2025 độ nhạy vẫn đứng ở 80,2% so với mục tiêu 80%.

## Từ bản 1.x đến bản 2.0

| | Bản 1.x | Bản 2.0 |
|---|---|---|
| Dữ liệu | 5.110 hồ sơ (5.109 sau làm sạch), 249 ca (một tệp Kaggle không rõ nguồn) | **1.590.705 hồ sơ, 65.507 ca** - khảo sát CDC BRFSS toàn quốc các năm 2019, 2021, 2023, 2025 ghép số đo không khí EPA theo bang |
| Yếu tố đầu vào | 10 | **19**, có 5 yếu tố môi trường của nơi sống và làm việc |
| Cách kiểm định | tách ngẫu nhiên 20% của cùng một tệp | kiểm định chéo theo **54 bang và lãnh thổ** + kiểm định ngoài trên **cả năm 2025** |
| Mô hình đem so | 7 mô hình học máy | **12 ứng viên trên bộ SMART** trước đó: boosting, học sâu (MLP, FT-Transformer), ghép mô hình ([docs/05](docs/05_tong_ket_cac_lan_huan_luyen.md), lần 4); mô hình triển khai học lại trên bộ toàn quốc |
| Giao diện | Streamlit một người dùng | **Web nhiều người dùng**: đợt khám, phân quyền, nhật ký, API |

> ROC-AUC của hai bản không so trực tiếp được: bản 1.x chấm trên cả trẻ em (tuổi tự nó đã tách gần hết), bản 2.0 chỉ chấm người trưởng thành ở một năm khác hẳn. Phép so công bằng hơn là so với cách xếp theo tuổi; phép so đó chưa tính lại cho mô hình đang triển khai.

## Kết quả trên năm 2025

| Thước đo | Giá trị | Nghĩa là |
|---|---|---|
| ROC-AUC | 0,802 (KTC 95%: 0,798–0,805) | Chọn ngẫu nhiên một người từng đột quỵ và một người chưa, mô hình xếp đúng thứ tự 80% số lần |
| AUC-PR | 0,169 (KTC 95%: 0,165–0,174) | Gấp 3,8 lần mức ngẫu nhiên (0,044) |
| Độ nhạy ở ngưỡng sàng lọc | 80,2% | 12.093/15.078 ca nằm trong diện được mời |
| Tỉ lệ danh sách phải mời | 36,8% | Bỏ qua được 63% danh sách mà chỉ sót 20% số ca |
| Nhóm Cao | 15,0% danh sách, 49,7% số ca | Cứ 100 người trong nhóm có khoảng 15 người từng đột quỵ |
| Hiệu chuẩn | quan sát/dự đoán 1,04, độ dốc 0,98 | Điểm số đọc được như một tỉ lệ, không chỉ là thứ hạng |

| Nhóm | Tỉ lệ danh sách | Tỉ lệ người từng đột quỵ trong nhóm | Chiếm bao nhiêu số ca |
|---|---|---|---|
| Cao | 15,0% | 14,6% | 49,7% |
| Cần lưu ý | 21,8% | 6,2% | 30,5% |
| Thấp | 63,2% | 1,4% | 19,8% |

![Đường tích lũy: mời bao nhiêu phần danh sách thì gặp bao nhiêu phần số ca](reports/figures/13_gains.png)

![Hiệu chuẩn xác suất trên năm kiểm định ngoài](reports/figures/10_calibration.png)

## Mô hình triển khai

**LightGBM ràng buộc đơn điệu (môi trường)**: LightGBM với 19 đầu vào, bị cấm cho con số giảm khi bụi mịn PM2.5, khí NO2 hoặc ngày không khí xấu tăng. Mô hình học trên bộ BRFSS toàn quốc 2019, 2021, 2023, với bộ tham số tinh chỉnh lại ở vòng 2 trên chính dữ liệu phát triển đó; vòng này không đọc năm 2025. Lần huấn luyện này chỉ có một ứng viên.

Họ mô hình và mức ràng buộc được chọn trước đó, trên bộ SMART (chỉ vùng đô thị): 12 ứng viên gồm boosting, học sâu (MLP, FT-Transformer) và ghép mô hình, chấm bằng kiểm định chéo theo vùng đô thị với luật chọn viết trước. Con số của phép so đó là của các mô hình SMART, không phải của mô hình này: xem [docs/05](docs/05_tong_ket_cac_lan_huan_luyen.md), lần 4 và 12. Mô hình toàn quốc được đưa vào thay mô hình SMART sau khi cả hai được chấm trên năm 2025 theo luật thay viết trước khi chấm (lần 13); cái được rất nhỏ, khoảng 1 ca tìm thêm trên 5.000 người mời.

| Mô hình | AUC-PR (kiểm định chéo theo bang) | ROC-AUC (kiểm định chéo theo bang) | AUC-PR (2025) | ROC-AUC (2025) |
|---|---|---|---|---|
| **LightGBM ràng buộc đơn điệu (môi trường)** | 0,1664 ± 0,0120 | 0,8100 | 0,1690 | 0,8015 |

## Giải thích được từng người

Điểm số nào cũng đi kèm lý do. Mỗi hồ sơ có phân rã TreeSHAP chính xác (tổng các đóng góp đúng bằng điểm), được đối chiếu từng yếu tố với khuyến cáo AHA/ASA 2024 trước khi hiển thị, và có mô phỏng "nếu... thì" cho những yếu tố thay đổi được. Biến bối cảnh như ozone hay nhiệt độ không bao giờ bị gọi là nguyên nhân.

*Hai hình dưới đây sinh ngày 08/12/2026 cho mô hình SMART trước đó, chưa sinh lại cho mô hình đang triển khai: thứ tự và độ lớn đóng góp trên hình là của mô hình đó.*

![Tầm quan trọng toàn cục của 19 yếu tố theo SHAP](reports/figures/19_shap_importance.png)

![Giải thích cục bộ cho ba hồ sơ mẫu](reports/figures/21_local_explanation.png)

## Web cho doanh nghiệp

Quy trình năm bước, mỗi bước có tiêu chí công khai: chuẩn bị tệp → tạo đợt khám kèm môi trường nơi làm việc → xếp ưu tiên theo hai ngưỡng đã chốt trước (một bộ cho người đang đi làm, một bộ cho mọi người trưởng thành, chọn theo từng đợt) → giải thích từng người → theo dõi mời khám và xuất danh sách. Một hình duy nhất đi xuyên mọi trang, **thước ngưỡng**: cả danh sách, từng người và từng phép thử "nếu... thì" đều nằm trên cùng một thanh có hai vạch ngưỡng. Có phân quyền, nhật ký truy vết, API, và toàn bộ dữ liệu sức khỏe ở lại trên máy chủ của doanh nghiệp.

Bác sĩ có chỗ làm việc riêng, **Phòng khám**: danh sách người chờ theo đúng thứ tự mời, mỗi người một phiếu khám gói trong một màn hình, chọn kết quả bằng phím 1, 2, 3 rồi bấm một nút để sang người kế tiếp.

Với một hồ sơ lẻ, bác sĩ **chụp ảnh bệnh án** là đủ. Phần mềm đọc ảnh thành hồ sơ, đặt từng mục cạnh đúng dòng chữ trong bệnh án để đối chiếu, rồi trả lời thẳng ba câu: **có nguy cơ không, vì đang có gì, hồ sơ còn thiếu gì**. Mục còn thiếu không chỉ được liệt kê: phần mềm thử từng mục một và nói mục nào đủ sức đổi nhóm của người này, kèm cách bổ sung. Những điều bệnh án ghi mà mô hình chưa dùng (số đo huyết áp, rung nhĩ, đường huyết...) được để riêng cho bác sĩ cân nhắc. Bên dưới là bốn biểu đồ: con số từ đâu ra (thác đóng góp cộng dồn đúng bằng con số), cao hay thấp so với người cùng giới cùng lứa tuổi, cùng hồ sơ ở các tuổi khác, và con số đổi thế nào nếu khác đi một yếu tố lối sống. Biểu đồ nào cũng kèm một câu nói rõ nó không nói điều gì.

*Mọi ảnh dưới đây chụp ngày 08/12/2026, khi web còn dùng mô hình SMART trước đó. Ngưỡng, số hồ sơ, điểm nguy cơ và kết quả kiểm định hiện trên ảnh là của mô hình đó, không phải của mô hình đang triển khai; xem con số hiện hành ở các mục trên.*

**Trang giới thiệu (ảnh ngày 08/12/2026, mô hình SMART trước đó)**

![Trang giới thiệu](docs/anh/01_trang_gioi_thieu.png)

**Một đợt khám: cả danh sách nằm trên thước ngưỡng, xếp sẵn thứ tự mời (ảnh ngày 08/12/2026, mô hình SMART trước đó)**

![Một đợt khám: cả danh sách nằm trên thước ngưỡng, xếp sẵn thứ tự mời](docs/anh/02_dot_kham.png)

**Một hồ sơ: vì sao con số cao, đối chiếu khuyến cáo, mô phỏng "nếu... thì" (ảnh ngày 08/12/2026, mô hình SMART trước đó)**

![Một hồ sơ: vì sao con số cao, đối chiếu khuyến cáo, mô phỏng "nếu... thì"](docs/anh/03_ho_so.png)

**Phân tích đợt khám: đã mời đến đâu, việc nên làm tiếp (ảnh ngày 08/12/2026, mô hình SMART trước đó)**

![Phân tích đợt khám: đã mời đến đâu, việc nên làm tiếp](docs/anh/04_phan_tich.png)

**Tiêu chí và bằng chứng: năm bước, hai ngưỡng, toàn bộ kết quả kiểm định (ảnh ngày 08/12/2026, mô hình SMART trước đó)**

![Tiêu chí và bằng chứng: năm bước, hai ngưỡng, toàn bộ kết quả kiểm định](docs/anh/05_tieu_chi.png)

**Chụp ảnh bệnh án: có nguy cơ không, vì đang có gì, hồ sơ còn thiếu gì (ảnh ngày 08/12/2026, mô hình SMART trước đó)**

![Chụp ảnh bệnh án: có nguy cơ không, vì đang có gì, hồ sơ còn thiếu gì](docs/anh/06_phan_tich_ho_so.png)

**Cùng hồ sơ đó dưới dạng biểu đồ: con số từ đâu ra, so với người cùng lứa (ảnh ngày 08/12/2026, mô hình SMART trước đó)**

![Cùng hồ sơ đó dưới dạng biểu đồ: con số từ đâu ra, so với người cùng lứa](docs/anh/08_bieu_do_ho_so.png)

**Hồ sơ còn thiếu gì: thử từng mục một, mục nào đủ sức đổi nhóm thì bổ sung trước (ảnh ngày 08/12/2026, mô hình SMART trước đó)**

![Hồ sơ còn thiếu gì: thử từng mục một, mục nào đủ sức đổi nhóm thì bổ sung trước](docs/anh/09_muc_con_thieu.png)

**Phiếu khám của bác sĩ: vì sao được mời, biểu đồ, ghi kết quả rồi sang người kế tiếp (ảnh ngày 08/12/2026, mô hình SMART trước đó)**

![Phiếu khám của bác sĩ: vì sao được mời, biểu đồ, ghi kết quả rồi sang người kế tiếp](docs/anh/07_phieu_kham.png)

## Kiểm định khắt khe đến đâu

- **Năm 2025 không dùng để học.** Không tham gia huấn luyện, tinh chỉnh tham số hay chọn ngưỡng. Nhưng nó đã được nhìn khi chọn mô hình: lần 11 chấm trên năm này một bản học toàn quốc cùng thuật toán với tham số cũ; lần 13 chấm mô hình này để quyết định thay mô hình SMART trước đó, theo luật viết trước khi chấm, rồi đo thêm vài con số mà không đổi luật ([docs/05](docs/05_tong_ket_cac_lan_huan_luyen.md), lần 11 và 13). Vì thế năm 2025 không còn hoàn toàn chưa được nhìn.
- **Chia theo bang, không chia theo người.** Kiểm định chéo nhóm theo 54 bang và lãnh thổ, vì số đo môi trường giống nhau trong cả một bang - chia ngẫu nhiên sẽ rò rỉ.
- **Luật viết trước.** Ở vòng 2 trên dữ liệu toàn quốc, mức ràng buộc thêm tuổi chỉ được ưu tiên nếu kém không quá 0,001 AUC-PR (nó bị loại), tham số mới chỉ được nhận nếu AUC-PR ngoài fold cao hơn (được nhận). Luật thay mô hình ở lần 13 cũng viết trước, nhưng không đòi mức chênh tối thiểu.
- **Khoảng tin cậy.** Bootstrap lấy mẫu lại từng hồ sơ cho các thước đo chính của năm 2025. Khoảng tin cậy lấy mẫu lại theo bang cho chính các thước đo này chưa tính; lần 13 chỉ tính nó cho chênh lệch với mô hình SMART trước đó.
- **Phân tích độ nhạy** (bỏ nhóm biến môi trường, thêm các nhóm biến đã loại) và tỉ số chênh của từng yếu tố môi trường mới làm trên bộ SMART (08/12/2026); chưa chạy lại cho mô hình toàn quốc. Bộ toàn quốc không giữ các cột học vấn, thuốc đang dùng hay sức khỏe tự đánh giá, nên một số tập biến của phân tích đó không dựng lại được.
- **Soi theo từng nhóm người.** Độ nhạy và hiệu chuẩn theo giới, nhóm tuổi, chủng tộc trên năm 2025 (hình dưới); người đang đi làm ở mục Giới hạn. Theo học vấn chưa soi được: bộ toàn quốc không giữ cột học vấn.

![Kết quả theo từng nhóm người trên năm kiểm định ngoài](reports/figures/15_subgroups.png)

## Giới hạn, nói thẳng

- Điểm số là **xác suất một người thuộc nhóm từng đột quỵ** (tỉ lệ hiện mắc), không phải dự báo đột quỵ trong 10 năm tới. Dùng để xếp thứ tự mời khám, không để chẩn đoán.
- Dữ liệu là người trưởng thành ở Hoa Kỳ tự khai qua điện thoại. Trước khi dùng cho người lao động Việt Nam cần một đợt kiểm định tại chỗ; số đo môi trường ngoài khoảng dữ liệu huấn luyện được phần mềm cảnh báo.
- Môi trường đo ở cấp bang, không phải phơi nhiễm cá nhân: PM2.5, ozone, NO2 và nhiệt độ là trung bình các trạm đo EPA trong bang; tỉ lệ ngày không khí xấu (AQI trên 100) là trung bình các vùng CBSA trong bảng AQI hằng năm của EPA, vùng nằm trên nhiều bang chỉ được tính cho bang ghi đầu tiên trong tên vùng.
- Khảo sát chỉ gặp được người còn sống sau đột quỵ: 65.507 ca ở đây là những người sống sót và trả lời được phỏng vấn.
- Ở hồ sơ có nhiều bệnh nền nặng, điểm số có thể không tăng theo tuổi: giữ nguyên hồ sơ và thêm 10 tuổi thì 2,2% hồ sơ năm 2025 có điểm giảm, nhưng chỉ 58 trên 250.035 hồ sơ đổi nhóm.
- Con số 80% là trên mọi người trưởng thành; người đang đi làm (làm công hoặc tự làm chủ) chỉ chiếm 2.684 trong 15.078 ca năm 2025. Với người đang đi làm, ngưỡng chung chỉ đưa 54% số ca vào diện mời khám (mời 15% danh sách), và điểm số cao hơn tỉ lệ thật khoảng 1,3 lần. Vì thế mỗi đợt khám chọn được bộ ngưỡng riêng cho người đang đi làm (mặc định cho đợt mới, mời từ 1,5%): trên người đang đi làm năm 2025 bộ này tìm 80% số ca, đổi lại phải mời 37% danh sách và cứ khoảng 28 người được mời mới có 1 người từng đột quỵ. Phép so với cách xếp theo tuổi ở nhóm này chưa tính lại cho mô hình đang triển khai.
- Điểm số thấp hơn tỉ lệ thật ở một số nhóm chủng tộc (quan sát / kỳ vọng năm 2025: người bản địa Mỹ hoặc Alaska 1,38 (292 ca), người bản địa Hawaii hoặc đảo Thái Bình Dương 1,33 (100 ca), đa chủng tộc 1,32 (404 ca), da đen 1,29 (1.414 ca), chủng tộc khác 1,21 (141 ca)): thứ tự xếp trong từng nhóm vẫn tốt, nhưng con số tuyệt đối của các nhóm này bị đánh giá thấp. Chủng tộc không phải đầu vào của mô hình.

## Nguồn

- CDC - Behavioral Risk Factor Surveillance System (BRFSS), dữ liệu khảo sát hằng năm toàn quốc (tệp LLCP), 2019, 2021, 2023, 2025.
- US EPA - AirData (Air Quality System), 2016-2024.
- Lịch sử: mô hình SMART dùng trước ngày 09/12/2026 học từ CDC - SMART: BRFSS City and County Data (chỉ vùng đô thị), cùng các năm khảo sát; mô hình đang triển khai không học từ bộ này ([docs/05](docs/05_tong_ket_cac_lan_huan_luyen.md), lần 2 và 11).
- Bushnell và cs. (2024). *Guideline for the Primary Prevention of Stroke*. Stroke 55:e344–e424.
- Rajagopalan và cs. (2020). *Personal-Level Protective Actions Against Particulate Matter Air Pollution Exposure*. Circulation 142(23).
- Yuan và cs. (2019). *Long-term exposure to PM2.5 and stroke: a systematic review and meta-analysis of cohort studies*. Environmental Research.
- Ke và cs. (2017) LightGBM · Gorishniy và cs. (2021) FT-Transformer · Lundberg, Lee (2017) SHAP.

[Model card](reports/model_card.md) mô tả mô hình đang triển khai. Các báo cáo khám phá dữ liệu, xử lý mất cân bằng, [phân tích độ nhạy](reports/sensitivity_report.md) và giải thích mô hình trong [`reports/`](reports) làm ngày 08/12/2026 cho mô hình SMART trước đó, chưa chạy lại. Tài liệu kỹ thuật nằm trong [`docs/`](docs): [dữ liệu và đặc trưng](docs/01_du_lieu_va_dac_trung.md), [huấn luyện và kiểm định](docs/02_huan_luyen_va_kiem_dinh.md), [web và quy trình](docs/03_web_va_quy_trinh.md), [tài liệu tham khảo](docs/04_tai_lieu_tham_khao.md), [tổng kết mọi lần huấn luyện](docs/05_tong_ket_cac_lan_huan_luyen.md).
