# Tổng kết mọi lần huấn luyện: được gì, hỏng gì, vì sao

Tài liệu này gom mọi lần huấn luyện và thử nghiệm của dự án, từ bản 1.x (bộ Kaggle) tới bản 2.0 (BRFSS) và các
lần thử sau đó, để không phải chạy lại những gì đã có câu trả lời. Mỗi lần ghi bốn điều: làm gì, kết quả, học được
gì, và chỗ không làm được hoặc làm sai kèm nguyên nhân. Cuối tài liệu là danh sách "không cần thử lại" và cấu hình
tốt nhất hiện có.

Quy ước đọc số: AUC-PR là thước đo chính (dữ liệu lệch, chỉ khoảng 4% là ca đột quỵ; mức ngẫu nhiên bằng đúng tỉ lệ
đó). "Tìm được" là recall ở ngưỡng mời khám, "phải mời" là phần danh sách vượt ngưỡng. O/E là số ca quan sát chia
tổng con số dự đoán: 1 là con số khớp thực tế, dưới 1 là con số cao hơn thực tế.

## Mười bốn lần trong một bảng

| Lần | Câu hỏi | Trả lời |
|---|---|---|
| 1 | Bộ Kaggle 5.110 hồ sơ có đủ để dựng mô hình? | Không: 50 ca kiểm thử, mô hình chọn được kém hồi quy logistic, học ngược y văn |
| 2 | Dữ liệu nào đủ lớn, có năm, có nơi? | BRFSS SMART ghép EPA: 810.100 hồ sơ, kiểm định ngoài theo thời gian |
| 3 | Có nên lấy mẫu lại cho cân bằng? | Không: không tăng xếp hạng, làm con số sai 9 đến 10 lần |
| 4 | Mô hình nào? | 7 mô hình đầu ngang nhau; chọn cây có ràng buộc để giải thích chính xác |
| 5 | Tinh chỉnh sâu hơn? | Không thêm gì |
| 6 | Môi trường và biến khác có giúp? | Môi trường không giúp xếp hạng; biến giúp được đều là hậu quả hoặc hoàn cảnh |
| 7 | Bỏ ràng buộc tuổi hại tới đâu? | 7 trên 123.349 hồ sơ đổi nhóm |
| 8 | Còn cách nào nâng điểm? | Không: đường cong học phẳng, ghép mô hình và biến chi tiết đều dưới ngưỡng |
| 9 | Doanh nghiệp có cần ngưỡng riêng? | Có: tìm 79% thay vì 55% số ca người đang đi làm |
| 10 | Mang sang vùng chưa thấy được không? | Được: ROC-AUC chênh không quá 0,001 |
| 11 | Học toàn quốc, thêm nông thôn có tốt hơn? | Không đo được khác biệt; mô hình cũ vẫn tìm 83% ca ở nông thôn |
| 12 | Ràng buộc tuổi, tinh chỉnh lại trên dữ liệu gấp đôi? | Ràng buộc tuổi vẫn mất 0,0026; tham số mới +0,0002 |
| 13 | Ứng viên toàn quốc trên năm 2025? | Qua luật, nhưng chỉ thêm khoảng 1 ca trên 5.000 người mời |
| 14 | Học có trọng số khảo sát? | Kém hơn: −0,0025 |

## Lần 1. Bản 1.x: bộ Kaggle 5.109 hồ sơ (tháng 12/2026, trước bản 2.0)

**Làm gì.** Bộ "Stroke Prediction Dataset" trên Kaggle: 5.110 hồ sơ, 249 ca đột quỵ, 10 đặc trưng (tuổi, giới,
tăng huyết áp, bệnh tim, hôn nhân, loại công việc, nơi ở, đường huyết trung bình, BMI, hút thuốc). Tách ngẫu nhiên
một tập kiểm thử 1.022 hồ sơ (50 ca). So 5 cách xử lý mất cân bằng, 5 mô hình, tinh chỉnh LightGBM bằng 30 phép thử
Optuna, ngưỡng mời khám 5,6% và nhóm Cao 8,8%.

**Kết quả.**

| Mô hình | AUC-PR kiểm định chéo | AUC-PR tập kiểm thử | ROC-AUC tập kiểm thử |
|---|---|---|---|
| LightGBM (được chọn) | 0,211 ± 0,045 | 0,229 | 0,833 |
| XGBoost | 0,211 ± 0,032 | 0,218 | 0,825 |
| Gradient Boosting | 0,199 ± 0,030 | 0,189 | 0,816 |
| Logistic Regression | 0,187 ± 0,040 | **0,274** | **0,839** |
| Cây quyết định | 0,146 ± 0,032 | 0,166 | 0,789 |

Tìm được 40/50 ca khi mời 27% danh sách. Khoảng tin cậy 95% của ROC-AUC 0,769 đến 0,885, của AUC-PR 0,167 đến 0,344.

**Học được.** Giữ nguyên phân bố dữ liệu cho xác suất sát thực tế (dự đoán trung bình 4,7% so với tỉ lệ thật 4,9%);
trọng số lớp và lấy mẫu lại thổi xác suất lên 14% đến 32% mà không xếp hạng tốt hơn. Ngưỡng phải chọn theo số ca
muốn tìm, không dùng 0,5.

**Không làm được và vì sao.**

- **Con số đẹp nhưng không đáng tin.** Tập kiểm thử chỉ có 50 ca: khoảng tin cậy rộng tới mức không phân biệt được
  các mô hình. Logistic Regression thắng LightGBM trên tập kiểm thử (0,274 so với 0,229) dù thua trên kiểm định
  chéo, tức thứ hạng giữa các mô hình chỉ là nhiễu.
- **Mô hình gần như chỉ xếp theo tuổi.** Riêng tuổi đạt ROC-AUC 0,835 (mô hình 0,833). Mời 283 người lớn tuổi nhất
  tìm được 38/50 ca, mô hình 40/50. Ở người 18 đến 60 tuổi, nhóm của một doanh nghiệp, mô hình tìm 2/11 ca, ROC-AUC
  0,62, kém cả xếp theo tuổi (0,64). Nguyên nhân: 10 đặc trưng của bộ Kaggle có ít thông tin ngoài tuổi.
- **Mốc so sánh quá dễ.** Hiệu quả được so với chọn ngẫu nhiên. Mốc công bằng là xếp theo tuổi và luật đếm yếu tố
  nguy cơ mà phòng khám vẫn dùng; so với mốc đó, mô hình chỉ hơn 1 đến 2 ca, trong sai số.
- **Học ngược y văn.** Bỏ thuốc làm con số tăng (nhóm đã bỏ thuốc già hơn), đường huyết 140 mg/dL bị coi là làm
  giảm nguy cơ. Mô hình học tương quan trong một bộ dữ liệu nhỏ, không có ràng buộc nào ngăn.
- **Ô trống mang thông tin của nhãn.** 201 hồ sơ thiếu BMI có tỉ lệ đột quỵ 19,9% (4,3% ở hồ sơ có BMI); điền
  trung vị khiến mô hình học rằng BMI quanh trung vị là nguy hiểm.
- **Dữ liệu không rõ nguồn**, 17% là người dưới 18 tuổi, không có năm hay nơi thu thập nên không kiểm định ngoài
  được.

**Kết luận của lần 1:** không sửa được bằng mô hình tốt hơn; phải đổi dữ liệu. Đó là lý do của bản 2.0.

## Lần 2. Dựng lại dữ liệu: BRFSS SMART ghép EPA (bản 2.0)

**Làm gì.** 810.100 hồ sơ khảo sát CDC BRFSS (phần SMART, có mã vùng đô thị) các năm 2019, 2021, 2023, 2025, ghép
5 số đo môi trường của EPA theo vùng đô thị, trung bình 3 năm liền trước năm khảo sát. 19 đặc trưng: tuổi, giới,
BMI, 8 bệnh nền, 3 thói quen, 5 số đo môi trường. Phát triển trên 2019 đến 2023 (647.463 hồ sơ, 23.729 ca), giữ
năm 2025 (162.637 hồ sơ, 6.396 ca) để kiểm định ngoài theo thời gian. Kiểm định chéo 5 fold chia theo vùng đô thị.

**Học được.** Bộ dữ liệu có nguồn, có năm, có nơi thì mới kiểm định ngoài được, và với 6.396 ca ở năm kiểm định,
khoảng tin cậy hẹp đủ để so mô hình. Chia fold theo vùng là bắt buộc khi có biến cấp vùng: người cùng vùng có chung
số đo môi trường, chia ngẫu nhiên sẽ cho mô hình "nhớ" vùng.

**Không làm được và vì sao.** Nhãn vẫn là "đã từng đột quỵ" do tự khai (tỉ lệ hiện mắc), không phải nguy cơ trong
N năm tới, vì BRFSS là khảo sát cắt ngang; không có bộ dữ liệu công khai nào cùng cỡ có theo dõi theo thời gian.
Khảo sát chỉ gặp người còn sống sau đột quỵ.

## Lần 3. Xử lý mất cân bằng trên dữ liệu mới

**Làm gì.** Bốn cách, LightGBM tham số mặc định, mẫu con 200.000 hồ sơ, kiểm định chéo theo vùng.

| Cách | AUC-PR | Con số dự đoán trung bình | O/E |
|---|---|---|---|
| Giữ nguyên phân bố (chọn) | 0,1453 | 3,6% | 1,01 |
| Trọng số lớp | 0,1452 | 31,4% | 0,11 |
| Giảm mẫu lớp đa số | 0,1341 | 36,1% | 0,10 |
| SMOTE | 0,0644 | 23,4% | 0,15 |

**Học được.** Cùng kết luận với lần 1, giờ chắc chắn hơn: lấy mẫu lại không giúp xếp hạng mà làm con số sai lệch
gấp 9 đến 10 lần. **Vì sao SMOTE hỏng nặng:** nó nội suy giữa hai hồ sơ, nên tạo ra "người" có giá trị nửa vời ở các
cột mã hoá one-hot (nửa hút thuốc, nửa không) không tồn tại trong thực tế; với 18 trên 19 cột là rời rạc, mô hình
học trên dữ liệu giả.

## Lần 4. So 12 mô hình và luật chọn viết trước

**Làm gì.** Hồi quy logistic, 4 mô hình cây (HistGradientBoosting, XGBoost, LightGBM, CatBoost), 3 mức ràng buộc
đơn điệu của LightGBM, 2 mô hình học sâu (MLP, FT-Transformer), 2 cách ghép. Luật chọn viết trước: chỉ họ cây (để
giải thích bằng TreeSHAP chính xác), ưu tiên mức ràng buộc chặt nhất còn kém mô hình cây tốt nhất không quá 0,001
AUC-PR, đối chứng ngoài họ cây phải hơn từ 0,005 mới cân nhắc đổi.

**Kết quả.** Bảy mô hình đầu cách nhau chưa tới 0,002 AUC-PR (độ lệch giữa các fold khoảng 0,007). Được chọn:
LightGBM ràng buộc đơn điệu ở 3 biến ô nhiễm, AUC-PR kiểm định chéo 0,1585. Ghép với FT-Transformer hơn 0,0004,
dưới ngưỡng 0,005. Học sâu không hơn cây. Năm 2025: ROC-AUC 0,810, AUC-PR 0,165 (4,2 lần mức ngẫu nhiên 0,039), tìm
80,1% số ca khi mời 34,9%, O/E 1,02. Cùng số người mời, tìm hơn xếp theo tuổi 1.005 ca; ở tuổi 18 đến 64 tìm 1.337
ca so với 695.

**Học được.** Với 19 đặc trưng dạng bảng, kiến trúc mô hình không còn là chỗ lấy thêm điểm; chọn mô hình theo điều
cần có (giải thích chính xác, không học ngược y văn) rẻ hơn nhiều so với đuổi theo 0,001.

**Không làm được và vì sao.**

- **Lần chạy đầy đủ đầu tiên chết ở CatBoost vì hết bộ nhớ** (máy chỉ còn khoảng 1,7 GB RAM trống). Sửa bằng cách
  lưu đệm từng ứng viên và chạy lại từ chỗ dừng.
- **Luật chọn bị sửa hai lần, lần hai sau khi đã thấy kết quả 2025.** Nấc ràng buộc 10 yếu tố ban đầu kém 0,0035,
  vượt dung sai; nấc "tuổi + 3 biến ô nhiễm" được thêm sau khi lần chạy trước đã in số của năm 2025. Mô hình được
  chọn không đổi vì nấc mới cũng vượt dung sai, nhưng không thể nói năm 2025 "chưa từng được nhìn". Bài học: luật
  phải viết đủ các nấc trước lần chạy đầu tiên.
- **Ràng buộc theo tuổi không giữ được.** Mô hình bị cấm cho con số giảm khi tuổi tăng thì mất 0,0028 AUC-PR. Nguyên
  nhân nằm ở dữ liệu: người trẻ khai rất nhiều bệnh nền có tỉ lệ từng đột quỵ cao hơn người già khai như vậy.

## Lần 5. Tinh chỉnh sâu

**Làm gì.** 24 phép thử Optuna thêm cho mô hình được chọn. **Kết quả:** 0,1584 so với 0,1585, bị từ chối.
**Học được:** tham số vòng đầu đã ở vùng phẳng; thêm phép thử chỉ khớp vào nhiễu của các fold.

## Lần 6. Môi trường và các biến cố ý không dùng

**Làm gì.** Cùng thuật toán, chỉ khác tập đặc trưng.

| Thay đổi so với 19 đặc trưng | AUC-PR kiểm định chéo | Năm 2025 | Quyết định |
|---|---|---|---|
| Bỏ 5 biến môi trường | +0,0012 (bỏ đi lại tốt hơn) | −0,0002 (không phân biệt được với 0) | Giữ môi trường làm bối cảnh, không vì điểm số |
| Thêm học vấn, chủng tộc, hôn nhân, nhà ở, việc làm | +0,0147 | +0,0126 | Loại: chấm theo hoàn cảnh là không công bằng |
| Thêm sức khỏe tự đánh giá, khó đi lại | +0,0156 | +0,0159 | Loại: là hậu quả của đột quỵ |
| Thêm thuốc huyết áp, thuốc mỡ máu | +0,0015 | +0,0037 | Loại: sau đột quỵ gần như ai cũng được kê |
| Thêm hen, viêm khớp, ung thư | +0,0017 | −0,0010 | Loại: không ổn định, biểu mẫu dài hơn |

**Học được.** Mọi biến nâng điểm rõ đều là hậu quả của đột quỵ hoặc là hoàn cảnh kinh tế xã hội. Một mô hình dùng
chúng sẽ đẹp trên giấy và vô dụng khi sàng lọc người chưa đột quỵ. Môi trường đo ở cấp vùng không phân biệt được hai
người sống cạnh nhau, nên không giúp xếp hạng.

**Không làm được và vì sao.** NO2 đi ngược chiều ràng buộc: trong dữ liệu, OR của NO2 dưới 1 ở cả bốn cách hiệu
chỉnh (0,909 khi đưa cả bốn số đo ô nhiễm vào cùng lúc). Mô hình vẫn bị ép theo chiều y văn; chiều đó không đến từ
dữ liệu này.

## Lần 7. Soi hướng tuổi

**Làm gì.** 123.349 hồ sơ năm 2025, thêm 10 tuổi, giữ nguyên mọi mục khác, chấm lại. **Kết quả:** 1.416 hồ sơ (1,1%)
có con số giảm, nhưng chỉ 7 hồ sơ (0,006%) tụt nhóm. **Học được:** cái giá của việc không ràng buộc tuổi là thứ tự
trong nhóm Cao có thể không theo tuổi; việc ai thuộc nhóm nào gần như không đổi. Giới hạn này được ghi trên trang
Tiêu chí và hiện trên biểu đồ "cùng hồ sơ ở các tuổi khác".

## Lần 8. Thử cải thiện thêm sau bản 2.0

**Làm gì.** Chỉ dữ liệu phát triển, 5 fold theo vùng, so cặp với mô hình triển khai (0,1585).

| Hướng thử | Chênh AUC-PR | Vì sao không dùng |
|---|---|---|
| Học trên 25% / 50% / 75% dữ liệu | 0,1550 / 0,1568 / 0,1572 so với 0,1585 | Gấp 4 lần dữ liệu chỉ thêm 0,0035: đường cong học đã phẳng |
| Trung bình 5 hạt giống; học chậm gấp 3 | +0,0000; −0,0001 | Không có gì để thêm |
| Ghép LightGBM + CatBoost; + FT-Transformer | +0,0002; +0,0007 | Dưới 0,005 của luật, mất giải thích chính xác |
| Chỉ học tuổi 18 đến 64; tăng trọng số nhóm này | −0,0011; −0,0005 đến −0,0010 | Kém hơn cả trong chính nhóm đó: người lớn tuổi dạy mô hình về bệnh nền |
| Huyết áp ranh giới, số năm đái tháo đường, hút mỗi ngày | +0,0005 cả ba (khoảng tin cậy chứa 0) | Mô hình đã nắm được qua tuổi và chẩn đoán |
| Số ly rượu bia, uống say | +0,0012 | Theo chiều sai: người không uống có tỉ lệ từng đột quỵ cao nhất (người bỏ rượu vì bệnh) |

**Học được.** Giới hạn nằm ở thông tin của 19 đầu vào hợp lệ, không ở cách học hay lượng dữ liệu.

## Lần 9. Bộ ngưỡng riêng cho người đang đi làm

**Làm gì.** Không huấn luyện lại. Chọn hai ngưỡng theo đúng luật cũ (tìm 80% và 50% số ca) nhưng chỉ trên người
đang đi làm của dữ liệu phát triển.

| Trên 83.382 người đang đi làm năm 2025 | Mời từ | Tìm được | Phải mời |
|---|---|---|---|
| Ngưỡng chung | 3,49% | 55,2% | 15,2% |
| Ngưỡng cho người đang đi làm | 1,39% | 79,4% | 37,4% |

**Học được.** Đây là lần duy nhất kết quả cho doanh nghiệp tốt lên rõ, và nó đến từ ngưỡng chứ không từ mô hình.
**Vì sao ngưỡng chung hụt:** người đang đi làm khỏe hơn mặt bằng chung (tỉ lệ từng đột quỵ 1,47% so với 3,93%);
72% số ca của năm 2025 là người đã nghỉ hưu hoặc không thể làm việc, nên ngưỡng chọn cho mọi người lớn bị kéo lên.
**Cái giá:** mời gấp 2,5 lần; con số của từng người vẫn cao hơn tỉ lệ thật khoảng 1,4 lần ở nhóm này.

## Lần 10. Bỏ hẳn một vùng khi học

**Làm gì.** Năm lần, mỗi lần bỏ một vùng của nước Mỹ khỏi dữ liệu học, chấm năm 2025 của chính vùng đó.

| Vùng bị bỏ | Ca 2025 | ROC-AUC: chưa thấy vùng / đã thấy vùng | Tìm được | Phải mời | O/E |
|---|---|---|---|---|---|
| Đông Bắc | 1.388 | 0,811 / 0,812 | 78% | 32% | 0,95 |
| Trung Tây | 2.035 | 0,810 / 0,810 | 81% | 35% | 1,08 |
| Miền Nam | 1.954 | 0,808 / 0,808 | 85% | 41% | 1,07 |
| Miền Tây | 949 | 0,804 / 0,805 | 74% | 30% | 1,03 |
| Puerto Rico, Guam... | 70 | 0,821 / 0,819 | 84% | 38% | 0,74 |

**Học được.** Thứ tự mời mang sang vùng chưa thấy gần như nguyên vẹn; số ca tìm được và số người phải mời đổi theo
nơi, và ở dân cư khác hẳn (Puerto Rico) con số cao hơn thực tế khoảng 1,35 lần.

## Lần 11. BRFSS toàn quốc: thêm nông thôn, gấp đôi dữ liệu (tháng 12/2026)

**Làm gì.** Tải bộ BRFSS toàn quốc (LLCP) cùng bốn năm: mọi bang, cả nông thôn. Phát triển 2019 đến 2023: 1.249.085
hồ sơ, 50.429 ca, 54 bang và lãnh thổ (gần gấp đôi bộ SMART). Kiểm định 2025: 341.620 hồ sơ, 15.078 ca, trong đó
44.580 người ở hạt nông thôn. Tệp công khai không có mã vùng đô thị, nên 5 số đo môi trường gắn ở cấp **bang**.
Kịch bản: `_tmp/national/build.py`, `train.py`; kết quả `train_results.json`.

Bốn mô hình chấm trên cùng 341.620 hồ sơ năm 2025:

- **A:** mô hình đang triển khai, chỉ học người ở vùng đô thị;
- **A0:** như A nhưng bỏ trống số đo môi trường;
- **B:** cùng thuật toán và tham số, học trên toàn quốc;
- **C:** như B nhưng không dùng môi trường.

Ngưỡng của B và C chọn trên dự đoán ngoài fold (5 fold theo bang) của 2019 đến 2023, đúng luật cũ.

| Nhóm năm 2025 | Hồ sơ | Ca | A: AUC-PR / ROC-AUC | A: tìm được / phải mời | B: AUC-PR / ROC-AUC | B: tìm được / phải mời |
|---|---|---|---|---|---|---|
| Tất cả | 341.620 | 15.078 | 0,1681 / 0,801 | 81,3% / 38,1% | 0,1687 / 0,801 | 80,2% / 36,9% |
| Thành thị | 291.201 | 12.595 | 0,1667 / 0,804 | 81,0% / 37,2% | 0,1672 / 0,804 | 80,0% / 36,0% |
| Nông thôn | 44.580 | 2.290 | 0,1759 / 0,776 | 83,0% / 45,5% | 0,1767 / 0,776 | 81,4% / 44,1% |
| 18 đến 64 tuổi | 206.447 | 4.960 | 0,1585 / 0,832 | 63,9% / 16,2% | 0,1586 / 0,832 | 62,7% / 15,4% |
| Đang đi làm, ngưỡng riêng | 164.449 | 2.684 | 0,0872 / 0,794 | 81,4% / 39,5% | 0,0867 / 0,794 | 79,9% / 37,2% |
| Đang đi làm ở nông thôn, ngưỡng riêng | 19.414 | 397 | 0,1092 / 0,775 | 83,6% / 47,9% | 0,1102 / 0,776 | 81,4% / 45,3% |

Chênh lệch so cặp trên cùng hồ sơ, khoảng tin cậy 95% lấy mẫu lại theo bang:

| So sánh | Tất cả | Nông thôn | Đang đi làm |
|---|---|---|---|
| B − A (học toàn quốc) | +0,0005 (−0,0001 đến +0,0013) | +0,0008 (−0,0014 đến +0,0040) | −0,0004 (−0,0020 đến +0,0014) |
| C − A (học toàn quốc, không môi trường) | +0,0004 (−0,0008 đến +0,0019) | +0,0011 (−0,0016 đến +0,0059) | +0,0008 (−0,0015 đến +0,0031) |
| A0 − A (bỏ trống môi trường) | −0,0007 (−0,0018 đến +0,0003) | −0,0007 (−0,0026 đến +0,0027) | +0,0008 (−0,0008 đến +0,0025) |

**Học được.**

- **Mô hình chỉ học người thành phố vẫn dùng được cho người nông thôn**, nhóm nó chưa từng thấy: tìm 83% số ca, O/E
  1,04. Đây là bằng chứng trực tiếp nhất cho câu hỏi "đặt ở nơi khác có dùng được không".
- **Gấp đôi dữ liệu và thêm nông thôn không làm mô hình tốt hơn.** Mọi khoảng tin cậy đều chứa 0, đúng như đường cong
  học ở lần 8 đã báo trước.
- **ROC-AUC ở nông thôn thấp hơn (0,776 so với 0,804) ở cả A lẫn B.** Vì B đã học người nông thôn mà vẫn chỉ đạt
  0,776, chỗ thấp hơn đến từ chính nhóm người (khó phân biệt hơn), không phải do mô hình thiếu dữ liệu nông thôn.
- **Bộ ngưỡng cho người đang đi làm mang đi được:** trên người đang đi làm toàn quốc nó tìm 81,4% số ca khi mời
  39,5%, sát con số 79,4% và 37,4% đo trên bộ SMART.
- **Môi trường gần như không đổi gì:** bỏ trống cả 5 số đo làm ROC-AUC giảm 0,0007, có ý nghĩa thống kê nhưng nhỏ
  tới mức không đổi thứ tự mời của ai đáng kể.

**Không làm được và vì sao.** Môi trường cấp bang thô hơn cấp vùng đô thị, nên phép thử này không trả lời được câu
hỏi "môi trường chi tiết hơn có giúp không"; nó chỉ cho thấy mô hình không phụ thuộc vào môi trường để xếp hạng.

## Lần 12. Trên dữ liệu toàn quốc: ràng buộc tuổi và tinh chỉnh lại (tháng 12/2026)

**Làm gì.** Chỉ dữ liệu phát triển toàn quốc 2019 đến 2023, cùng 5 fold theo bang cho mọi ứng viên, năm 2025 không
được đọc. Hai luật viết trong đầu kịch bản trước khi chạy (`_tmp/national/round2.py`):

- nấc "tuổi + 3 biến ô nhiễm" được ưu tiên nếu kém nấc "3 biến ô nhiễm" không quá 0,001;
- tham số tinh chỉnh lại (16 phép thử Optuna, khởi đầu từ tham số đang dùng) chỉ được nhận nếu AUC-PR ngoài fold
  cao hơn.

| Ứng viên | AUC-PR ngoài fold | Chênh so với 3 biến ô nhiễm, tham số đang dùng (khoảng tin cậy theo bang) | Theo luật |
|---|---|---|---|
| 3 biến ô nhiễm, tham số đang dùng | 0,1660 | | đối chứng |
| Tuổi + 3 biến ô nhiễm, tham số đang dùng | 0,1633 | −0,0026 (−0,0032 đến −0,0020) | loại |
| 3 biến ô nhiễm, tham số mới | 0,1662 | +0,0002 (−0,0002 đến +0,0006) | qua vòng, kiểm 2025 |
| Tuổi + 3 biến ô nhiễm, tham số mới | 0,1637 | −0,0022 (−0,0028 đến −0,0015) | loại |

Tham số mới: 700 cây, học chậm hơn (0,0165), 16 lá, ít điều chuẩn hơn. 16 phép thử dao động từ 0,1434 đến 0,1665;
chỉ 4 phép thử chạm 0,166.

**Học được.**

- **Ràng buộc tuổi mất đúng chừng ấy ở dữ liệu khác:** −0,0026 trên toàn quốc so với −0,0028 trên SMART. Đây không
  phải nhiễu của một bộ dữ liệu; đó là đặc điểm của nhãn tự khai (người trẻ khai nhiều bệnh nền có tỉ lệ từng đột
  quỵ cao). Câu hỏi này đã đóng.
- **Tinh chỉnh lại trên dữ liệu gấp đôi chỉ thêm 0,0002**, khoảng tin cậy chứa 0. Tham số hiện tại đã nằm trên vùng
  phẳng của cả hai bộ dữ liệu.

## Lần 13. Kiểm ứng viên toàn quốc trên năm 2025 (tháng 12/2026)

**Làm gì.** Ứng viên là thuật toán đang dùng, học trên toàn quốc 2019 đến 2023 với tham số mới của lần 12; ngưỡng
chọn trên dự đoán ngoài fold của lần 12. Luật thay mô hình viết trong đầu `_tmp/national/finalist.py` trước khi chấm:
chỉ thay khi (1) AUC-PR trên toàn quốc 2025 cao hơn mô hình đang triển khai và khoảng tin cậy theo bang không chứa 0,
và (2) ở người nông thôn và người đang đi làm không kém quá 0,001. Sau đó đo thêm, không đổi luật
(`robust.py`): "cùng số người mời" (mời đúng số người mô hình cũ mời thì tìm thêm bao nhiêu ca), và bộ SMART 2025,
nơi môi trường đo theo vùng đô thị đúng loại số ứng dụng đang nhận.

| Năm 2025 | Mô hình đang triển khai: AUC-PR / ROC-AUC | Ứng viên: AUC-PR / ROC-AUC | Mời đúng số người như mô hình cũ: ca tìm thêm |
|---|---|---|---|
| Toàn quốc, tất cả (15.078 ca) | 0,1681 / 0,8009 | 0,1690 / 0,8015 | +26 trên 130.127 người mời (12.252 lên 12.278) |
| Thành thị | 0,1667 / 0,8040 | 0,1672 / 0,8045 | +27 |
| Nông thôn | 0,1759 / 0,7760 | 0,1781 / 0,7767 | −3 |
| Đang đi làm | 0,0872 / 0,7938 | 0,0874 / 0,7945 | +8 trên 65.031 người mời |
| 18 đến 64 tuổi | 0,1585 / 0,8315 | 0,1593 / 0,8325 | +17 |
| 65 tuổi trở lên | 0,1708 / 0,6995 | 0,1717 / 0,7002 | +9 |
| SMART, tất cả (6.396 ca) | 0,1654 / 0,8101 | 0,1653 / 0,8107 | +15 trên 56.803 người mời |
| SMART, đang đi làm | 0,0917 / 0,7944 | 0,0904 / 0,7950 | −1 |

Chênh lệch có khoảng tin cậy theo bang (toàn quốc) hoặc theo vùng đô thị (SMART):

| So sánh | AUC-PR | ROC-AUC |
|---|---|---|
| Toàn quốc, tất cả | +0,0009 (+0,0001 đến +0,0018) | +0,0006 (+0,0002 đến +0,0008) |
| Toàn quốc, nông thôn | +0,0023 (−0,0005 đến +0,0051) | +0,0007 (−0,0002 đến +0,0016) |
| Toàn quốc, đang đi làm | +0,0002 (−0,0015 đến +0,0019) | +0,0006 (−0,0001 đến +0,0016) |
| SMART, tất cả | −0,0000 (−0,0013 đến +0,0014) | +0,0006 (+0,0000 đến +0,0011) |
| SMART, 18 đến 64 tuổi | −0,0003 (−0,0033 đến +0,0027) | +0,0012 (+0,0003 đến +0,0022) |

O/E: ứng viên 1,04 trên toàn quốc (mô hình cũ 1,06) và 1,00 trên SMART (mô hình cũ 1,02). Với ngưỡng riêng của
mình, ứng viên tìm 80,2% số ca khi mời 36,8% trên toàn quốc (mô hình cũ 81,3% và 38,1%).

**Kết quả theo luật:** qua cả hai điều kiện, tức là theo luật viết trước thì thay.

**Học được.**

- **Đây là lần đầu một ứng viên qua được luật, và cái được rất nhỏ:** mời 130.127 người thì tìm thêm 26 ca, khoảng
  1 ca trên 5.000 người mời. Trên SMART, AUC-PR không đổi.
- **Cái được nhất quán là ROC-AUC (+0,0006 ở cả hai bộ kiểm định) và con số khớp thực tế hơn** (O/E gần 1 hơn ở cả
  hai). Mô hình học người của mọi bang nên con số trung bình bớt cao hơn thực tế.
- **Mỗi mô hình nhỉnh hơn trên "sân nhà":** mô hình cũ trên SMART, ứng viên trên toàn quốc.

**Chỗ sai của luật và vì sao.** Luật chỉ đòi khoảng tin cậy không chứa 0, không đòi mức chênh tối thiểu. Với 341.620
người, khoảng tin cậy hẹp tới mức chênh 0,0009 cũng "có ý nghĩa thống kê" dù không đổi gì đáng kể cho người được
mời. Bài học cho lần sau: luật phải ghi trước cả mức chênh đáng để thay, tính theo đơn vị người dùng hiểu (số ca tìm
thêm trên 10.000 người mời). Không sửa luật cho lần này sau khi đã thấy kết quả, vì đó đúng là lỗi của lần 4.

## Lần 14. Học có trọng số khảo sát (tháng 12/2026)

**Làm gì.** BRFSS có trọng số `_LLCPWT` để số liệu đại diện cho dân số. Thử học có trọng số (chuẩn hoá về trung bình
1), cùng tham số và fold với ứng viên lần 13. Luật viết trước: phải hơn và khoảng tin cậy không chứa 0.

**Kết quả.** AUC-PR ngoài fold 0,1637 so với 0,1662: −0,0025 (−0,0034 đến −0,0016). Chấm có trọng số cũng kém
(0,1666 so với 0,1686). Loại.

**Vì sao.** Trọng số lớn nhất gấp 119 lần trung bình; cỡ mẫu hiệu dụng chỉ còn 260.592 trên 1.249.085 hồ sơ (21%).
Học có trọng số là học chủ yếu từ một phần năm số người, nên nhiễu hơn. Trọng số khảo sát dùng để ước tính tỉ lệ của
dân số, không giúp xếp hạng từng người.

## Những gì không cần thử lại

Mỗi dòng là một hướng đã có câu trả lời. Chỉ nên mở lại khi có điều kiện ở cột cuối.

| Hướng | Kết quả | Bằng chứng | Chỉ thử lại khi |
|---|---|---|---|
| Lấy mẫu lại (SMOTE, giảm mẫu, trọng số lớp) | Không tăng xếp hạng, làm con số sai 9 đến 10 lần; SMOTE còn tụt hẳn | Lần 1, 3 | Không bao giờ: vấn đề nằm ở cách làm, không ở dữ liệu |
| Đổi kiến trúc mô hình, học sâu, ghép mô hình | 7 mô hình đầu cách nhau dưới 0,002; ghép thêm tối đa 0,0007 | Lần 4, 8 | Có loại dữ liệu mới (ảnh, chuỗi thời gian), không phải thêm cột bảng |
| Thêm phép thử Optuna trên cùng dữ liệu | 0,1584 so với 0,1585 (SMART); +0,0002 (toàn quốc) | Lần 5, 12 | Không: tham số đang ở vùng phẳng |
| Thêm dữ liệu cùng loại (thêm năm, thêm bang, gấp đôi) | 4 lần dữ liệu thêm 0,0035; gấp đôi bằng toàn quốc thêm 0,0005 (chứa 0), kèm tham số mới thêm 26 ca trên 130.127 người mời | Lần 8, 11, 13 | Không: đường cong học đã phẳng |
| Biến là hậu quả của đột quỵ (sức khỏe tự đánh giá, khó đi lại, thuốc) | Điểm tăng nhưng mô hình vô dụng khi sàng lọc | Lần 6 | Có nhãn theo dõi tương lai (đo trước khi bệnh xảy ra) |
| Biến kinh tế xã hội (học vấn, chủng tộc, nhà ở, việc làm) | Điểm tăng 0,013 đến 0,015 | Lần 6 | Không: chấm theo hoàn cảnh là không công bằng, nhất là ở doanh nghiệp |
| Chi tiết hơn về thói quen và bệnh (huyết áp ranh giới, số năm đái tháo đường, số điếu, rượu) | +0,0005 đến +0,0012, chứa 0 hoặc sai chiều | Lần 8 | Có số đo thật (huyết áp đo, HbA1c) thay cho tự khai |
| Chỉ học hoặc tăng trọng số người 18 đến 64 tuổi | Kém hơn cả trong chính nhóm đó | Lần 8 | Không |
| Ràng buộc con số tăng theo tuổi | Mất 0,0028 trên SMART, 0,0026 trên toàn quốc | Lần 4, 7, 12 | Nhãn không còn là tỉ lệ từng đột quỵ tự khai |
| Mô hình riêng cho từng vùng, nông thôn | Thứ tự mời mang sang nơi chưa thấy gần như nguyên vẹn | Lần 10, 11 | Nơi mới có dân cư khác hẳn VÀ có dữ liệu có nhãn của chính nơi đó |
| Môi trường chi tiết hơn để xếp hạng tốt hơn | Bỏ trống cả 5 số đo chỉ đổi ROC-AUC 0,0007 | Lần 6, 11 | Có số đo phơi nhiễm của từng người (nơi ở chính xác, nghề) |
| Trung bình nhiều hạt giống, học chậm hơn | +0,0000, −0,0001 | Lần 8 | Không |
| Học có trọng số khảo sát | −0,0025; cỡ mẫu hiệu dụng còn 21% | Lần 14 | Không: trọng số dùng để ước tính tỉ lệ dân số, không để xếp hạng |

## Dừng ở đâu và vì sao

Với 19 đầu vào hiện có, mọi hướng hợp lệ đã được thử: lượng dữ liệu, kiểu dữ liệu (đô thị, toàn quốc), kiến trúc,
tham số, ràng buộc, cách xử lý mất cân bằng, trọng số, và mọi biến bổ sung có trong BRFSS. Mười bốn lần cho cùng một
câu trả lời: giới hạn nằm ở thông tin mà một bảng hỏi tự khai mang được, không ở cách học.

Chạy thêm vòng trên cùng dữ liệu bây giờ có hại hơn có lợi. Mỗi lần đem một ứng viên ra năm 2025 là một lần "rút
thăm"; thử đủ nhiều thì sẽ có ứng viên thắng nhờ may, nhất là khi cái được chỉ cỡ 0,001. Vì vậy dự án dừng tìm mô
hình ở lần 14, và chỉ mở lại khi có một trong các điều kiện ở mục cuối.

## Cấu hình tốt nhất hiện có

- **Mô hình:** LightGBM ràng buộc đơn điệu ở PM2.5, NO2 và số ngày không khí xấu; 19 đầu vào; học trên BRFSS toàn
  quốc 2019, 2021, 2023 (1.249.085 hồ sơ, 54 bang). Đây là ứng viên của lần 13; bản này thay bản học trên SMART từ
  09/12/2026 (ghi trong `CHANGELOG.md`). Kiểm định chéo theo bang: ROC-AUC 0,810, AUC-PR 0,166. Năm 2025: ROC-AUC
  0,802, AUC-PR 0,169, tìm 80,2% số ca khi mời 36,8%, O/E 1,04. Năm 2025 đã được dùng một lần để quyết định thay mô
  hình (lần 13), nên con số năm 2025 không còn hoàn toàn "chưa từng nhìn".
- **Ngưỡng theo nhóm người được sàng lọc:** bộ chung cho mọi người lớn, bộ riêng cho người đang đi làm. Đây là thay
  đổi duy nhất từng làm kết quả tốt lên rõ. Với mô hình toàn quốc, năm 2025, ở người đang đi làm (tỉ lệ ca 1,6%): bộ
  riêng tìm 80,1% số ca khi mời 37,2%; bộ chung chỉ tìm 54,3% (mời 15,3%). O/E ở nhóm này là 0,77: con số trung bình
  của mô hình cao hơn thực tế khoảng 30%, nên chỉ dùng thứ tự mời, không đọc con số như nguy cơ tuyệt đối.
- **Sau lần 14:** các vòng chưng cất, sàng mọi biến của bảng hỏi và thêm câu hỏi hợp lệ (tài liệu `06`, vòng 1-4)
  không tìm thấy gì qua luật; mô hình giữ nguyên. Mục 8 của tài liệu `06` so dự án với mức cao nhất đã công bố.
- **Khi đặt ở nơi mới:** giữ mô hình; thứ tự mời mang đi được (lần 10, 11). Việc cần làm là đo lại ở nơi đó: con số
  trung bình so với tỉ lệ thật (O/E) và tỉ lệ phải mời. Nếu nơi đó có dữ liệu có nhãn của chính mình, chọn lại ngưỡng
  trên dữ liệu ấy theo cùng luật (tìm 80% số ca) trước khi nghĩ tới học lại.

## Khi nào mới đáng huấn luyện lại

1. **Có số đo thật thay cho tự khai:** huyết áp đo, đường huyết hoặc HbA1c, mỡ máu, và nhất là rung nhĩ, yếu tố
   nguy cơ đột quỵ mạnh mà BRFSS không hỏi.
2. **Có nhãn theo dõi:** ai bị đột quỵ trong N năm sau lần khám, thay cho "đã từng đột quỵ". Khi đó các biến đang bị
   loại vì là hậu quả của đột quỵ có thể xét lại, và ràng buộc tuổi có thể giữ được.
3. **Nơi mới có dữ liệu có nhãn và xếp hạng ở đó kém hẳn** (ROC-AUC tụt rõ, không chỉ con số lệch). Con số lệch thì
   chỉnh ngưỡng là đủ.
4. **Có BRFSS 2027** (đợt kế tiếp cùng nhịp hai năm của bộ dữ liệu): chấm lại để kiểm; chỉ học lại nếu kết quả tụt.
