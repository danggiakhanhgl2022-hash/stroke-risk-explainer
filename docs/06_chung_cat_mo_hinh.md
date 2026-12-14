# Chưng cất mô hình: học từ bài đã có, kết quả từng vòng, và những điều không được làm

Tài liệu này là sổ tay sống cho việc chưng cất mô hình (knowledge distillation) của dự án. Mỗi vòng thử ghi thêm
vào đây: làm gì, kết quả, học được gì, và sai ở đâu. Hai mục cuối là thứ phải đọc trước khi chạy vòng mới:
**"Quy tắc: không được làm"** và **"Việc cho vòng sau"**.

Kịch bản: `scripts/07_distill.py` (vòng 1), `scripts/07b_distill_round2.py` (vòng 2), `scripts/08_wide_data.py`,
`08b_screen_variables.py`, `08c_published_level.py`, `07c_distill_round3.py` (vòng 3), `08d_compact_inputs.py`
(vòng 4). Kết quả dạng số: `reports/tables/distill_round1.json`, `distill_round2.json`, `round3_variable_screen.json`,
`round3_published_level.json`, `distill_round3.json`, `round4_compact_inputs.json`. Dự đoán ngoài fold được lưu đệm
ở `_tmp/distill/` và `_tmp/round3/` (ngoài kho mã), chạy lại không mất phần đã xong. Mục 8 so dự án với mức cao nhất
đã công bố.

## 1. Chưng cất là gì, và ở dự án này nó nhằm vào đâu

Chưng cất là cho một mô hình "trò" học từ điểm số của một mô hình "thầy" thay vì (hoặc cùng với) nhãn 0/1. Nhãn
0/1 chỉ nói "người này đã từng đột quỵ hay chưa"; điểm của thầy nói "người như thế này có khoảng 7% khả năng", tức
ít nhiễu hơn nhiều.

Ở dự án này trò đã được định sẵn: đúng mô hình đang triển khai (LightGBM ràng buộc 3 biến ô nhiễm, 19 đầu vào,
giải thích bằng TreeSHAP chính xác). Câu hỏi là có thầy nào dạy được nó xếp hạng tốt hơn mà không phải đổi mô
hình, đổi đầu vào hay mất phần giải thích. Hai kiểu thầy có lý do để thử:

- **Thầy là mô hình ghép.** Tài liệu `05` (lần 4, 8) cho thấy ghép mô hình hơn tối đa 0,0007 AUC-PR nhưng mất giải
  thích chính xác. Chưng cất là cách duy nhất lấy phần hơn đó về một cây đơn.
- **Thầy có biến đặc quyền.** Các biến bị loại vì không công bằng (việc làm, chủng tộc) nâng điểm rõ (lần 6). Thầy
  được nhìn chúng lúc học; trò và ứng dụng thì không bao giờ nhận chúng.

## 2. Những gì học được từ các bài đã có

Đọc ngày 14/12/2026. Phần lớn là bản thảo arXiv hoặc bài hội nghị; con số trong đó chưa được dự án này kiểm lại.

| Nguồn | Họ làm gì | Rút ra cho dự án |
|---|---|---|
| Hinton, Vinyals, Dean 2015, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) | Trò học từ xác suất mềm của thầy ở "nhiệt độ" cao, trộn với nhãn thật theo một trọng số | Hai núm chính: tỉ lệ trộn nhãn mềm với nhãn thật, và độ mềm. Nhiệt độ rất cao tương đương khớp logit |
| Bucilă, Caruana, Niculescu-Mizil 2006 (Model Compression) và Ba, Caruana 2014 | Nén một mô hình ghép lớn vào một mô hình nhỏ; khớp logit bằng sai số bình phương | Với trò là cây, "khớp logit" là một biến thể đáng thử cạnh entropy chéo |
| Fakoor và cs. 2020, [Fast, Accurate, and Simple Models for Tabular Data via Augmented Distillation](https://arxiv.org/abs/2006.14284) | Chưng cất mô hình ghép của AutoGluon vào một mô hình đơn; sinh thêm hồ sơ giả (lấy mẫu Gibbs) để thầy chấm | Tăng cường dữ liệu là chỗ lấy điểm khi dữ liệu ít. AutoGluon bản hiện tại dùng MUNGE/SPUNGE ([tài liệu `distill()`](https://auto.gluon.ai/dev/api/autogluon.tabular.TabularPredictor.distill.html)) |
| Lee, Apostolopulos, Markov 2023 (Meta), [Practical Knowledge Distillation: Using DNNs to Beat DNNs](https://arxiv.org/abs/2302.12360) | Thay nhãn cứng bằng điểm của mô hình ghép, chưng cất về một mô hình boosting cho hệ thống thật | Ghép về một cây đơn là việc người ta làm thật trong sản xuất; lợi rõ ở dữ liệu cỡ lớn với thầy khác họ |
| Tanna và cs. 2026, [Pocket Foundation Models: Distilling TFMs into CPU-Ready Gradient-Boosted Trees](https://arxiv.org/abs/2605.18654) | Chưng cất TabICLv2 vào XGBoost trên 153 bộ dữ liệu | (1) Nhãn mềm phải là nhãn ngoài fold, nếu không trò kém cả học nhãn cứng. (2) Ghép nhiều thầy giúp trò là mạng nơ-ron, gần như không giúp trò là cây (+0,0004). (3) Thầy kém hơn boosting thì chưng cất làm hại. (4) Trò bằng thầy về AUC vẫn có thể lệch về hiệu chuẩn |
| [Distilling Tabular Foundation Models for Structured Health Data](https://arxiv.org/abs/2605.18702), 2026 | Chưng cất cho dữ liệu sức khỏe dạng bảng | Trò là cây cho cân bằng tốt nhất giữa độ chính xác, hiệu chuẩn và công bằng; trung bình nhiều thầy không ổn định |
| Lopez-Paz và cs. 2016, [Unifying distillation and privileged information](https://arxiv.org/abs/1511.03643) | "Chưng cất tổng quát": thầy học trên biến đặc quyền, trò học điểm của thầy bằng biến thường | Đúng khuôn cho "thầy được nhìn biến bị loại". Celik và cs. dùng cho mô hình liều warfarin ([arXiv 1611.08648](https://arxiv.org/abs/1611.08648)) |
| Menon và cs. 2021, [A statistical perspective on distillation](https://arxiv.org/abs/2005.10419) | Giải thích vì sao chưng cất giúp: thầy tốt là thầy ước lượng đúng xác suất thật, làm giảm phương sai của hàm mục tiêu | Lợi của chưng cất là giảm nhiễu nhãn. Khi dữ liệu đã đủ lớn để nhiễu tự triệt tiêu thì còn ít chỗ để lợi. Thầy phải hiệu chuẩn tốt, không chỉ xếp hạng tốt |
| Stanton và cs. 2021, [Does Knowledge Distillation Really Work?](https://arxiv.org/abs/2106.05945) | Đo "độ trung thành" của trò với thầy | Trò thường không bắt chước được thầy dù đủ sức; trò tốt lên và trò giống thầy là hai chuyện khác nhau. Phải đo cả hai |
| Cho, Hariharan 2019, [On the Efficacy of Knowledge Distillation](https://arxiv.org/abs/1910.01348); Mirzadeh và cs. 2020, [Teacher Assistant](https://arxiv.org/abs/1902.03393) | Thầy quá mạnh so với trò thì trò học kém | Thầy mạnh hơn không tự động cho trò tốt hơn; trò bị ràng buộc đơn điệu có thể không biểu diễn được hàm của thầy |
| Furlanello và cs. 2018, [Born-Again Neural Networks](https://arxiv.org/abs/1805.04770); [Revisiting Self-Distillation](https://arxiv.org/abs/2206.08491) | Tự chưng cất: thầy và trò cùng kiến trúc | Rẻ, đáng làm một biến thể; bài sau cho rằng ghép từ đầu thường hơn nhiều vòng tự chưng cất |
| [Teacher calibration và chưng cất](https://arxiv.org/abs/2508.20224), 2025 | Sai lệch hiệu chuẩn của thầy tương quan với kết quả của trò | Kiểm O/E của thầy trước khi dạy; ứng dụng này hiện con số phần trăm cho người dùng nên O/E của trò là điều kiện cứng |

Ba điều các nguồn nói giống nhau, và vì thế được đưa thẳng vào thiết kế:

1. **Nhãn mềm phải đến từ thầy chưa thấy nhãn của hồ sơ đó.** Thầy chấm lại dữ liệu nó đã học thì nhãn mềm quá
   tự tin và mang theo nhiễu của nhãn cứng.
2. **Lợi ích phụ thuộc vào khoảng cách thầy-trò.** Thầy chỉ hơn trò vài phần nghìn thì trần của chưng cất cũng chỉ
   vài phần nghìn.
3. **Phải đo hiệu chuẩn của trò**, không chỉ xếp hạng.

## 3. Thiết kế vòng 1

**Dữ liệu.** Chỉ dữ liệu phát triển toàn quốc 2019 đến 2023 (1.249.085 hồ sơ, 50.429 ca), đúng 5 fold theo bang
của mô hình triển khai. Năm 2025 không được chấm.

**Nhãn mềm "lồng".** Kiểm định chéo của trò cần nhãn mềm mà không rò rỉ. Với fold ngoài `k`, hồ sơ ở fold `j`
nhận điểm của thầy học trên ba fold còn lại (khác cả `k` lẫn `j`). Thầy bỏ `{k, j}` và thầy bỏ `{j, k}` là một,
nên chỉ cần 10 lần học cho mỗi thầy thay vì 20.

**Thầy.** LightGBM không ràng buộc (cùng tham số với mô hình triển khai), CatBoost, XGBoost, mô hình ghép trung
bình ba mô hình đó, và thầy đặc quyền (LightGBM có thêm việc làm và chủng tộc).

**Trò.** Đúng tham số, ràng buộc và tiền xử lý của mô hình triển khai; chỉ khác nhãn học. Biến thể: nhãn mềm hoàn
toàn, trộn nửa nhãn mềm nửa nhãn thật, khớp logit bằng sai số bình phương, tự chưng cất, thầy đặc quyền.

**Đối chứng.** (a) mô hình triển khai học nhãn 0/1; (b) kiểm tra khung: cùng nhãn 0/1 đi qua đường "trò" phải cho
lại đúng điểm của (a); (c) hai đối chứng âm cố ý làm sai, để đo cái giá của việc làm sai: thầy chấm lại chính dữ
liệu nó học, và nhãn ngoài fold thường (thầy đã thấy nhãn của fold đang chấm).

**Luật viết trước khi chạy** (nằm ở đầu `scripts/07_distill.py`). Trò chỉ được coi là hơn khi cả ba điều đúng trên
dự đoán ngoài fold:

1. AUC-PR cao hơn đối chứng, khoảng tin cậy 95% lấy mẫu lại theo bang không chứa 0;
2. mời đúng số người đối chứng mời ở ngưỡng tìm 80% số ca thì tìm thêm ít nhất 10 ca trên 10.000 người mời;
3. O/E trong khoảng 0,97 đến 1,03.

Điều 2 là bài học của lần 13 trong tài liệu `05`: với hơn một triệu hồ sơ, chênh 0,0009 cũng "có ý nghĩa thống
kê" dù không đổi gì cho người được mời.

## 4. Kết quả vòng 1 (14/12/2026)

Dự đoán ngoài fold trên 1.249.085 hồ sơ. "Chênh" là so cặp với mô hình triển khai, khoảng tin cậy 95% từ 500 lần
lấy mẫu lại theo bang. "Ca/10k" là số ca tìm thêm trên 10.000 người mời khi mời đúng số người đối chứng mời.

| Biến thể | AUC-PR | Chênh (khoảng tin cậy) | ROC-AUC | Ca/10k | O/E | Theo luật |
|---|---|---|---|---|---|---|
| **Mô hình triển khai, nhãn 0/1 (đối chứng)** | 0,1662 | | 0,8103 | | 0,992 | |
| Kiểm tra khung (nhãn 0/1 qua đường "trò") | 0,1662 | +0,0000 | 0,8103 | +0,0 | 0,992 | khung đúng |
| *Thầy:* LightGBM không ràng buộc | 0,1661 | −0,0000 (−0,0004 đến +0,0003) | 0,8104 | +0,5 | 0,998 | |
| *Thầy:* CatBoost | 0,1632 | −0,0030 (−0,0042 đến −0,0019) | 0,8100 | +0,2 | 0,999 | |
| *Thầy:* XGBoost | 0,1648 | −0,0013 (−0,0022 đến −0,0005) | 0,8098 | −0,5 | 1,003 | |
| *Thầy:* ghép 3 mô hình cây | 0,1661 | −0,0000 (−0,0005 đến +0,0005) | 0,8107 | +0,9 | 1,000 | |
| *Thầy:* đặc quyền (thêm việc làm, chủng tộc) | 0,1781 | +0,0119 (+0,0103 đến +0,0136) | 0,8215 | +22,7 | 1,001 | không phải ứng viên |
| Trò, thầy ghép, nhãn mềm hoàn toàn | 0,1656 | −0,0006 (−0,0013 đến +0,0002) | 0,8102 | +0,3 | 0,994 | loại |
| Trò, thầy ghép, nửa mềm nửa thật | 0,1663 | +0,0002 (−0,0003 đến +0,0007) | 0,8105 | +1,3 | 0,995 | loại |
| Trò, thầy ghép, khớp logit | 0,1640 | −0,0022 (−0,0030 đến −0,0013) | 0,8098 | +0,1 | 1,005 | loại |
| Trò, tự chưng cất, nửa mềm nửa thật | 0,1659 | −0,0003 (−0,0008 đến +0,0003) | 0,8102 | +0,5 | 0,994 | loại |
| Trò, thầy đặc quyền, nửa mềm nửa thật | 0,1661 | −0,0001 (−0,0006 đến +0,0004) | 0,8103 | +1,3 | 0,995 | loại |
| Trò, thầy đặc quyền, nhãn mềm hoàn toàn | 0,1649 | −0,0013 (−0,0020 đến −0,0003) | 0,8098 | −0,8 | 0,998 | loại |
| **SAI:** thầy chấm lại dữ liệu nó đã học | 0,1655 | −0,0007 (−0,0011 đến −0,0003) | 0,8099 | −0,0 | 0,993 | đối chứng âm |
| **SAI:** nhãn ngoài fold thường (rò rỉ) | 0,1687 | **+0,0025 (+0,0015 đến +0,0038)** | 0,8117 | +2,5 | 0,995 | đối chứng âm |

**Kết luận theo luật:** không trò nào qua. Mô hình triển khai giữ nguyên, năm 2025 không bị đụng tới.

**Học được.**

- **Không có thầy nào giỏi hơn trò mà không gian lận.** Mô hình ghép ba cây ngang đúng mô hình triển khai
  (−0,0000). Chưng cất chỉ chuyển được phần thầy hơn trò; ở đây phần đó bằng 0. Biến thể tốt nhất (+0,0002, tìm
  thêm 1,3 ca trên 10.000 người mời) nằm gọn trong nhiễu.
- **Thầy đặc quyền hơn hẳn (+0,0119) nhưng trò không thừa hưởng được gì (−0,0001).** Cái thầy biết thêm nằm trong
  hai biến trò không được nhìn; trung bình điểm của thầy theo 19 đầu vào lại đúng bằng thứ nhãn 0/1 đã dạy. Với
  1,25 triệu hồ sơ, nhiễu của nhãn 0/1 đã tự triệt tiêu, nên phần "giảm phương sai" mà lý thuyết hứa không còn chỗ
  dùng. Khớp với đường cong học phẳng ở tài liệu `05`.
- **Nhãn mềm hoàn toàn kém hơn trộn với nhãn thật** (−0,0006 so với +0,0002). Thầy lồng chỉ học trên 3/5 dữ liệu
  nên yếu hơn một chút; nhãn thật kéo trò về đúng.
- **Khớp logit bằng sai số bình phương là biến thể tệ nhất** (−0,0022). Một phần ba hồ sơ có nguy cơ dưới 1% và một nửa dưới 2%; ở thang
  logit, sai lệch nhỏ của thầy tại vùng đó bị phóng to và chiếm hết sức học của trò, trong khi thứ hạng được quyết
  định ở vùng nguy cơ cao.
- **Nhãn rò rỉ cho con số đẹp giả: +0,0025, khoảng tin cậy không chứa 0.** Đây là "kết quả tốt nhất" của cả vòng
  và nó sai hoàn toàn: thầy đã thấy nhãn của fold đang chấm, nhãn mềm chở thông tin đó sang trò. Nếu không có đối
  chứng âm, đây sẽ là mô hình được chọn.
- Hiệu chuẩn của mọi trò vẫn tốt (O/E 0,993 đến 1,005); chưng cất không làm hỏng con số.

## 4b. Kết quả vòng 2 (14/12/2026): thầy khác họ và trò rộng hơn

Kịch bản `scripts/07b_distill_round2.py`, luật viết trước ở đầu tệp. Cùng dữ liệu, cùng 5 fold theo bang, cùng cách
chấm với vòng 1. Số liệu gốc: `reports/tables/distill_round2.json`. Thời gian chạy: 50 phút trên máy Mac (GPU của
chip Apple cho FT-Transformer và MLP).

**Bước A, đo thầy trước khi dạy (quy tắc 3).**

| Thầy | AUC-PR | Chênh (khoảng tin cậy) | ROC-AUC | Ca/10k | O/E | Cổng thầy |
|---|---|---|---|---|---|---|
| **Mô hình triển khai (đối chứng)** | 0,1662 | | 0,8103 | | 0,992 | |
| FT-Transformer | 0,1646 | −0,0016 (−0,0023 đến −0,0009) | 0,8089 | −5,2 | 1,037 | |
| MLP | 0,1629 | −0,0033 (−0,0049 đến −0,0017) | 0,8082 | −2,9 | 1,014 | |
| Ghép 2: LightGBM + FT-Transformer | 0,1667 | +0,0005 (+0,0001 đến +0,0009) | 0,8105 | −1,0 | 1,017 | qua |
| Ghép 5: ba cây + FT-Transformer + MLP | 0,1668 | +0,0006 (+0,0002 đến +0,0011) | 0,8109 | +1,3 | 1,010 | qua, được chọn |

**Bước B, dạy trò bằng nhãn lồng của thầy ghép 5.**

| Trò | AUC-PR | Chênh (khoảng tin cậy) | ROC-AUC | Ca/10k | O/E | Theo luật |
|---|---|---|---|---|---|---|
| Tham số triển khai, 50% nhãn mềm | 0,1663 | +0,0001 (−0,0003 đến +0,0007) | 0,8105 | +0,9 | 0,993 | loại (điều kiện 1) |
| Tham số triển khai, 80% nhãn mềm | 0,1662 | +0,0000 (−0,0006 đến +0,0007) | 0,8103 | +1,2 | 0,990 | loại (điều kiện 1) |
| Rộng gấp đôi, nhãn 0/1 (đối chứng của trò rộng) | 0,1665 | +0,0004 (−0,0000 đến +0,0008) | 0,8104 | +0,8 | 0,994 | đối chứng |
| **Rộng gấp đôi, 50% nhãn mềm** | **0,1670** | **+0,0009 (+0,0004 đến +0,0014)** | 0,8108 | +1,4 | 0,992 | loại (điều kiện 2) |

**Kết luận theo luật:** không trò nào qua. Trò tốt nhất qua điều kiện 1 (khoảng tin cậy không chứa 0) và điều kiện 3
(O/E), nhưng chỉ tìm thêm 1,4 ca trên 10.000 người mời, trong khi luật đòi ít nhất 10. Mô hình triển khai giữ
nguyên, năm 2025 không bị đụng tới.

**Học được.**

- **Lần đầu có một thầy không gian lận hơn mô hình triển khai**, và nó đến từ sự khác họ chứ không từ một mô hình
  giỏi hơn: FT-Transformer đứng riêng kém (−0,0016), MLP kém hơn nữa (−0,0033), nhưng ghép với cây thì hơn
  (+0,0006). Sai lầm của mạng nơ-ron và của cây không trùng nhau nên trung bình lại thì bù cho nhau.
- **Trò cùng sức chứa không nhận được gì** (+0,0001): 16 lá mỗi cây đã dùng hết cho nhãn 0/1, không còn chỗ chứa
  thêm điều thầy biết.
- **Trò rộng gấp đôi nhận được trọn phần hơn của thầy, còn nhỉnh hơn thầy** (0,1670 so với 0,1668). Tách ra bằng
  đối chứng: riêng tham số rộng cho +0,0004, thêm nhãn mềm cho +0,0009. Phần của chưng cất, đo đúng cách (so cặp trò
  rộng nhãn mềm với trò rộng nhãn 0/1, 500 lần lấy mẫu lại theo bang), là +0,0005 với khoảng tin cậy −0,0001 đến
  +0,0013 và +0,6 ca trên 10.000 người mời: **chưa đủ bằng chứng là chưng cất có chạy** trên dữ liệu lớn này. Bản
  đầu của mục này viết "bằng chứng chưng cất có chạy" từ hiệu của hai phép so riêng với đối chứng; agent soát lỗi
  tính lại phép so cặp ngày 14/12/2026 và thấy khoảng tin cậy chứa 0 (quy tắc 19).
- **Cái được vẫn quá nhỏ để đổi mô hình:** +0,0009 AUC-PR là 1,4 ca trên 10.000 người mời. Khoảng tin cậy không
  chứa 0 chỉ vì có 1,25 triệu hồ sơ. Điều kiện 2 của luật sinh ra đúng cho trường hợp này.
- Trần của hướng này đã thấy: thầy hơn +0,0006, trò lấy được hết. Muốn trò hơn nữa thì cần thầy hơn nữa, mà mọi
  thầy dùng cùng 19 đầu vào đều dừng quanh 0,167.

## 4c. Vòng 3, bước 1 (14/12/2026): sàng mọi biến của bảng hỏi

Hai vòng chưng cất cho thấy trên 19 đầu vào không còn gì để học thêm. Câu hỏi tiếp theo là thông tin thêm, nếu có,
nằm ở đâu trong bảng hỏi BRFSS. Kịch bản `scripts/08_wide_data.py` dựng một bảng rộng gồm mọi biến số của tệp LLCP
các năm phát triển (1.249.085 hồ sơ, 402 cột, khớp từng dòng với bộ dữ liệu của mô hình), và
`scripts/08b_screen_variables.py` thử từng biến một: mô hình triển khai + một biến, cùng 5 fold theo bang, so cặp
với mô hình triển khai bằng 500 lần lấy mẫu lại theo bang. Năm 2025 không được đọc.

Luật viết trước (commit `ce96a40`, trước khi có kết quả nào): mỗi biến được xếp vào một nhóm TRƯỚC khi đo, và chỉ
nhóm A (bệnh mạn tính, thói quen, nhân trắc hỏi được ở nơi làm việc) được phép thành đầu vào. Sáu đối chứng âm (ba
cột nhiễu ngẫu nhiên, hai cột sức khỏe tự đánh giá bị xáo trộn, tháng phỏng vấn) cho mức nhiễu: biến nào không hơn
đối chứng âm tốt nhất thì coi như không mang thông tin. Biến nhóm A muốn được đề nghị phải qua luật ba điều kiện như
vòng 1 và 2. Số liệu gốc: `reports/tables/round3_variable_screen.json`. Thời gian: 63 phút trên 15 nhân (1.255 lần
học).

Kiểm khung: mô hình triển khai học lại trong kịch bản này cho đúng AUC-PR 0,1662 như vòng 1. Mức nhiễu: +0,0001.

| Nhóm | Số biến | Biến tốt nhất | Chênh AUC-PR của biến tốt nhất | Trung vị | Vượt mức nhiễu |
|---|---|---|---|---|---|
| A0: đã có trong 19 đầu vào hoặc tính lại từ chúng | 28 | tuổi theo năm | +0,0001 | +0,0000 | 0 |
| **A: đầu vào hợp lệ khác** (bệnh mạn tính, thói quen, nhân trắc) | 62 | số ly rượu mỗi tuần | **+0,0017** | +0,0003 | 34 |
| B: tình trạng hiện tại, có thể là hậu quả của đột quỵ | 24 | sức khỏe tự đánh giá | +0,0113 | +0,0022 | 21 |
| M: thuốc, chăm sóc sau chẩn đoán | 19 | đang uống thuốc mỡ máu | +0,0016 | +0,0002 | 8 |
| C: hoàn cảnh kinh tế xã hội, nhân khẩu | 56 | tình trạng việc làm | +0,0096 | +0,0002 | 23 |
| D: tiếp cận, dùng dịch vụ y tế | 27 | từng xét nghiệm HIV | +0,0010 | +0,0001 | 5 |
| S: tiền sử nhạy cảm | 20 | | +0,0003 | +0,0000 | 0 |
| G: địa lý; O: hành vi khác | 8 | | +0,0002 | | 0 |
| N: đối chứng âm | 6 | tháng phỏng vấn | +0,0001 | | |

**Biến nhóm A tốt nhất** (chênh AUC-PR, khoảng tin cậy 95%, số ca tìm thêm trên 10.000 người mời):

| Biến | Câu hỏi | Chênh AUC-PR | Ca/10k |
|---|---|---|---|
| `_DRNKWK` | số ly rượu bia mỗi tuần | +0,0017 (+0,0012 đến +0,0021) | +3,4 |
| `DROCDY` | số lần uống mỗi ngày | +0,0016 (+0,0012 đến +0,0020) | +4,1 |
| `ALCDAY` | số ngày có uống trong 30 ngày | +0,0014 (+0,0010 đến +0,0019) | +4,0 |
| `_LTASTH1` | từng bị hen | +0,0014 (+0,0010 đến +0,0017) | +1,2 |
| `HAVARTH` | viêm khớp | +0,0006 (+0,0004 đến +0,0008) | +2,7 |

**Kết luận theo luật:** không biến nhóm A nào qua. Biến tốt nhất tìm thêm 4,1 ca trên 10.000 người mời; luật cần 10.

**Học được.**

- **Thông tin thêm có thật nhưng nằm ở chỗ không được dùng.** Mười biến mạnh nhất đều thuộc nhóm B (sức khỏe tự đánh
  giá, khó đi lại, khó làm việc vặt một mình, khó tập trung) hoặc nhóm C (việc làm, thu nhập). Đây đúng là các biến
  tài liệu `05` (lần 6) đã loại: nhóm B mô tả người đã bị đột quỵ, nhóm C làm mô hình xếp người theo hoàn cảnh.
- **"Không làm việc được" là hậu quả, không phải nguyên nhân.** Việc làm (+0,0096) mạnh vì người sau đột quỵ thường
  phải nghỉ việc; ở một danh sách nhân viên đang đi làm, biến này không còn phân biệt được ai.
- **Biến rượu mạnh nhất trong nhóm A, nhưng có thể vì nhân quả ngược.** Người đã bị đột quỵ thường bỏ rượu; khảo
  sát cắt ngang không tách được "uống ít nên ít đột quỵ" với "đột quỵ rồi nên uống ít". Chưa đủ cơ sở để đưa vào
  biểu mẫu dù có qua luật.
- Đối chứng âm làm đúng việc của nó: tháng phỏng vấn và cột xáo trộn cho +0,0001 trở xuống, nên mọi chênh dưới mức đó
  là nhiễu.

## 4d. Vòng 3, bước 2 (14/12/2026): so với mức đã công bố trên cùng dữ liệu

Các bài công bố về dự đoán đột quỵ trên BRFSS báo điểm cao hơn dự án này. Kịch bản `scripts/08c_published_level.py`
tách ba nguồn có thể của khoảng cách đó (thuật toán, thông tin, cách chấm) trên đúng dữ liệu phát triển của dự án.
Luật viết trước ở đầu tệp (commit `912c0c3`). Số liệu gốc: `reports/tables/round3_published_level.json`. Thời gian:
14 phút trên 15 nhân (85 lần học, 12 lần tái hiện cách làm).

**Phần A và B: đổi tập biến, giữ cách chấm của dự án** (5 fold theo bang, tỉ lệ ca thật, so cặp với mô hình triển
khai, 500 lần lấy mẫu lại theo bang). Tập nhiều biến được chạy thêm một cấu hình cây lớn hơn; bảng lấy cấu hình tốt
hơn, có lợi cho tập biến chứ không cho mô hình triển khai.

| Tập biến | Số biến | AUC-PR | Chênh (khoảng tin cậy) | ROC-AUC | Ca/10k | O/E |
|---|---|---|---|---|---|---|
| **19 đầu vào (mô hình triển khai)** | 19 | 0,1662 | | 0,8103 | | 0,992 |
| 19 + nhóm D (dùng dịch vụ y tế) | 46 | 0,1689 | +0,0027 (+0,0019 đến +0,0036) | 0,8139 | +5,7 | 0,993 |
| 19 + nhóm M (thuốc, chăm sóc sau chẩn đoán) | 38 | 0,1700 | +0,0038 (+0,0030 đến +0,0046) | 0,8173 | +15,3 | 0,993 |
| **19 + nhóm A (đầu vào hợp lệ khác)** | 81 | **0,1747** | **+0,0086 (+0,0075 đến +0,0097)** | 0,8178 | **+13,6** | 0,994 |
| Bộ 16 biến "Key Indicators" (Kaggle, BRFSS 2020) | 16 | 0,1763 | +0,0101 (+0,0080 đến +0,0123) | 0,8224 | +26,0 | 0,998 |
| Bộ 21 biến "Health Indicators" (Kaggle, BRFSS 2015) | 21 | 0,1782 | +0,0121 (+0,0099 đến +0,0146) | 0,8283 | +37,0 | 0,999 |
| 19 + sức khỏe tự đánh giá + khó đi lại | 21 | 0,1826 | +0,0165 (+0,0149 đến +0,0181) | 0,8273 | +34,3 | 0,993 |
| 19 + nhóm C (kinh tế xã hội, nhân khẩu) | 75 | 0,1847 | +0,0185 (+0,0162 đến +0,0209) | 0,8255 | +28,2 | 0,997 |
| 19 + nhóm B (tình trạng hiện tại) | 43 | 0,1934 | +0,0273 (+0,0249 đến +0,0296) | 0,8329 | +43,3 | 0,992 |
| **19 + mọi biến của bảng hỏi (mốc trên)** | 263 | **0,2104** | +0,0442 (+0,0417 đến +0,0470) | **0,8456** | +65,9 | 1,002 |

**Phần C: giữ bộ 21 biến Kaggle 2015, đổi cách chia và cách lấy mẫu lại** (mẫu ngẫu nhiên 300.000 hồ sơ, cùng
thuật toán, cùng tham số; mã "không biết, từ chối" đổi thành ô trống rồi điền trung vị như các bộ đã công bố).
Độ chính xác, độ nhạy và F1 tính ở ngưỡng 0,5 như phần lớn các bài.

| Cách làm | Rừng ngẫu nhiên: ROC-AUC | Độ chính xác | F1 | LightGBM: ROC-AUC | Độ chính xác | F1 | Tỉ lệ ca khi chấm |
|---|---|---|---|---|---|---|---|
| Chia theo bang, tỉ lệ ca thật (cách của dự án) | 0,784 | 95,5% | 0,018 | 0,824 | 95,5% | 0,001 | 4,5% |
| Chia ngẫu nhiên 80/20, tỉ lệ ca thật | 0,782 | 95,9% | 0,008 | 0,828 | 96,0% | 0,000 | 4,0% |
| SMOTE chỉ trên phần học, chấm ở tỉ lệ thật (đúng) | 0,785 | 95,8% | 0,011 | 0,824 | 96,0% | 0,002 | 4,0% |
| **SAI:** giảm mẫu về 1:1 cả bộ rồi mới chia | 0,802 | 73,3% | 0,746 | 0,820 | 74,9% | 0,757 | 50% |
| **SAI:** nhân bản ca dương cả bộ rồi mới chia | **1,000** | **99,6%** | **0,996** | 0,840 | 76,5% | 0,775 | 50% |
| **SAI:** SMOTE cả bộ rồi mới chia | **0,993** | **97,8%** | **0,978** | **0,993** | **97,8%** | **0,977** | 50% |

**Học được.**

- **Các con số "độ chính xác 95 đến 99%" hay gặp trong bài đăng đến từ cách chấm, không từ mô hình.** Cùng dữ liệu,
  cùng 21 biến, cùng thuật toán: chấm đúng thì ROC-AUC 0,78 đến 0,83; tạo ca tổng hợp (SMOTE) hoặc nhân bản ca
  dương trên cả bộ rồi mới chia thì ROC-AUC lên 0,993 đến 1,000. Bản sao hoặc ca tổng hợp của một người nằm ở cả
  phần học lẫn phần chấm, nên mô hình chỉ cần nhớ. Rừng ngẫu nhiên (thuật toán hay gặp nhất trong các bài đó) nhớ
  giỏi hơn LightGBM nên con số giả của nó cao hơn.
- **Độ chính xác 95 đến 96% ở tỉ lệ ca thật không nói gì.** Mô hình đoán "không ai đột quỵ" cũng đạt 95,5%. Ở ngưỡng
  0,5, mọi mô hình chấm đúng cách gần như không gắn cờ ai (F1 0,000 đến 0,018). Đây là lý do dự án báo AUC-PR và số
  ca tìm được khi mời một phần danh sách, không báo độ chính xác.
- **Chấm trên bộ cân bằng 1:1 làm F1 và độ chính xác đổi nghĩa** (F1 0,75 thay vì 0,02) dù ROC-AUC gần như không đổi
  (0,80 đến 0,82). Con số F1 của bài chấm trên bộ cân bằng không so được với con số ở tỉ lệ thật.
- **Trên cùng cách chấm, bộ 21 biến đã công bố hơn 19 đầu vào của dự án +0,0121 AUC-PR**, gần như toàn bộ nhờ sức
  khỏe tự đánh giá, khó đi lại và thu nhập (dòng "19 + sức khỏe tự đánh giá + khó đi lại" đã cho +0,0165). Đây là
  các biến dự án loại có chủ đích (tài liệu `05`, lần 6).
- **Mốc trên của BRFSS khi chấm đúng là ROC-AUC 0,846, AUC-PR 0,210**, dùng 263 biến kể cả mọi biến là hậu quả của
  đột quỵ. Không mô hình nào chấm đúng cách trên dữ liệu này có thể vượt xa mức đó, vì thứ còn thiếu là thông tin
  (số đo thật, theo dõi theo thời gian), không phải thuật toán.
- **Lần đầu có một tập biến hợp lệ qua luật ba điều kiện:** 19 + 62 biến nhóm A cho +0,0086 AUC-PR và 13,6 ca trên
  10.000 người mời. 62 biến không phải biểu mẫu dùng được, và nhiều biến chỉ được hỏi một hai năm nên chỗ trống của
  chúng mang thông tin "năm phỏng vấn". Vòng 4 (mục 4f) hỏi vài nhóm câu hỏi nào giữ được phần tăng này.

## 4e. Vòng 3, bước 3 (14/12/2026): chưng cất ở chỗ dữ liệu ít

Việc 4 của mục 6 và quy tắc 4 nói chưng cất chỉ đáng thử lại khi dữ liệu ít. Kịch bản
`scripts/07c_distill_round3.py` mô phỏng một nơi triển khai có 2.000, 10.000 hoặc 50.000 hồ sơ có nhãn của riêng
mình: với mỗi fold theo bang, lấy mẫu từ các bang của fold đó để học, chấm trên phần còn lại của các bang ấy (khoảng
200.000 hồ sơ); thầy là mô hình học trên 4 fold kia, không bao giờ thấy các bang này. 5 fold, 3 hạt giống: 15 lần
cho mỗi ô. Luật và dự đoán viết trước (commit `c2bb9a1`). Số liệu gốc: `reports/tables/distill_round3.json`. Thời
gian: 1,5 phút.

Bản đầu của kịch bản này vi phạm quy tắc 4 và 12 (thầy dùng biến hậu quả, chưng cất trên toàn bộ dữ liệu) và đã được
sửa trước khi chạy lần nào (commit `8c30ab9` rồi `c2bb9a1`); lỗi này thành quy tắc 18.

| Cách làm | AUC-PR với 2.000 hồ sơ | với 10.000 | với 50.000 |
|---|---|---|---|
| **Dùng thẳng mô hình toàn quốc (thầy 19 đầu vào)** | **0,1671** | **0,1671** | **0,1671** |
| Học riêng, nhãn thật | 0,0940 | 0,1370 | 0,1582 |
| Học riêng, 50% điểm thầy 19 + 50% nhãn thật | 0,1080 | 0,1553 | 0,1643 |
| Học riêng, 100% điểm thầy 19 | 0,1167 | 0,1627 | 0,1649 |
| Học riêng, 100% điểm thầy có thêm nhóm A | 0,1164 | 0,1625 | 0,1648 |

**Kết luận theo luật:** chưng cất có lợi ở cả ba cỡ (trò nhãn mềm hơn trò nhãn thật cùng cỡ ở 15 trên 15 lần; +0,022
AUC-PR ở 2.000 hồ sơ, +0,026 ở 10.000, +0,007 ở 50.000). Thầy có thêm nhóm A không dạy tốt hơn thầy 19 đầu vào ở cỡ
nào. Đúng với dự đoán ghi trước.

**Học được.**

- **Nơi triển khai có ít dữ liệu nên dùng thẳng mô hình toàn quốc.** Ngay cả trò tốt nhất với 50.000 hồ sơ riêng
  vẫn kém mô hình toàn quốc −0,0022 AUC-PR. Điều này chỉ đúng khi nơi triển khai giống phần còn lại của dữ liệu học
  (ở đây là các bang khác của Hoa Kỳ); với người Việt Nam thì chưa biết.
- **Nếu buộc phải học riêng (ví dụ quần thể khác), học theo điểm của mô hình toàn quốc, không học nhãn 0/1.** Với
  2.000 hồ sơ (khoảng 80 ca), nhãn thật cho AUC-PR 0,094; nhãn mềm của thầy cho 0,117. Đây là chỗ lý thuyết hứa và
  dữ liệu xác nhận: nhãn ít, nhiễu lớn, nhãn mềm giảm phương sai.
- **Nhãn mềm hoàn toàn tốt hơn trộn nửa-nửa ở dữ liệu ít**, ngược với vòng 1 trên dữ liệu lớn (quy tắc 6). Tỉ lệ
  trộn tốt nhất phụ thuộc cỡ dữ liệu: càng ít dữ liệu, càng nên tin thầy.
- **Thầy biết nhiều hơn không dạy tốt hơn khi trò không có biến đó**, kể cả khi dữ liệu ít. Thầy 19 + nhóm A hơn
  thầy 19 đầu vào +0,0086 khi dùng thẳng, nhưng trò của hai thầy ngang nhau (0,1164 so với 0,1167). Quy tắc 4 nay
  có thêm bằng chứng ở dữ liệu ít.

## 4f. Vòng 4 (14/12/2026): vài câu hỏi hợp lệ thêm vào biểu mẫu

Mục 4d tìm ra tập biến hợp lệ đầu tiên qua luật, nhưng đó là 62 biến, có biến chỉ được hỏi một hai năm. Kịch bản
`scripts/08d_compact_inputs.py` hỏi: vài nhóm câu hỏi nào giữ được phần tăng đó? Luật viết trước (commit `10c687b`):

- chỉ giữ biến được hỏi đủ ba năm 2019, 2021, 2023 (độ phủ năm thấp nhất ít nhất bằng nửa năm cao nhất); bị loại:
  hoạt động thể lực chi tiết, ăn uống, thuốc lá điện tử, viêm gan, COVID (40 biến);
- 24 biến còn lại gom thành 8 nhóm câu hỏi như biểu mẫu sẽ hỏi; nhánh "chẩn đoán" (6 nhóm) bỏ rượu và thuốc lá chi
  tiết vì đó là hành vi có thể đổi sau đột quỵ;
- chọn nhóm LỒNG trong kiểm định chéo: với mỗi fold ngoài, chỉ 4 fold kia được dùng để xếp hạng nhóm câu hỏi (theo
  độ lợi của LightGBM), rồi mô hình của K nhóm đầu chấm fold ngoài. 8 ứng viên, luật ba điều kiện như mọi vòng.

Số liệu gốc: `reports/tables/round4_compact_inputs.json`. Thời gian: 2,5 phút.

| Ứng viên | Nhóm câu hỏi (giống nhau ở 5/5 fold) | Số đầu vào | Chênh AUC-PR | Ca/10k (khoảng tin cậy) | O/E |
|---|---|---|---|---|---|
| Chẩn đoán, K = 1 | viêm khớp | 21 | +0,0005 (+0,0002 đến +0,0008) | +3,5 (+1,5 đến +5,4) | 0,993 |
| Chẩn đoán, K = 2 | + tuổi phát hiện đái tháo đường | 22 | +0,0012 (+0,0007 đến +0,0018) | +2,6 (+0,8 đến +4,4) | 0,993 |
| Chẩn đoán, K = 3 | + chiều cao, cân nặng | 24 | +0,0017 (+0,0011 đến +0,0025) | +3,3 (+1,2 đến +5,5) | 0,994 |
| Chẩn đoán, đủ 6 nhóm | + hen, ung thư, có thai | 32 | +0,0038 (+0,0031 đến +0,0046) | +5,4 (+3,0 đến +7,6) | 0,993 |
| Tất cả, K = 2 | viêm khớp, rượu | 29 | +0,0020 (+0,0016 đến +0,0025) | +6,9 (+4,7 đến +9,1) | 0,993 |
| Tất cả, K = 3 | + tuổi phát hiện đái tháo đường | 30 | +0,0030 (+0,0023 đến +0,0036) | +6,8 (+4,6 đến +9,1) | 0,991 |
| **Tất cả, đủ 8 nhóm** | mọi nhóm trên + rượu, thuốc lá chi tiết | 43 | **+0,0056 (+0,0047 đến +0,0063)** | **+9,9 (+7,7 đến +12,4)** | 0,993 |

**Kết luận theo luật:** không ứng viên nào qua. Ứng viên tốt nhất (đủ 8 nhóm, 24 câu trả lời thêm) tìm thêm 9,9 ca
trên 10.000 người mời, dưới mức 10, và khoảng tin cậy của nó chứa giá trị dưới 10. Không đề nghị thêm câu hỏi nào vào
biểu mẫu. Mô hình triển khai giữ nguyên, năm 2025 không bị đụng tới.

**Học được.**

- **Khoảng một phần ba mức tăng của "19 + nhóm A" là của câu hỏi hỏi luân phiên.** Bỏ chúng đi, mức tăng từ +0,0086
  còn +0,0056, số ca từ 13,6 còn 9,9. Chỗ trống của câu hỏi luân phiên cho mô hình biết năm phỏng vấn; ở nơi triển
  khai không có chỗ trống đó (quy tắc 22).
- **Thủ tục chọn rất ổn định** (cùng nhóm ở 5/5 fold, mọi K): viêm khớp đứng đầu, rồi rượu, rồi tuổi phát hiện đái
  tháo đường. Nhưng mỗi nhóm chỉ thêm vài phần nghìn AUC-PR; không có câu hỏi "đáng giá" nào bị bỏ sót.
- **Gần mức 10 ca chỉ khi gộp mọi thứ, kể cả hành vi có thể là hậu quả.** Nhánh chỉ chẩn đoán dừng ở 5,4 ca. Để đổi
  biểu mẫu thêm 24 câu trả lời mà tìm thêm khoảng 1 ca trên 1.000 người mời là không đáng, theo đúng mức mà luật đặt
  ra từ trước.

## 5. Quy tắc: không được làm

Mỗi quy tắc có bằng chứng của nó. Thêm quy tắc mới khi một vòng sau phát hiện thêm cách làm sai; không xoá quy tắc
cũ, chỉ ghi thêm điều kiện nếu nó hết đúng.

| # | Không được | Vì sao (bằng chứng) | Làm thế này |
|---|---|---|---|
| 1 | Dùng dự đoán ngoài fold thường của thầy làm nhãn mềm rồi chấm trò trên chính các fold đó | Điểm kiểm định chéo tăng giả +0,0025 với khoảng tin cậy không chứa 0 (vòng 1). Thầy của fold `j` đã học nhãn của fold `k` | Nhãn lồng: hồ sơ ở fold `j` nhận điểm của thầy không học cả `k` lẫn `j` (`teacher_pair` trong kịch bản) |
| 2 | Cho thầy chấm lại dữ liệu nó đã học để làm nhãn mềm | Trò kém đi −0,0007, khoảng tin cậy không chứa 0 (vòng 1); Tanna và cs. 2026 báo cùng hiện tượng | Nhãn mềm luôn là dự đoán ngoài mẫu của thầy |
| 3 | Bắt đầu chưng cất khi chưa đo thầy hơn trò bao nhiêu trên cùng fold | Thầy ghép ba cây hơn trò −0,0000; cả vòng không có gì để chuyển | Đo thầy trước. Thầy không hơn trò rõ ràng (khoảng tin cậy không chứa 0) thì dừng, không huấn luyện trò |
| 4 | Kỳ vọng thầy có biến đặc quyền dạy được trò khi dữ liệu đã lớn | Thầy +0,0119, trò −0,0001 (vòng 1). Thông tin nằm ở biến trò không có. Thêm ở vòng 3 (mục 4e): kể cả khi dữ liệu ít, trò của thầy 19 + nhóm A ngang trò của thầy 19 đầu vào (0,1164 so với 0,1167 với 2.000 hồ sơ) | Chỉ thử lại khi dữ liệu ít, và khi đó so với trò của thầy không đặc quyền; cái giúp ở dữ liệu ít là nhãn mềm, không phải biến đặc quyền |
| 5 | Khớp logit của thầy bằng sai số bình phương cho bài toán tỉ lệ dương thấp | −0,0022 (vòng 1) | Entropy chéo trên xác suất (`objective="cross_entropy"` của LightGBM) |
| 6 | Dùng nhãn mềm hoàn toàn, bỏ nhãn thật, khi dữ liệu lớn | −0,0006 so với +0,0002 khi trộn nửa-nửa (vòng 1, 1,25 triệu hồ sơ). Điều kiện thêm ở vòng 3: với 2.000 đến 50.000 hồ sơ thì ngược lại, nhãn mềm hoàn toàn hơn trộn nửa-nửa (mục 4e) | Trộn nhãn mềm với nhãn thật khi dữ liệu lớn; khi dữ liệu ít, thử cả nhãn mềm hoàn toàn. Tỉ lệ trộn là núm phải ghi trước khi chạy |
| 7 | Chọn mô hình theo AUC-PR đơn thuần, hoặc chỉ theo "khoảng tin cậy không chứa 0" | Với hơn 1 triệu hồ sơ, chênh 0,0009 cũng có ý nghĩa thống kê mà không đổi gì cho người được mời (lần 13, tài liệu `05`) | Luật ba điều ở mục 3: khoảng tin cậy, mức tối thiểu 10 ca trên 10.000 người mời, O/E |
| 8 | Sửa luật, thêm biến thể hay đổi ngưỡng sau khi đã thấy kết quả | Lỗi của lần 4 và lần 13 trong tài liệu `05` | Luật và danh sách biến thể viết ở đầu kịch bản trước khi chạy. Ý mới thì thành vòng mới, có luật riêng |
| 9 | Đem trò ra chấm năm 2025 khi nó chưa qua luật trên dữ liệu phát triển | Mỗi lần chấm 2025 là một lần rút thăm; thử đủ nhiều sẽ có ứng viên thắng nhờ may (tài liệu `05`) | 2025 chỉ được chấm một lần, cho ứng viên đã qua luật, sau khi người dùng đồng ý |
| 10 | Chạy vòng chưng cất mà không có đối chứng "kiểm tra khung" và đối chứng âm | Kiểm tra khung cho đúng +0,0000 nên mới tin được các chênh lệch cỡ 0,0005; đối chứng âm là thứ bắt được quy tắc 1 | Giữ ba dòng `harness_hard_labels`, `WRONG_insample_labels`, `WRONG_leaky_oof_labels` trong mọi vòng |
| 11 | Đổi tham số, ràng buộc hay đầu vào của trò trong cùng lúc đổi nhãn học | Không tách được phần nào do chưng cất | Mỗi biến thể chỉ khác đối chứng đúng một thứ |
| 12 | Chưng cất từ thầy dùng biến là hậu quả của đột quỵ (sức khỏe tự đánh giá, khó đi lại, thuốc) | Các biến này bị loại vì làm mô hình vô dụng khi sàng lọc người chưa bệnh (lần 6, tài liệu `05`); nhãn mềm sẽ kéo trò về phía dự đoán người đã bệnh | Biến đặc quyền chỉ được là biến đo trước khi bệnh xảy ra |
| 13 | Loại một thầy vì đứng riêng nó kém hơn trò | FT-Transformer −0,0016, MLP −0,0033 khi đứng riêng, nhưng ghép với cây thì +0,0006 và là thầy đầu tiên qua cổng (vòng 2) | Đo cả mô hình ghép. Cái cần là thầy sai khác kiểu với trò, không cần từng thầy giỏi hơn trò |
| 14 | Kết luận "chưng cất vô ích" khi mới thử trò cùng sức chứa với đối chứng | Trò 16 lá: +0,0001; trò 32 lá cùng nhãn mềm: +0,0009 (vòng 2) | Khi đã có thầy hơn trò, thử thêm trò rộng hơn, luôn kèm đối chứng "cùng tham số rộng, nhãn 0/1" (quy tắc 11) |
| 15 | Tính toàn bộ mức tăng của trò rộng cho chưng cất | Riêng tham số rộng đã cho +0,0004 trong +0,0009 (vòng 2) | Báo phần của chưng cất bằng phép so cặp trò rộng nhãn mềm với trò rộng nhãn 0/1, có khoảng tin cậy riêng: +0,0005 (−0,0001 đến +0,0013) ở vòng 2 |
| 16 | Đổi mô hình triển khai vì một biến thể "có ý nghĩa thống kê" | Trò tốt nhất vòng 2: +0,0009 (+0,0004 đến +0,0014) nhưng chỉ 1,4 ca trên 10.000 người mời, dưới mức 10 của luật | Giữ điều kiện về số ca tìm thêm; không nới mức này sau khi thấy kết quả (quy tắc 8) |
| 17 | Dạy trò bằng thầy học sâu mà quên chi phí nhãn lồng | Nhãn lồng cần 10 lần học cho mỗi thầy; trên GPU của Mac, FT-Transformer mất khoảng 4 phút mỗi lần học ở bước đo thầy và 2,5 phút mỗi lần học lồng; bước đo thầy (5 lần học) mất 20 phút, cả vòng 2 mất 50 phút (theo nhật ký chạy) | Chạy bước đo thầy trước; chỉ làm nhãn lồng khi thầy đã qua cổng |
| 18 | Viết luật cho vòng mới mà chưa đối chiếu bảng quy tắc này | Bản đầu của `07c` (commit `8c30ab9`) cho thầy dùng biến hậu quả (trái quy tắc 12) và chưng cất trên toàn bộ dữ liệu (trái quy tắc 4); bắt được trước khi chạy và sửa ở `c2bb9a1` | Trước khi viết luật vòng mới, đọc bảng này; ghi trong đầu kịch bản các quy tắc liên quan và nhóm (A, B, C...) của mọi biến đặc quyền |
| 19 | Kết luận một thành phần "có tác dụng" từ hiệu của hai phép so riêng với đối chứng | Vòng 2 viết "chưng cất có chạy, +0,0005" từ hiệu hai phép so; phép so cặp đúng cho khoảng tin cậy −0,0001 đến +0,0013 (agent soát lỗi phát hiện) | Muốn nói A hơn B thì so cặp A với B, có khoảng tin cậy riêng |
| 20 | So mô hình với con số của bài đăng khi chưa biết bài đó chấm thế nào | Trên dữ liệu này, SMOTE hoặc nhân bản ca dương trước khi chia cho ROC-AUC 0,993 đến 1,000 và độ chính xác 97,8 đến 99,6% với cùng mô hình mà cách chấm đúng cho 0,78 đến 0,83 (mục 4d) | Chỉ so với bài chấm trên phần tách ra trước mọi bước lấy mẫu lại, ở tỉ lệ ca thật; tái hiện cách chấm của bài trên dữ liệu của mình trước khi kết luận (mục 8) |
| 21 | Báo độ chính xác hay F1 ở ngưỡng 0,5 cho bài toán 4% ca | Mô hình đoán "không ai" đạt 95,5%; mọi mô hình chấm đúng có F1 0,000 đến 0,018 ở ngưỡng 0,5 (mục 4d) | Báo AUC-PR, ROC-AUC, số ca tìm được khi mời một phần danh sách, O/E |
| 22 | Chấm trên bộ đã cân bằng 1:1 rồi so với con số ở tỉ lệ thật | Cùng mô hình: F1 0,746 trên bộ cân bằng, 0,018 ở tỉ lệ thật (mục 4d) | Luôn chấm ở tỉ lệ ca thật; ghi rõ tỉ lệ ca của phần chấm cạnh mọi con số |
| 23 | Dùng câu hỏi hỏi luân phiên (chỉ có ở một hai năm học) làm đầu vào | Chỗ trống của chúng cho mô hình biết năm phỏng vấn: bỏ chúng đi, mức tăng của nhóm A từ +0,0086 còn +0,0056 (mục 4f) | Chỉ dùng câu hỏi có ở mọi năm học, với độ phủ tương đương giữa các năm |
| 24 | Chọn tập con biến sau khi đã thấy kết quả rồi chấm trên cùng các fold | Chọn tay sẽ lạc quan vì đã thấy kết quả sàng từng biến (mục 4f) | Chọn lồng: trong mỗi fold ngoài, chỉ dữ liệu của các fold còn lại được dùng để chọn; báo độ ổn định của tập được chọn |
| 25 | Đưa hành vi hiện tại (rượu, thuốc lá hiện tại, vận động) vào đầu vào mà không xét nhân quả ngược | Rượu là nhóm A mạnh nhất (mục 4c) nhưng người sau đột quỵ thường bỏ rượu; khảo sát cắt ngang không tách được hai chiều | Tách nhánh "chỉ chẩn đoán" khỏi nhánh có hành vi, ưu tiên nhánh chẩn đoán khi cả hai qua luật |
| 26 | Chạy nền kịch bản cần LightGBM bằng `nohup` trên macOS | Lần chạy đầu của `08d` hỏng: `nohup` là chương trình hệ thống nên macOS xoá `DYLD_LIBRARY_PATH`, LightGBM không nạp được `libomp` | Chạy nền trực tiếp từ vỏ lệnh đã đặt `DYLD_LIBRARY_PATH` (mục 7), không qua `nohup` |

## 6. Việc cho vòng sau

Theo thứ tự đáng làm. Mỗi việc phải qua quy tắc 3 trước (đo thầy trước khi dạy).

1. ~~Thầy khác họ: FT-Transformer.~~ **Đã làm ở vòng 2.** Thầy ghép 5 hơn +0,0006; xem mục 4b.
2. ~~Trò rộng hơn.~~ **Đã làm ở vòng 2.** Trò rộng gấp đôi với nhãn mềm: +0,0009, không qua điều kiện số ca.
3. **Tăng cường dữ liệu kiểu MUNGE/SPUNGE** (Fakoor và cs. 2020): sinh hồ sơ giả gần hồ sơ thật, thầy chấm, trò học
   thêm. Chỉ có nghĩa khi đã có thầy hơn trò; với thầy hiện tại thì không.
4. ~~Chưng cất ở chỗ dữ liệu ít.~~ **Đã làm ở vòng 3 (mục 4e).** Nhãn mềm hơn nhãn 0/1 ở cả 15/15 lần so, nhưng
   dùng thẳng mô hình toàn quốc còn tốt hơn mọi trò. Chỉ đáng làm khi nơi triển khai khác hẳn cả nước và có nhãn riêng.
6. ~~Thêm câu hỏi hợp lệ vào biểu mẫu.~~ **Đã làm ở vòng 3-4 (mục 4c, 4f).** Không câu hỏi hay nhóm câu hỏi hợp lệ
   nào qua luật; gộp cả 8 nhóm (24 câu trả lời thêm) được +9,9 ca trên 10.000 người mời.

5. **Không nên làm tiếp trên cùng 19 đầu vào:** thêm thầy cùng dữ liệu, trò rộng hơn nữa, hay tinh chỉnh tỉ lệ trộn.
   Trần đã đo được là khoảng +0,001 AUC-PR, tức 1 đến 2 ca trên 10.000 người mời. Mô hình đã ngang mức đáng tin cao
   nhất đã công bố cho cùng cỡ đầu vào (mục 8).
7. **Còn hai hướng hợp lệ, cả hai cần người dùng quyết định:** (a) thêm thu nhập và học vấn (nhóm C hẹp, không có
   việc làm hay chủng tộc): cần xét công bằng và quyền riêng tư trước, vì là câu hỏi nhạy cảm ở nơi làm việc; (b) đo
   riêng nhóm người đang đi làm, đúng nhóm mà công cụ phục vụ (tài liệu tra cứu ở mục 8 cho thấy tỉ lệ ca và độ phân
   biệt ở nhóm này có thể khác hẳn con số chung).

Điều kiện để mô hình tốt lên thật vẫn là các điều ở cuối tài liệu `05`: số đo thật thay cho tự khai, nhãn theo dõi
theo thời gian. Chưng cất không thay được thông tin còn thiếu trong 19 đầu vào.

## 7. Cách chạy lại

    STROKE_ADVISOR_JOBS=7 python scripts/07_distill.py
    STROKE_ADVISOR_JOBS=7 python scripts/07b_distill_round2.py   # vòng 2, cần chạy vòng 1 trước

Vòng 1 mất khoảng 10 phút, vòng 2 khoảng 50 phút trên máy Mac 15 nhân; phần đã xong đọc lại từ `_tmp/distill/`. Xoá thư mục đó khi đổi dữ liệu,
fold hoặc tham số của mô hình triển khai, vì bộ lưu đệm không tự nhận biết thay đổi.

Vòng 3 và 4 (cần tệp SAS gốc của BRFSS 2019, 2021, 2023 trong `../_ext/`, như bước 01b):

    python scripts/08_wide_data.py                                     # bộ rộng: mọi biến số, vài phút
    STROKE_ADVISOR_WORKERS=15 python scripts/08b_screen_variables.py   # sàng từng biến, khoảng 63 phút
    STROKE_ADVISOR_POOL=5 STROKE_ADVISOR_THREADS=3 python scripts/08c_published_level.py   # khoảng 14 phút
    python scripts/07c_distill_round3.py                               # chưng cất dữ liệu ít, cần 08c, khoảng 2 phút
    python scripts/08d_compact_inputs.py                               # vòng 4, khoảng 2,5 phút

Phần đã xong được lưu đệm ở `../_tmp/round3/`, cũng không tự nhận biết thay đổi. Trên macOS, chạy nền trực tiếp từ
vỏ lệnh đã đặt `DYLD_LIBRARY_PATH`, không qua `nohup` (quy tắc 26).

## 8. Mức đã công bố và vị trí của dự án (tra ngày 14/12/2026)

Người dùng yêu cầu cải tiến cho tới mức cao nhất đã được công bố. Mục này ghi mức đó là gì, nguồn ở đâu, và dự án
đang đứng đâu, so trên cùng một kiểu thước đo. Nguồn do agent tra tài liệu mở và đọc; độ tin cậy là đánh giá của
agent đó. Một agent thứ hai mở lại từng nguồn ở hai bảng đầu và xác nhận số liệu; các nguồn về phương pháp ở cuối
mục được kiểm lại qua tóm tắt trên Europe PMC hoặc toàn văn ngày 14/12/2026. Dự án không tự chạy lại mô hình của bài
khác.

**Dự đoán tiền sử đột quỵ tự khai trên BRFSS, chấm ở tỉ lệ ca thật, không biến hậu quả, không lấy mẫu lại phần chấm.**

| Nguồn | Dữ liệu, cách chấm | Đầu vào | ROC-AUC | AUC-PR | Độ tin cậy |
|---|---|---|---|---|---|
| [Suri và Rani, kho mã của một chương sách (chưa xuất bản)](https://github.com/divyaa30/explainable-stroke-brfss) | BRFSS 2023, chia ngẫu nhiên 70/15/15 | 51 biến, đã bỏ 10 biến hậu quả; vẫn có thu nhập, học vấn, bảo hiểm | **0,817** (0,810 đến 0,825) | **0,183** (0,171 đến 0,197) | trung bình: cách làm đúng, chưa qua bình duyệt |
| cùng nguồn | như trên | 18 biến chọn lọc | 0,812 | 0,175 | trung bình |
| [Ding và cs. 2025, Frontiers in Physiology](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2025.1528910/full) | BRFSS 2020-2021 và NHANES, chia ngẫu nhiên 80/20 | 6 biến | 0,794 (0,787 đến 0,802) | không báo | trung bình; con số đã bình duyệt cao nhất tìm được; bài không nói rõ tỉ lệ ca của phần chấm và mô hình học trên bộ nào |

**Con số cao hơn đã thấy, và vì sao không lấy làm đích:**

| Nguồn | Con số | Vì sao không so được |
|---|---|---|
| [Wanyonyi và cs., bản thảo Research Square](https://doi.org/10.21203/rs.3.rs-8864270/v1) | ROC-AUC 0,994, AUC-PR 0,996 | Chấm trên bộ đã cân bằng bằng SMOTE (bảng số chỉ khớp với phần chấm 50:50), dùng biến hậu quả, tóm tắt và thân bài lệch nhau |
| Suri và Rani, bộ biến A | ROC-AUC 0,834, AUC-PR 0,200 | Có 10 biến hậu quả (sức khỏe tự đánh giá, khó đi lại, không làm việc được) |
| [Aboonq và Alqahtani 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11305345), [Afzal và cs. 2023](https://www.frontiersin.org/articles/10.3389/fpubh.2023.1309490/full) | độ chính xác và "AUC" 0,715 đến 0,725 | Chấm trên bộ cân bằng; AUC bằng đúng độ chính xác, tức tính từ nhãn chứ không từ điểm |
| Các bài dùng bộ Kaggle 5.110 hồ sơ | độ chính xác 97 đến 99,99%, AUC tới 1,00 | Không phải BRFSS; bộ dữ liệu không rõ nguồn gốc, đã có bài bị rút ([kiểm toán trên BMC Medicine](https://pmc.ncbi.nlm.nih.gov/articles/PMC13352761/)); con số cao đến từ lấy mẫu lại trước khi chia |

Cơ chế của các con số giả đã được chứng minh độc lập với đột quỵ: trên 10.000 điểm ngẫu nhiên hoàn toàn, SMOTE trước
khi chia cho AUC 0,95, trong khi không SMOTE cho 0,49 và SMOTE sau khi chia cho 0,48
([Vandewiele và cs. 2021, Artificial Intelligence in Medicine](https://arxiv.org/abs/2001.06296)); kiểm định chéo làm
sai trên dữ liệu đã lấy mẫu lại đánh giá quá cao, nhất là khi lấy mẫu thêm ca dương
([Blagus và Lusa 2015, BMC Bioinformatics](https://pmc.ncbi.nlm.nih.gov/articles/PMC4634915)); rò rỉ dữ liệu đã làm
sai kết luận của 294 bài ở 17 lĩnh vực ([Kapoor và Narayanan 2023, Patterns](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/));
và chỉnh mất cân bằng (giảm mẫu, nhân bản, SMOTE) không làm tăng ROC-AUC mà làm mô hình ước tính nguy cơ quá cao
([van den Goorbergh và cs. 2022, JAMIA](https://pmc.ncbi.nlm.nih.gov/articles/PMC9382395)). Mục 4d tái hiện đúng cơ
chế đó trên dữ liệu của dự án. Bộ Kaggle 5.110 hồ sơ không có nguồn gốc kiểm chứng được (0/9 mục nguồn gốc của
TRIPOD+AI) và đã được dùng trong 104 bài ([Gibson và cs. 2026, BMC Medicine](https://pmc.ncbi.nlm.nih.gov/articles/PMC13352761/)).

**Dự án đứng ở đâu.**

| So sánh | Dự án | Mức đã công bố đáng tin cao nhất |
|---|---|---|
| Cùng số đầu vào (18-19 biến, khác nội dung: 18 biến của nguồn có bảo hiểm, thu nhập, viêm khớp; 5 trong 19 biến của dự án là số đo môi trường) | 0,810 ROC-AUC, 0,166 AUC-PR (kiểm định chéo theo bang); 0,802 và 0,169 trên năm 2025, năm không dùng để học | 0,812 và 0,175, chia ngẫu nhiên cùng năm |
| Thêm các biến hợp lệ khác (bệnh mạn, thói quen, nhân trắc) | 19 + nhóm A: 0,818 và 0,175 | 51 biến (có cả thu nhập, học vấn, bảo hiểm): 0,817 và 0,183 |
| Thêm biến kinh tế xã hội | 19 + nhóm C: 0,826 và 0,185, nhưng nhóm này có việc làm, phần lớn là hậu quả của đột quỵ | |
| Bộ 21 biến Kaggle 2015 mà nhiều bài dùng (có biến hậu quả) | 0,828 và 0,178 | |
| Mọi biến của bảng hỏi (mốc trên) | 0,846 và 0,210 | 61 biến có biến hậu quả: 0,834 và 0,200 |

- **Với 19 đầu vào hiện có, dự án ngang mức đã công bố** (chênh 0,002 ROC-AUC, nằm trong khoảng tin cậy của nguồn),
  với cách chấm khó hơn: năm ngoài, chia theo bang. Không tìm thấy bài BRFSS đột quỵ nào chấm trên năm ngoài hay chia
  theo bang. Đây là so sánh gần đúng: số biến bằng nhau nhưng nội dung khác, và nguồn dùng một năm, dự án dùng ba.
- **Khi thêm lượng thông tin cỡ tương tự, dự án cho cùng mức:** 19 + nhóm A được ROC-AUC 0,818 so với 0,817 của
  nguồn; AUC-PR thấp hơn 0,008, và bộ của nguồn còn có thu nhập, học vấn, bảo hiểm mà nhóm A không có. Không bộ nào
  của dự án khớp đúng bộ 51 biến, nên đây là so sánh gần đúng. Thuật toán không giải thích được khoảng cách còn lại:
  dự án đã dùng LightGBM, đúng thuật toán tốt nhất của nguồn, và trong nguồn các họ mô hình cây chỉ lệch nhau 0,003
  (rừng ngẫu nhiên 0,814, LightGBM 0,817; hồi quy logistic 0,812).
- **Việc làm là ví dụ rõ của biến hậu quả.** Trên dữ liệu phát triển của dự án, ở tuổi 25-54, tỉ lệ đột quỵ là 0,87%
  ở người làm thuê và 10,05% ở người không làm việc được (gấp 11,6 lần), khớp với kết quả trên BRFSS 2018-2019 của
  [Silver và cs. 2022, American Journal of Industrial Medicine](https://pmc.ncbi.nlm.nih.gov/articles/PMC8678322).
  Mô hình có biến này học được "đã đột quỵ nên nghỉ việc", thứ không có ở người mà chương trình sàng lọc muốn tìm.
- **Muốn vượt 0,817 bằng 19 đầu vào hiện có thì không còn cách hợp lệ nào đã biết.** Tổng quan hệ thống không thấy
  học máy hơn hồi quy logistic ở 145 so sánh ít nguy cơ sai lệch (chênh logit AUC 0,00, khoảng tin cậy −0,18 đến
  +0,18; [Christodoulou và cs. 2019, Journal of Clinical Epidemiology](https://ora.ox.ac.uk/objects/uuid:4167c905-5171-4fc7-b157-ff36d56a73db)).
  Nhãn tự khai cũng có sai số riêng: độ nhạy 36-98%, độ đặc hiệu 96-99,6%, và ở quần thể có ít ca, một phần lớn ca tự
  khai có thể là dương tính giả ([Woodfield và Sudlow 2015, PLoS One](https://pmc.ncbi.nlm.nih.gov/articles/PMC4565695)).
  Nhiễu nhãn đặt một trần mà không mô hình nào vượt được. Vòng 4 cho thấy thêm các câu hỏi hợp lệ cũng chỉ tìm thêm dưới 10 ca
  trên 10.000 người mời.
- **AUC-PR không so được giữa hai bộ có tỉ lệ ca khác nhau** ([Saito và Rehmsmeier 2015, PLoS One](https://pmc.ncbi.nlm.nih.gov/articles/PMC4349800)):
  mức nền của AUC-PR bằng tỉ lệ ca (4,3% ở nguồn trên, 4,0% ở dữ liệu phát triển, 4,4% ở năm 2025).
