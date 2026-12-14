# Chưng cất mô hình: học từ bài đã có, kết quả từng vòng, và những điều không được làm

Tài liệu này là sổ tay sống cho việc chưng cất mô hình (knowledge distillation) của dự án. Mỗi vòng thử ghi thêm
vào đây: làm gì, kết quả, học được gì, và sai ở đâu. Hai mục cuối là thứ phải đọc trước khi chạy vòng mới:
**"Quy tắc: không được làm"** và **"Việc cho vòng sau"**.

Kịch bản: `scripts/07_distill.py` (vòng 1), `scripts/07b_distill_round2.py` (vòng 2). Kết quả dạng số:
`reports/tables/distill_round1.json`, `reports/tables/distill_round2.json`. Dự đoán ngoài fold của
mọi thầy và trò được lưu đệm ở `_tmp/distill/` (ngoài kho mã), chạy lại không mất phần đã xong.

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
- **Khớp logit bằng sai số bình phương là biến thể tệ nhất** (−0,0022). Phần lớn hồ sơ có nguy cơ dưới 1%; ở thang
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
  đối chứng: riêng tham số rộng cho +0,0004, thêm nhãn mềm cho +0,0009, tức chưng cất đóng góp khoảng +0,0005. Đây
  là bằng chứng chưng cất **có chạy** trên dữ liệu này khi có thầy hơn trò và trò đủ chỗ chứa.
- **Cái được vẫn quá nhỏ để đổi mô hình:** +0,0009 AUC-PR là 1,4 ca trên 10.000 người mời. Khoảng tin cậy không
  chứa 0 chỉ vì có 1,25 triệu hồ sơ. Điều kiện 2 của luật sinh ra đúng cho trường hợp này.
- Trần của hướng này đã thấy: thầy hơn +0,0006, trò lấy được hết. Muốn trò hơn nữa thì cần thầy hơn nữa, mà mọi
  thầy dùng cùng 19 đầu vào đều dừng quanh 0,167.

## 5. Quy tắc: không được làm

Mỗi quy tắc có bằng chứng của nó. Thêm quy tắc mới khi một vòng sau phát hiện thêm cách làm sai; không xoá quy tắc
cũ, chỉ ghi thêm điều kiện nếu nó hết đúng.

| # | Không được | Vì sao (bằng chứng) | Làm thế này |
|---|---|---|---|
| 1 | Dùng dự đoán ngoài fold thường của thầy làm nhãn mềm rồi chấm trò trên chính các fold đó | Điểm kiểm định chéo tăng giả +0,0025 với khoảng tin cậy không chứa 0 (vòng 1). Thầy của fold `j` đã học nhãn của fold `k` | Nhãn lồng: hồ sơ ở fold `j` nhận điểm của thầy không học cả `k` lẫn `j` (`teacher_pair` trong kịch bản) |
| 2 | Cho thầy chấm lại dữ liệu nó đã học để làm nhãn mềm | Trò kém đi −0,0007, khoảng tin cậy không chứa 0 (vòng 1); Tanna và cs. 2026 báo cùng hiện tượng | Nhãn mềm luôn là dự đoán ngoài mẫu của thầy |
| 3 | Bắt đầu chưng cất khi chưa đo thầy hơn trò bao nhiêu trên cùng fold | Thầy ghép ba cây hơn trò −0,0000; cả vòng không có gì để chuyển | Đo thầy trước. Thầy không hơn trò rõ ràng (khoảng tin cậy không chứa 0) thì dừng, không huấn luyện trò |
| 4 | Kỳ vọng thầy có biến đặc quyền dạy được trò khi dữ liệu đã lớn | Thầy +0,0119, trò −0,0001 (vòng 1). Thông tin nằm ở biến trò không có | Chỉ thử lại khi dữ liệu ít (vài nghìn đến vài chục nghìn hồ sơ), nơi nhiễu nhãn còn lớn |
| 5 | Khớp logit của thầy bằng sai số bình phương cho bài toán tỉ lệ dương thấp | −0,0022 (vòng 1) | Entropy chéo trên xác suất (`objective="cross_entropy"` của LightGBM) |
| 6 | Dùng nhãn mềm hoàn toàn, bỏ nhãn thật | −0,0006 so với +0,0002 khi trộn nửa-nửa (vòng 1) | Trộn nhãn mềm với nhãn thật; tỉ lệ trộn là núm phải ghi trước khi chạy |
| 7 | Chọn mô hình theo AUC-PR đơn thuần, hoặc chỉ theo "khoảng tin cậy không chứa 0" | Với hơn 1 triệu hồ sơ, chênh 0,0009 cũng có ý nghĩa thống kê mà không đổi gì cho người được mời (lần 13, tài liệu `05`) | Luật ba điều ở mục 3: khoảng tin cậy, mức tối thiểu 10 ca trên 10.000 người mời, O/E |
| 8 | Sửa luật, thêm biến thể hay đổi ngưỡng sau khi đã thấy kết quả | Lỗi của lần 4 và lần 13 trong tài liệu `05` | Luật và danh sách biến thể viết ở đầu kịch bản trước khi chạy. Ý mới thì thành vòng mới, có luật riêng |
| 9 | Đem trò ra chấm năm 2025 khi nó chưa qua luật trên dữ liệu phát triển | Mỗi lần chấm 2025 là một lần rút thăm; thử đủ nhiều sẽ có ứng viên thắng nhờ may (tài liệu `05`) | 2025 chỉ được chấm một lần, cho ứng viên đã qua luật, sau khi người dùng đồng ý |
| 10 | Chạy vòng chưng cất mà không có đối chứng "kiểm tra khung" và đối chứng âm | Kiểm tra khung cho đúng +0,0000 nên mới tin được các chênh lệch cỡ 0,0005; đối chứng âm là thứ bắt được quy tắc 1 | Giữ ba dòng `harness_hard_labels`, `WRONG_insample_labels`, `WRONG_leaky_oof_labels` trong mọi vòng |
| 11 | Đổi tham số, ràng buộc hay đầu vào của trò trong cùng lúc đổi nhãn học | Không tách được phần nào do chưng cất | Mỗi biến thể chỉ khác đối chứng đúng một thứ |
| 12 | Chưng cất từ thầy dùng biến là hậu quả của đột quỵ (sức khỏe tự đánh giá, khó đi lại, thuốc) | Các biến này bị loại vì làm mô hình vô dụng khi sàng lọc người chưa bệnh (lần 6, tài liệu `05`); nhãn mềm sẽ kéo trò về phía dự đoán người đã bệnh | Biến đặc quyền chỉ được là biến đo trước khi bệnh xảy ra |
| 13 | Loại một thầy vì đứng riêng nó kém hơn trò | FT-Transformer −0,0016, MLP −0,0033 khi đứng riêng, nhưng ghép với cây thì +0,0006 và là thầy đầu tiên qua cổng (vòng 2) | Đo cả mô hình ghép. Cái cần là thầy sai khác kiểu với trò, không cần từng thầy giỏi hơn trò |
| 14 | Kết luận "chưng cất vô ích" khi mới thử trò cùng sức chứa với đối chứng | Trò 16 lá: +0,0001; trò 32 lá cùng nhãn mềm: +0,0009 (vòng 2) | Khi đã có thầy hơn trò, thử thêm trò rộng hơn, luôn kèm đối chứng "cùng tham số rộng, nhãn 0/1" (quy tắc 11) |
| 15 | Tính toàn bộ mức tăng của trò rộng cho chưng cất | Riêng tham số rộng đã cho +0,0004 trong +0,0009 (vòng 2) | Báo phần của chưng cất là hiệu giữa trò rộng nhãn mềm và trò rộng nhãn 0/1 |
| 16 | Đổi mô hình triển khai vì một biến thể "có ý nghĩa thống kê" | Trò tốt nhất vòng 2: +0,0009 (+0,0004 đến +0,0014) nhưng chỉ 1,4 ca trên 10.000 người mời, dưới mức 10 của luật | Giữ điều kiện về số ca tìm thêm; không nới mức này sau khi thấy kết quả (quy tắc 8) |
| 17 | Dạy trò bằng thầy học sâu mà quên chi phí nhãn lồng | Nhãn lồng cần 10 lần học cho mỗi thầy; FT-Transformer mất khoảng 2 phút mỗi lần trên GPU của Mac, cả vòng 2 mất 50 phút | Chạy bước đo thầy trước (5 lần học); chỉ làm nhãn lồng khi thầy đã qua cổng |

## 6. Việc cho vòng sau

Theo thứ tự đáng làm. Mỗi việc phải qua quy tắc 3 trước (đo thầy trước khi dạy).

1. ~~Thầy khác họ: FT-Transformer.~~ **Đã làm ở vòng 2.** Thầy ghép 5 hơn +0,0006; xem mục 4b.
2. ~~Trò rộng hơn.~~ **Đã làm ở vòng 2.** Trò rộng gấp đôi với nhãn mềm: +0,0009, không qua điều kiện số ca.
3. **Tăng cường dữ liệu kiểu MUNGE/SPUNGE** (Fakoor và cs. 2020): sinh hồ sơ giả gần hồ sơ thật, thầy chấm, trò học
   thêm. Chỉ có nghĩa khi đã có thầy hơn trò; với thầy hiện tại thì không.
4. **Chưng cất ở chỗ dữ liệu ít.** Chỗ lý thuyết nói chưng cất có lợi là khi nhãn nhiễu và dữ liệu nhỏ, ví dụ một
   doanh nghiệp có vài nghìn hồ sơ có nhãn của riêng họ: mô hình toàn quốc làm thầy, trò học trên dữ liệu nơi đó.
   Đây là hướng duy nhất có lý do để kỳ vọng lợi rõ, và cần dữ liệu có nhãn của nơi triển khai.

5. **Không nên làm tiếp trên cùng 19 đầu vào:** thêm thầy cùng dữ liệu, trò rộng hơn nữa, hay tinh chỉnh tỉ lệ trộn.
   Trần đã đo được là khoảng +0,001 AUC-PR, tức 1 đến 2 ca trên 10.000 người mời. Chỉ quay lại khi có đầu vào mới
   hoặc dữ liệu có nhãn của nơi triển khai (việc 4).

Điều kiện để mô hình tốt lên thật vẫn là các điều ở cuối tài liệu `05`: số đo thật thay cho tự khai, nhãn theo dõi
theo thời gian. Chưng cất không thay được thông tin còn thiếu trong 19 đầu vào.

## 7. Cách chạy lại

    STROKE_ADVISOR_JOBS=7 python scripts/07_distill.py
    STROKE_ADVISOR_JOBS=7 python scripts/07b_distill_round2.py   # vòng 2, cần chạy vòng 1 trước

Vòng 1 mất khoảng 10 phút, vòng 2 khoảng 50 phút trên máy Mac 15 nhân; phần đã xong đọc lại từ `_tmp/distill/`. Xoá thư mục đó khi đổi dữ liệu,
fold hoặc tham số của mô hình triển khai, vì bộ lưu đệm không tự nhận biết thay đổi.
