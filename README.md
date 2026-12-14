# Stroke Risk Explainer

Xếp thứ tự mời khám tầm soát đột quỵ cho doanh nghiệp, kèm lời giải thích cho từng hồ sơ.

Sau đợt khám sức khỏe định kỳ, doanh nghiệp tải lên danh sách nhân viên. Mỗi người nhận một điểm nguy cơ, một nhóm
ưu tiên (Cao, Cần lưu ý, Thấp) và lý do. Điểm do mô hình LightGBM tính từ 19 yếu tố; phần giải thích dùng TreeSHAP
và được đối chiếu với khuyến cáo y khoa. Dự án gồm web nhiều người dùng, công cụ dòng lệnh và trợ lý AI tiếng Việt.

**Đây là công cụ sàng lọc để tham khảo. Không dùng để chẩn đoán và không thay bác sĩ.**

## Mục lục

- [Bối cảnh](#bối-cảnh)
- [Cài đặt](#cài-đặt)
- [Cách dùng](#cách-dùng)
- [Trạng thái dự án](#trạng-thái-dự-án)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Tóm tắt mô hình](#tóm-tắt-mô-hình)
- [Dữ liệu](#dữ-liệu)
- [Huấn luyện lại và thí nghiệm](#huấn-luyện-lại-và-thí-nghiệm)
- [Trợ lý AI](#trợ-lý-ai)
- [Nguồn](#nguồn)
- [Nhật ký phát triển](#nhật-ký-phát-triển)
- [Tài liệu](#tài-liệu)
- [Hỗ trợ và người phụ trách](#hỗ-trợ-và-người-phụ-trách)
- [Đóng góp](#đóng-góp)
- [Giấy phép](#giấy-phép)

## Bối cảnh

Một doanh nghiệp không thể mời mọi nhân viên đi khám chuyên sâu. Cách thường dùng là xếp theo tuổi. Dự án này trả
lời câu hỏi: với cùng số người được mời, một mô hình học từ hồ sơ sức khỏe có tìm được nhiều người từng đột quỵ hơn
cách xếp theo tuổi không, và có giải thích được vì sao từng người được mời không.

Bản 1.x học từ một tệp Kaggle 5.110 hồ sơ và gần như chỉ xếp theo tuổi. Bản 2.0 dựng lại từ đầu trên khảo sát CDC
BRFSS (Hoa Kỳ) ghép số đo không khí của EPA, có kiểm định ngoài trên một năm mô hình không được nhìn thấy.

## Cài đặt

Cần Python 3.10 đến 3.12 (mô hình được lưu bằng scikit-learn 1.5.0, bản này chưa có gói cài sẵn cho Python 3.13).

Windows:

```
run setup
```

macOS, Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Docker (chỉ chạy web):

```
docker compose up -d --build
```

### Phụ thuộc cần cài tay

- **macOS:** LightGBM cần thư viện `libomp`. Nếu gặp lỗi `Library not loaded: @rpath/libomp.dylib`, chạy
  `brew install libomp`.
- **Trợ lý AI và đọc ảnh bệnh án:** cần khoá Anthropic API của riêng bạn trong tệp `.env` (sao chép từ
  `.env.example`). Hai tính năng này gọi mạng và tính phí; phần còn lại của ứng dụng chạy được khi không có khoá.

Kiểm tra sau khi cài:

```
python -m stroke_advisor check
```

## Cách dùng

Mở web ở http://127.0.0.1:8000:

```
python -m stroke_advisor app
```

Xem thử web với dữ liệu mẫu. Lệnh đầu tạo hai tài khoản có mật khẩu ngẫu nhiên và một đợt khám 50 hồ sơ; tên đăng
nhập và mật khẩu được ghi vào tệp `instance/demo-tai-khoan.txt`, lệnh chỉ in đường dẫn tệp đó:

```
python -m stroke_advisor.web demo
python -m stroke_advisor.web serve --db instance/demo.db
```

### Dòng lệnh

Ba cách gọi tương đương: `stroke-advisor ...` (đã kích hoạt `.venv`), `python -m stroke_advisor ...`, hoặc
`run ...` trên Windows.

| Việc | Lệnh |
| --- | --- |
| Ước tính và giải thích một hồ sơ | `stroke-advisor predict --sample 2` |
| Thử "nếu... thì" | `stroke-advisor predict --sample 2 --what-if smoking="formerly smoked" bmi=25` |
| Chấm một tệp nhiều hồ sơ | `stroke-advisor score ho_so.csv` |
| Tạo tệp mẫu để điền | `stroke-advisor template` |
| Hỏi trợ lý AI về một hồ sơ (có tính phí) | `stroke-advisor chat --sample 2` |
| Giám sát trợ lý AI | `stroke-advisor trace summary` |
| Tìm lượt hỏi hỏng, xem một lượt | `stroke-advisor trace list --errors`, `stroke-advisor trace show <mã>` |
| Xem mô hình đang dùng | `stroke-advisor info` |
| Chạy kiểm thử | `stroke-advisor test` |

`stroke-advisor --help` liệt kê mọi lệnh.

## Trạng thái dự án

Đang phát triển. Bản 2.0.0; cập nhật ngày 14/12/2026.

| Phần | Trạng thái |
| --- | --- |
| Bộ kiểm thử tự động (`tests/`) | 424 bài, chạy đạt hết trên macOS, Python 3.12 (14/12/2026) |
| Mô hình triển khai, kiểm định ngoài năm 2025 | Đã chạy; số liệu ở [KET_QUA.md](KET_QUA.md) và [model card](reports/model_card.md) |
| Web (đợt khám, hồ sơ, phân tích, phòng khám) | Đã kiểm trong trình duyệt ngày 08/12/2026 trên Windows; chưa kiểm lại trên macOS |
| Trợ lý AI với API thật | Chưa chạy lại sau khi thêm giới hạn công cụ và ghi vết; mới kiểm bằng máy chủ giả. Kiểm bằng `stroke-advisor chat --smoke` (có tính phí) |
| Đọc ảnh bệnh án với API thật | **Chưa chạy.** Chưa đo độ chính xác trên bệnh án thật |
| Chưng cất và tìm đầu vào mới (4 vòng, 14/12/2026) | Đã chạy. Chưng cất tốt nhất +0,0009 AUC-PR (1,4 ca trên 10.000 người mời); sàng 263 biến của bảng hỏi; thêm tới 8 nhóm câu hỏi hợp lệ được 9,9 ca. Không gì qua luật chọn (cần 10 ca) nên **mô hình triển khai giữ nguyên**. Xem [docs/06](docs/06_chung_cat_mo_hinh.md) |
| So với mức đã công bố | Ngang mức cao nhất đáng tin tìm được cho cùng số đầu vào (ROC-AUC 0,810 so với 0,812; bài đã bình duyệt cao nhất 0,794), với cách chấm khó hơn. Xem [docs/06](docs/06_chung_cat_mo_hinh.md) mục 8 |
| Kiểm định trên dữ liệu người Việt Nam | **Chưa có** |
| Thẩm định lâm sàng | **Chưa có** |

## Cấu trúc thư mục

```text
src/stroke_advisor/          gói Python chính
  data.py, national.py       đọc BRFSS, ghép số đo EPA, dựng bộ dữ liệu
  preprocessing.py, schema.py  chuẩn hoá 19 đầu vào, kiểm tra hồ sơ
  modeling.py, training.py, deep.py  huấn luyện LightGBM và các mô hình đối chứng
  prediction_engine.py       chấm điểm, xếp nhóm ưu tiên
  explanation_engine.py      giải thích bằng SHAP, đối chiếu khuyến cáo y khoa
  agent.py, record_reader.py, tracing.py  trợ lý AI, đọc ảnh bệnh án, vết
  cli.py                     lệnh stroke-advisor
  web/                       web FastAPI: app.py, service.py, db.py, security.py, templates/, static/
scripts/                     các bước pipeline đánh số 00-08 (tải dữ liệu, dựng bộ, EDA, huấn luyện, giải thích, chưng cất)
tests/                       kiểm thử pytest
models/                      mô hình đã huấn luyện (prediction_engine.joblib)
reports/                     báo cáo, bảng (tables/) và hình (figures/) sinh từ pipeline
data/                        raw/ (dữ liệu gốc: EPA tải bằng scripts/00, tệp LLCP của BRFSS tải tay; không đưa lên kho),
                             processed/ (bộ đã xử lý)
docs/                        tài liệu kỹ thuật 01-07, nhật ký, ảnh giao diện
Dockerfile, docker-compose.yml  chạy web trong container
requirements.txt, pyproject.toml  phụ thuộc
```

## Tóm tắt mô hình

Bản đầy đủ: [model card](reports/model_card.md). Toàn bộ số liệu, hình và khoảng tin cậy: [KET_QUA.md](KET_QUA.md),
sinh tự động từ mô hình đã lưu, không gõ tay.

**Mô hình.** LightGBM, 19 đầu vào (tuổi, giới, BMI, 8 bệnh nền, 3 thói quen, 5 số đo môi trường), bị cấm học ngược
y văn ở ba biến ô nhiễm. Tệp: `models/prediction_engine.joblib`.

**Dùng để làm gì.** Xếp thứ tự mời khám tầm soát trong một danh sách người trưởng thành, cho người phụ trách y tế
hoặc nhân sự của doanh nghiệp, có bác sĩ xem lại.

**Không dùng để làm gì.** Chẩn đoán; dự báo một người sẽ đột quỵ trong N năm tới; thay ý kiến bác sĩ. Con số là xác
suất một người có hồ sơ như vậy **đã từng** được bác sĩ cho biết bị đột quỵ, không phải nguy cơ tương lai.

**Dữ liệu học.** Khảo sát CDC BRFSS toàn quốc Hoa Kỳ 2019, 2021, 2023 (1.249.085 hồ sơ tự khai, 50.429 ca) ghép số
đo không khí EPA theo bang. Năm 2025 (341.620 hồ sơ) được giữ riêng để kiểm định.

**Kết quả trên năm 2025.**

| Thước đo | Giá trị |
| --- | --- |
| ROC-AUC | 0,802 (khoảng tin cậy 95%: 0,798 đến 0,805) |
| AUC-PR | 0,169 (mức ngẫu nhiên 0,044) |
| Số ca nằm trong diện mời khi mời 36,8% danh sách | 80,2% |
| Số ca quan sát / số ca dự đoán | 1,04 |

**Kết quả khác nhau theo nhóm người.**

- Người đang đi làm: ngưỡng chung chỉ đưa 54% số ca vào diện mời (mời 15% danh sách), và con số cao hơn tỉ lệ thật
  khoảng 1,3 lần. Phải dùng bộ ngưỡng riêng cho nhóm này (chọn khi tạo đợt khám), khi đó tìm 80% số ca và mời 37%
  danh sách.
- Nông thôn: ROC-AUC 0,777, thấp hơn mức chung 0,802 ([docs/05](docs/05_tong_ket_cac_lan_huan_luyen.md), lần 13).
- Một số nhóm chủng tộc trong dữ liệu Hoa Kỳ: con số thấp hơn tỉ lệ thật (quan sát / dự đoán tới 1,38 ở người bản
  địa Mỹ hoặc Alaska, 292 ca); thứ tự xếp trong nhóm vẫn dùng được.

**So với các bài đã công bố.** Kết quả đáng tin cao nhất tìm được cho cùng câu hỏi trên BRFSS (kho mã của một
chương sách chưa xuất bản: 51 biến, chia ngẫu nhiên trong một năm, chấm ở tỉ lệ ca thật) đạt ROC-AUC 0,817 và AUC-PR
0,183; với 18 biến, 0,812 và 0,175. Bài đã bình duyệt cao nhất đạt ROC-AUC 0,794 với 6 biến. Dự án đạt 0,810 và
0,166 với 19 biến, chia theo bang. Các con số "độ chính xác 95 đến 99%" hay gặp đến từ cách chấm: trên chính dữ
liệu này, tạo ca tổng hợp trước khi chia dữ liệu đẩy ROC-AUC từ 0,78-0,82 lên 0,99. Nguồn và phép thử:
[docs/06](docs/06_chung_cat_mo_hinh.md) mục 4d và 8.

**Giới hạn.**

- Dữ liệu là người trưởng thành ở Hoa Kỳ, tự khai qua điện thoại. Chưa kiểm định trên người Việt Nam.
- Khảo sát chỉ gặp người còn sống sau đột quỵ.
- Số đo môi trường là trung bình cấp bang, không phải phơi nhiễm của từng người; nồng độ bụi mịn ở nhiều thành phố châu Á nằm
  ngoài khoảng mô hình đã học.
- Ở hồ sơ có rất nhiều bệnh nền, con số có thể không tăng theo tuổi.

## Dữ liệu

Dữ liệu đều công khai, của cơ quan liên bang Hoa Kỳ, không cần tài khoản.

- `data/processed/dataset.parquet` (đi kèm kho mã): CDC SMART BRFSS theo vùng đô thị, ghép EPA AQS. Dựng lại bằng
  `scripts/00_download_data.py` rồi `scripts/01_build_dataset.py`.
- `data/processed/national.parquet` (bộ mô hình đang dùng): BRFSS toàn quốc 2019 đến 2025. Dựng bằng
  `scripts/01b_build_national.py`; cần bốn tệp `LLCP{năm}XPT.zip` của CDC (65 đến 98 MB mỗi tệp) đặt ở
  `data/raw/brfss_national/`, tải tại `https://www.cdc.gov/brfss/annual_data/{năm}/files/LLCP{năm}XPT.zip`.

Chi tiết biến và cách ghép: [docs/01](docs/01_du_lieu_va_dac_trung.md).

## Huấn luyện lại và thí nghiệm

Mỗi bước là một kịch bản đánh số; bước đã xong được lưu đệm trong `models/cache/`, riêng các bước chưng cất và vòng
3, 4 (07, 07b, 07c, 08, 08b, 08c, 08d) lưu đệm ở `../_tmp/`, ngoài thư mục kho mã. Chỉ các kịch bản 02 đến 06 nhận `--fast`
để chạy thử vài phút trên mẫu con (số liệu của `--fast` không dùng để báo cáo); các kịch bản khác bỏ qua tham số
này và chạy đầy đủ. Bước 1b ghi đè mô hình triển khai.

| Bước | Nội dung | Lệnh |
| --- | --- | --- |
| 0 | Tải dữ liệu gốc CDC, EPA | `python scripts/00_download_data.py` |
| 0a, 0b | Dựng bộ dữ liệu vùng đô thị, toàn quốc | `python scripts/01_build_dataset.py`, `python scripts/01b_build_national.py` |
| 0 | Khám phá dữ liệu | `python scripts/02_eda.py` |
| 0 | So bốn cách xử lý mất cân bằng | `python scripts/03_imbalance.py` |
| 1 | Tinh chỉnh, kiểm định chéo theo vùng, chọn mô hình, chấm năm 2025 | `python scripts/04_train.py` |
| 1b | Học mô hình triển khai trên bộ toàn quốc | `python scripts/04b_train_national.py` |
| 2 | Phân tích độ nhạy | `python scripts/05_sensitivity.py` |
| 2 | Giải thích bằng SHAP | `python scripts/06_explain.py` |
| 7 | Chưng cất mô hình, vòng 1 và vòng 2 | `python scripts/07_distill.py`, `python scripts/07b_distill_round2.py` |
| 8 | Vòng 3: bộ rộng mọi biến, sàng từng biến, so với mức đã công bố, chưng cất dữ liệu ít | `python scripts/08_wide_data.py`, `08b_screen_variables.py`, `08c_published_level.py`, `07c_distill_round3.py` |
| 8d | Vòng 4: vài nhóm câu hỏi hợp lệ thêm vào biểu mẫu | `python scripts/08d_compact_inputs.py` |
| | Sinh lại trang kết quả | `python -m stroke_advisor.showcase --tests 424` |

Trước khi thử cải tiến mô hình, đọc [docs/05](docs/05_tong_ket_cac_lan_huan_luyen.md) (mục "Những gì không cần thử
lại") và [docs/06](docs/06_chung_cat_mo_hinh.md) (mục "Quy tắc: không được làm", hiện có 26 quy tắc).

## Trợ lý AI

Trợ lý không tự tính con số. Nó diễn giải kết quả của mô hình và gọi một công cụ chỉ đọc (`simulate_risk`) để mô
phỏng "nếu... thì". Mặc định có giới hạn số lần gọi công cụ cho mỗi câu hỏi (12) và số yếu tố mỗi kịch bản (8);
trần token của cả phiên có sẵn nhưng mặc định tắt (`STROKE_ADVISOR_SESSION_TOKENS=0`); khi bật, trần tính cả token
đọc từ bộ nhớ đệm và được kiểm trước mỗi lần gọi API. Cả ba đổi được trong `.env`; giá trị gõ sai không bao giờ làm
mất giới hạn (trần token gõ sai thì trợ lý dừng gọi API cho tới khi sửa).
Mỗi câu hỏi để lại một vết trong `instance/traces/`, tự xoá sau 30 ngày. Mặc định vết không chứa dữ liệu sức khoẻ:
không có câu hỏi, câu trả lời, giá trị hồ sơ, và không lặp lại chữ do mô hình viết khi một lời gọi công cụ bị từ
chối. Chi tiết: [docs/07](docs/07_quan_ly_tro_ly_ai.md).

## Nguồn

Mỗi con số, mỗi khuyến cáo và mỗi phương pháp trong dự án đều dẫn về một nguồn. Danh sách đầy đủ, kèm nguồn đối
chiếu của từng yếu tố trong 19 yếu tố: [docs/04](docs/04_tai_lieu_tham_khao.md).

| Loại | Nguồn | Dùng vào việc gì |
| --- | --- | --- |
| Dữ liệu | [CDC BRFSS, dữ liệu hằng năm](https://www.cdc.gov/brfss/annual_data/annual_data.htm) và [SMART BRFSS](https://www.cdc.gov/brfss/smart/Smart_data.htm) | Hồ sơ sức khỏe tự khai của người trưởng thành ở Hoa Kỳ, 2019 đến 2025 |
| Dữ liệu | [US EPA AirData (AQS)](https://aqs.epa.gov/aqsweb/airdata/download_files.html) | PM2.5, ozone, NO2, nhiệt độ, số ngày không khí xấu |
| Khuyến cáo y khoa | [AHA/ASA 2024, Guideline for the Primary Prevention of Stroke](https://www.ahajournals.org/doi/10.1161/STR.0000000000000475) | Đối chiếu tăng huyết áp, mỡ máu, đái tháo đường, hút thuốc, rượu bia, vận động, BMI |
| Khuyến cáo y khoa | [WHO Global Air Quality Guidelines 2021](https://www.who.int/publications/i/item/9789240034228) | Mốc an toàn của PM2.5 và NO2 |
| Khuyến cáo y khoa | [AHA 2020, Personal-Level Protective Actions Against Particulate Matter](https://www.ahajournals.org/doi/10.1161/CIR.0000000000000931) | Lời khuyên giảm phơi nhiễm bụi mịn |
| Phương pháp | [Ke và cs. 2017, LightGBM](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree) | Mô hình ước tính nguy cơ |
| Phương pháp | [Lundberg, Lee 2017, SHAP](https://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions) | Giải thích đóng góp của từng yếu tố |
| Phương pháp | [Gorishniy và cs. 2021, FT-Transformer](https://arxiv.org/abs/2106.11959) | Mô hình học sâu đối chứng, thầy trong chưng cất |
| Phương pháp | [Hinton và cs. 2015, Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) và 11 nguồn khác | Chưng cất mô hình; bảng đầy đủ ở [docs/06](docs/06_chung_cat_mo_hinh.md) mục 2 |
| Mức đã công bố | [Suri và Rani, kho mã chương sách về BRFSS 2023](https://github.com/divyaa30/explainable-stroke-brfss), [Ding và cs. 2025, Frontiers in Physiology](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2025.1528910/full) | Con số cao nhất đáng tin để so; bảng đầy đủ ở [docs/06](docs/06_chung_cat_mo_hinh.md) mục 8 |
| Cách chấm | [Vandewiele và cs. 2021](https://arxiv.org/abs/2001.06296), [van den Goorbergh và cs. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9382395), [Gibson và cs. 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13352761/) | Vì sao con số 95-99% của nhiều bài không so được |
| Cách viết tài liệu | [Standard Readme](https://github.com/RichardLitt/standard-readme/blob/main/spec.md), [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) | Khung của README, nhật ký thay đổi, mục tóm tắt mô hình |

Con số trong README lấy từ [KET_QUA.md](KET_QUA.md), tệp này sinh tự động từ `models/prediction_engine.joblib` và
`reports/tables/`. Muốn kiểm lại một con số: chạy `stroke-advisor info` hoặc mở bảng tương ứng trong `reports/tables/`.

## Nhật ký phát triển

| Ngày | Việc chính |
| --- | --- |
| 2026-12-14 | Chưng cất mô hình (vòng 1-3), sàng mọi biến và so với mức đã công bố, vòng 4 thêm câu hỏi, giới hạn công cụ và vết của trợ lý AI, README theo chuẩn |
| 2026-12-09 | Học lại trên BRFSS toàn quốc, tổng kết 14 lần huấn luyện |
| 2026-12-08 | Bản 2.0: dữ liệu mới, 12 mô hình, web cho bác sĩ, ngưỡng cho người đi làm |
| 2026-12-07 | Web doanh nghiệp theo đợt khám |
| 2026-12-05 | Bản 1.2.0, lần đầu lên GitHub |

- Từng ngày đã làm gì, kết quả đo được, việc không thành: [docs/NHAT_KY.md](docs/NHAT_KY.md).
- Thay đổi theo phiên bản: [CHANGELOG.md](CHANGELOG.md).

## Tài liệu

| Tệp | Nội dung |
| --- | --- |
| [KET_QUA.md](KET_QUA.md) | Toàn bộ kết quả, hình, ảnh chụp web (sinh tự động) |
| [reports/model_card.md](reports/model_card.md) | Model card đầy đủ |
| [CHANGELOG.md](CHANGELOG.md) | Thay đổi theo phiên bản |
| [docs/NHAT_KY.md](docs/NHAT_KY.md) | Nhật ký phát triển theo ngày |
| [docs/01](docs/01_du_lieu_va_dac_trung.md) | Dữ liệu và 19 đặc trưng |
| [docs/02](docs/02_huan_luyen_va_kiem_dinh.md) | Huấn luyện và kiểm định |
| [docs/03](docs/03_web_va_quy_trinh.md) | Web và quy trình năm bước |
| [docs/04](docs/04_tai_lieu_tham_khao.md) | Tài liệu tham khảo |
| [docs/05](docs/05_tong_ket_cac_lan_huan_luyen.md) | Tổng kết mọi lần huấn luyện |
| [docs/06](docs/06_chung_cat_mo_hinh.md) | Chưng cất mô hình: bài đã đọc, kết quả, quy tắc không được làm |
| [docs/07](docs/07_quan_ly_tro_ly_ai.md) | Quản lý trợ lý AI: giới hạn công cụ, vết, giám sát, nhật ký |

## Hỗ trợ và người phụ trách

- Báo lỗi và câu hỏi: [GitHub Issues](https://github.com/giakhanh22102004abcd-cmyk/stroke-risk-explainer/issues).
- Người phụ trách: [@giakhanh22102004abcd-cmyk](https://github.com/giakhanh22102004abcd-cmyk).
- Khi báo lỗi của trợ lý AI, gửi kèm mã vết in ở dòng lỗi (`[mã vết tr_...]`). Không gửi hồ sơ sức khỏe thật.

## Đóng góp

Nhận báo lỗi và đề xuất qua Issues. Trước khi gửi thay đổi:

1. Chạy `stroke-advisor test`; mọi bài phải qua.
2. Thay đổi mô hình phải có luật chọn viết trước khi chạy và không chấm năm 2025 khi chưa qua luật trên dữ liệu phát
   triển (xem docs/05 và docs/06).
3. Không đưa tệp `.env`, thư mục `instance/` hay dữ liệu sức khỏe thật vào kho mã.
4. Thay đổi nào làm kết quả đổi (mô hình, con số, số bài kiểm thử, trạng thái một phần) thì sửa README này trong
   cùng lần thay đổi, sinh lại `KET_QUA.md` nếu mô hình đổi, và ghi vào `CHANGELOG.md` cùng `docs/NHAT_KY.md`.

README này theo thứ tự mục của [Standard Readme](https://github.com/RichardLitt/standard-readme/blob/main/spec.md),
nhật ký thay đổi theo [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
nội dung tối thiểu theo [GitHub Docs](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes)
và [hướng dẫn README của Google](https://google.github.io/styleguide/docguide/READMEs.html); mục "Tóm tắt mô hình"
theo [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) và
[hướng dẫn model card của Hugging Face](https://huggingface.co/docs/hub/model-cards).

## Giấy phép

Mã nguồn, tài liệu và tệp mô hình đã huấn luyện của dự án phát hành theo [giấy phép MIT](LICENSE)
(mã SPDX: `MIT`). Bản quyền © 2026 giakhanh22102004abcd-cmyk. Tệp `LICENSE` giữ nguyên văn bản tiếng Anh chuẩn; phần
dưới đây chỉ giải thích, khi có khác biệt thì tệp `LICENSE` là bản có hiệu lực.

Một phần giao diện web là của người khác và giữ giấy phép của họ: bộ giao diện taste-skill (MIT, © 2026 Leonxlnx)
và 15 biểu tượng Lucide (ISC; hai biểu tượng theo MIT của Feather). Dòng bản quyền và nguyên văn giấy phép của các
phần đó nằm trong [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Bạn được làm gì, phải làm gì

| | Nội dung |
| --- | --- |
| Được phép | Dùng cho mục đích cá nhân và thương mại; sao chép; sửa đổi; gộp vào phần mềm khác; phân phối lại; cấp phép lại; bán |
| Điều kiện | Mọi bản sao, hoặc phần đáng kể của phần mềm, phải kèm dòng bản quyền và nguyên văn giấy phép trong tệp `LICENSE`; nếu bản sao có giao diện web thì kèm cả tệp `THIRD_PARTY_NOTICES.md` |
| Không có | Bảo hành dưới bất kỳ hình thức nào; trách nhiệm của tác giả với thiệt hại phát sinh từ việc dùng phần mềm |

Với dự án này, mục "không bảo hành" có nghĩa cụ thể: điểm nguy cơ và lời giải thích là kết quả sàng lọc để tham khảo.
Tác giả không chịu trách nhiệm về quyết định y khoa, nhân sự hay bảo hiểm dựa trên chúng. Giấy phép MIT không phải
chứng nhận thiết bị y tế, và dự án chưa qua thẩm định lâm sàng (xem [Trạng thái dự án](#trạng-thái-dự-án)).

### Giấy phép áp dụng cho phần nào

| Phần | Giấy phép |
| --- | --- |
| `src/`, `scripts/`, `tests/`, `docs/`, `reports/`, README và các tệp cấu hình, trừ hai dòng dưới | MIT của dự án |
| `src/stroke_advisor/web/static/site/assets/` (bộ giao diện taste-skill; trong đó `icons/ui-*.svg` là biểu tượng Lucide) | Của tác giả gốc: MIT (Leonxlnx); ISC và MIT (Lucide, Feather). Xem [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| `models/prediction_engine.joblib` (mô hình đã huấn luyện) | MIT của dự án |
| `data/processed/*.parquet`, `*.csv` và `tests/data/sample.parquet` (dữ liệu dẫn xuất từ CDC và EPA) | Phần ghép và xử lý: MIT của dự án. Dữ liệu gốc theo điều kiện của CDC và EPA ở mục dưới |
| Phông chữ Geist (trang web tải từ Google Fonts lúc chạy) | Giấy phép riêng của phông; không nằm trong kho mã này |
| Thư viện cài qua `requirements.txt` | Giấy phép riêng của từng thư viện; không nằm trong kho mã này |
| Mô hình Claude gọi qua API (trợ lý AI, đọc ảnh bệnh án) | Điều khoản dịch vụ của Anthropic; cần khoá API của riêng bạn |

### Dữ liệu gốc

- **CDC BRFSS.** Theo [CDC, Use of Agency Materials](https://www.cdc.gov/other/agencymaterials.html), phần lớn tài
  liệu của CDC thuộc phạm vi công cộng và được dùng lại tự do. Trang đó nêu bốn điều phải làm khi dùng lại: ghi
  nguồn; nói rõ việc dùng không hàm ý CDC, ATSDR, HHS hay Chính phủ Hoa Kỳ chứng thực; không sửa nội dung thực chất;
  và nói rõ tài liệu có sẵn miễn phí trên trang của cơ quan. Vì vậy: *Nguồn: CDC, Behavioral Risk Factor Surveillance
  System. Dự án này không do CDC, HHS hay Chính phủ Hoa Kỳ thực hiện hoặc chứng thực. Dữ liệu gốc có sẵn miễn phí
  tại [cdc.gov/brfss](https://www.cdc.gov/brfss/).*
- **EPA AirData (AQS).** Theo [EPA Disclaimers](https://www.epa.gov/web-policies-and-procedures/epa-disclaimers), tài
  liệu trên trang EPA được phân phối và dùng tự do cho mục đích phi thương mại, khoa học và giáo dục; việc dùng thương
  mại có thể chịu luật bản quyền. Nếu bạn dùng dự án vào mục đích thương mại, hãy tự kiểm tra điều kiện của EPA cho
  phần dữ liệu không khí. *Nguồn: US EPA, Air Quality System. Dự án này không do EPA thực hiện hoặc chứng thực.*

### Thư viện bên thứ ba

Bảng dưới là giấy phép chính của từng thư viện khai báo trong `requirements.txt`, đọc từ siêu dữ liệu và tệp giấy
phép của gói đã cài (ngày 14/12/2026); phiên bản khác có thể khác. Riêng anchor-exp chưa cài trên máy kiểm tra, nên
đọc từ trang PyPI và tệp `LICENSE` trong kho của gói.

| Giấy phép | Thư viện |
| --- | --- |
| MIT | lightgbm, shap, imbalanced-learn, optuna, fastapi, openpyxl, pytest |
| BSD (3 điều khoản) | pandas, numpy, scipy, scikit-learn, joblib, statsmodels, uvicorn, jinja2, httpx |
| BSD (2 điều khoản) | lime, anchor-exp |
| Apache-2.0 | xgboost, catboost, pyarrow, anthropic, python-multipart, pyreadstat |
| MIT-CMU | Pillow |
| Python Software Foundation | matplotlib |
| Apache-2.0 kèm BSD, MIT và các giấy phép khác | torch |

Bảng này không phải bản kê đầy đủ cho việc phân phối lại. Các gói được kéo theo và thư viện nhúng trong bản cài có
giấy phép riêng, có cái đòi nhiều hơn việc giữ một dòng thông báo: tqdm (kéo theo bởi shap, lime, optuna) theo
MPL-2.0 và MIT; certifi (kéo theo bởi httpx) theo MPL-2.0; bản cài scipy kèm `libgfortran` (GPL-3.0 có ngoại lệ GCC)
và `libquadmath` (LGPL-2.1); matplotlib kèm phông theo OFL-1.1. Khi phân phối lại dự án kèm thư viện (ví dụ ảnh
Docker), hãy rà toàn bộ môi trường bằng một công cụ kê giấy phép và giữ thông báo của từng thư viện.

### Khi dùng lại dự án

1. Giữ tệp `LICENSE`, tệp `THIRD_PARTY_NOTICES.md` và các dòng bản quyền trong bản sao hoặc bản sửa của bạn.
2. Ghi nguồn CDC và EPA như trên nếu bạn dùng lại dữ liệu hoặc mô hình học từ dữ liệu đó.
3. Giữ câu "công cụ sàng lọc để tham khảo, không dùng để chẩn đoán" ở nơi người dùng cuối nhìn thấy. Đây là đề nghị
   của tác giả vì an toàn của người dùng, không phải điều kiện của giấy phép MIT.

Nguồn của mục này: [nguyên văn và tóm tắt quyền của giấy phép MIT](https://choosealicense.com/licenses/mit/),
[SPDX: MIT](https://spdx.org/licenses/MIT.html),
[GitHub Docs: Licensing a repository](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository).
