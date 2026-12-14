# Tài liệu tham khảo

Danh sách này trùng với danh sách nguồn mà ứng dụng hiển thị ở trang Tiêu chí và bằng chứng (`content.SOURCES`) và với nguồn của từng khuyến cáo trong `guidelines.py`.

## 1. Dữ liệu

| Nguồn | Dùng vào việc gì |
|---|---|
| [CDC - BRFSS Annual Survey Data, tệp LLCP toàn quốc (2019, 2021, 2023, 2025)](https://www.cdc.gov/brfss/annual_data/annual_data.htm) | Hồ sơ sức khỏe tự khai của người trưởng thành ở các bang và vùng lãnh thổ Hoa Kỳ, cả thành thị và nông thôn. Mô hình đang triển khai học từ 2019, 2021, 2023 (1.249.085 hồ sơ, 50.429 ca, 54 bang và lãnh thổ) và được thử lại trên toàn bộ năm 2025 (341.620 hồ sơ). |
| [US EPA - AirData (Air Quality System), 2016-2024](https://aqs.epa.gov/aqsweb/airdata/download_files.html) | Bụi mịn PM2.5, ozone, NO2, nhiệt độ và số ngày AQI xấu, gắn theo bang nơi người trả lời sống, trung bình 3 năm trước khảo sát. |
| [CDC - SMART: BRFSS City and County Data (2019, 2021, 2023, 2025)](https://www.cdc.gov/brfss/smart/Smart_data.htm) | Lịch sử: dữ liệu của mô hình SMART dùng trước ngày 09/12/2026, khoảng 810.000 hồ sơ ở các vùng đô thị Hoa Kỳ, môi trường gắn theo vùng đô thị. Mô hình đang triển khai không học từ bộ này; xem [05_tong_ket_cac_lan_huan_luyen.md](05_tong_ket_cac_lan_huan_luyen.md), lần 2 và 11. |

## 2. Khuyến cáo y khoa dùng để đối chiếu

| Nguồn | Dùng vào việc gì |
|---|---|
| [AHA/ASA 2024 - Guideline for the Primary Prevention of Stroke](https://www.ahajournals.org/doi/10.1161/STR.0000000000000475) | Tăng huyết áp, mỡ máu, đái tháo đường, hút thuốc, rượu bia, vận động, BMI. |
| [CDC - Risk Factors for Stroke](https://www.cdc.gov/stroke/risk-factors/index.html) | Tuổi, giới tính, bệnh tim mạch. |
| [WHO - Global Air Quality Guidelines 2021](https://www.who.int/publications/i/item/9789240034228) | Mốc an toàn của PM2.5 và NO2. |
| [AHA 2020 - Personal-Level Protective Actions Against Particulate Matter Air Pollution Exposure](https://www.ahajournals.org/doi/10.1161/CIR.0000000000000931) | Việc cá nhân và nơi làm việc có thể làm để giảm phơi nhiễm bụi mịn. |
| [Yuan và cs. (2019) - Long-term exposure to PM2.5 and stroke: a systematic review and meta-analysis of cohort studies, Environmental Research](https://pubmed.ncbi.nlm.nih.gov/31326714/) | Tổng hợp các nghiên cứu thuần tập: nguy cơ đột quỵ tăng khoảng 11% cho mỗi 5 µg/m³ bụi mịn PM2.5 dài hạn. |
| [Alexeeff và cs. (2021) - Long-Term PM2.5 Exposure and Risks of Ischemic Heart Disease and Stroke Events: Review and Meta-Analysis, JAHA](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7955467/) | Phân tích gộp độc lập, cùng kết luận về chiều và cỡ tác động của bụi mịn lên đột quỵ. |
| [WHO - Obesity and overweight](https://www.who.int/news-room/fact-sheets/detail/obesity-and-overweight) | Phân loại BMI. |

## 3. Phương pháp

| Nguồn | Dùng vào việc gì |
|---|---|
| [Ke và cs. (2017) - LightGBM, NeurIPS](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree) | Mô hình ước tính nguy cơ. |
| [Gorishniy và cs. (2021) - Revisiting Deep Learning Models for Tabular Data, NeurIPS](https://arxiv.org/abs/2106.11959) | FT-Transformer: mô hình học sâu đối chứng. |
| [Lundberg, Lee (2017) - SHAP, NeurIPS](https://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions) | Giải thích từng yếu tố đóng góp bao nhiêu vào con số. |
| [Vickers, Elkin (2006) - Decision Curve Analysis, Medical Decision Making](https://doi.org/10.1177/0272989X06295361) | Đánh giá lợi ích ròng của việc dùng mô hình để ra quyết định. |
| [Ribeiro và cs. (2016) - LIME, KDD](https://doi.org/10.1145/2939672.2939778) | Phương pháp độc lập thứ nhất để kiểm tra chéo lời giải thích. |
| [Ribeiro và cs. (2018) - Anchors, AAAI](https://doi.org/10.1609/aaai.v32i1.11491) | Phương pháp độc lập thứ hai: luật NẾU-THÌ giữ nguyên quyết định sàng lọc. |
| [Collins và cs. (2024) - TRIPOD+AI, BMJ](https://www.bmj.com/content/385/bmj-2023-078378) | Chuẩn báo cáo mô hình dự đoán lâm sàng; dùng để tham khảo khi viết thẻ mô hình, chưa đối chiếu từng mục. |

## 4. Nguồn đối chiếu của từng yếu tố

Mỗi yếu tố đầu vào được đối chiếu với một nguồn; yếu tố nào không có khuyến cáo định hướng thì ứng dụng không viết nó thành lý do.

| Yếu tố | Nguồn |
|---|---|
| Tuổi | [CDC - Risk Factors for Stroke](https://www.cdc.gov/stroke/risk-factors/index.html) |
| Giới tính | [CDC - Risk Factors for Stroke](https://www.cdc.gov/stroke/risk-factors/index.html) |
| Chỉ số khối cơ thể (BMI) | [WHO - phân loại BMI; AHA/ASA 2024 Primary Prevention of Stroke](https://www.who.int/news-room/fact-sheets/detail/obesity-and-overweight) |
| Tăng huyết áp | [AHA/ASA 2024 Primary Prevention of Stroke](https://www.ahajournals.org/doi/10.1161/STR.0000000000000475) |
| Mỡ máu cao | [AHA/ASA 2024 Primary Prevention of Stroke](https://www.ahajournals.org/doi/10.1161/STR.0000000000000475) |
| Đái tháo đường | [AHA/ASA 2024 Primary Prevention of Stroke](https://www.ahajournals.org/doi/10.1161/STR.0000000000000475) |
| Từng nhồi máu cơ tim | [CDC - Risk Factors for Stroke](https://www.cdc.gov/stroke/risk-factors/index.html) |
| Bệnh mạch vành | [CDC - Risk Factors for Stroke](https://www.cdc.gov/stroke/risk-factors/index.html) |
| Bệnh thận mạn | [Lee M. và cs., BMJ 2010;341:c4249](https://doi.org/10.1136/bmj.c4249) |
| Bệnh phổi tắc nghẽn mạn tính | [Feary J.R. và cs., Thorax 2010;65:956-962](https://doi.org/10.1136/thx.2009.128082) |
| Rối loạn trầm cảm | [Pan A. và cs., JAMA 2011;306:1241-1249](https://doi.org/10.1001/jama.2011.1282) |
| Hút thuốc | [AHA/ASA 2024 Primary Prevention of Stroke](https://www.ahajournals.org/doi/10.1161/STR.0000000000000475) |
| Uống rượu bia nhiều | [AHA/ASA 2024 Primary Prevention of Stroke](https://www.ahajournals.org/doi/10.1161/STR.0000000000000475) |
| Vận động thể lực | [AHA/ASA 2024 Primary Prevention of Stroke](https://www.ahajournals.org/doi/10.1161/STR.0000000000000475) |
| Bụi mịn PM2.5 | [WHO Air Quality Guidelines 2021; AHA Scientific Statement 2020](https://www.who.int/publications/i/item/9789240034228) |
| Ozone mặt đất | [WHO Air Quality Guidelines 2021; AHA Scientific Statement 2020](https://www.who.int/publications/i/item/9789240034228) (chỉ dùng làm bối cảnh) |
| Khí NO2 | [WHO Air Quality Guidelines 2021; AHA Scientific Statement 2020](https://www.who.int/publications/i/item/9789240034228) |
| Ngày không khí xấu | [WHO Air Quality Guidelines 2021; AHA Scientific Statement 2020](https://www.who.int/publications/i/item/9789240034228) |
| Nhiệt độ trung bình năm | Phân tích dữ liệu của dự án (chỉ dùng làm bối cảnh) |

## 5. Chưng cất mô hình

Mười hai bài đã đọc trước khi chạy thí nghiệm, kèm điều rút ra từ từng bài: [06_chung_cat_mo_hinh.md](06_chung_cat_mo_hinh.md) mục 2.

## 6. Cách viết tài liệu của dự án

| Nguồn | Dùng vào việc gì |
|---|---|
| [Standard Readme, đặc tả](https://github.com/RichardLitt/standard-readme/blob/main/spec.md) | Thứ tự và tên mục của `README.md`. |
| [GitHub Docs - About READMEs](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes) | Năm điều một README cần có. |
| [Google documentation guide - READMEs](https://google.github.io/styleguide/docguide/READMEs.html) | Nội dung tối thiểu: trạng thái, cách dùng, liên kết tài liệu. |
| [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/) và [Semantic Versioning](https://semver.org/) | Định dạng `CHANGELOG.md` và số phiên bản. |
| [Mitchell và cs. (2019) - Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993), [Hugging Face - Model Cards](https://huggingface.co/docs/hub/model-cards) | Mục "Tóm tắt mô hình" của README. |
| [Choose a License - MIT](https://choosealicense.com/licenses/mit/), [GitHub Docs - Licensing a repository](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository) | Nguyên văn giấy phép MIT, tên và vị trí tệp `LICENSE`. |
| [CDC - Use of Agency Materials](https://www.cdc.gov/other/agencymaterials.html), [EPA Disclaimers](https://www.epa.gov/web-policies-and-procedures/epa-disclaimers) | Điều kiện dùng lại dữ liệu gốc, ghi trong mục Giấy phép của README. |
