# Vòng 3 · Phương pháp và kết quả

19/12/2026 · bc09e58 · [Vòng 2](LITERATURE_GAP.md) · [Vòng 4](IMPROVEMENT_PLAN.md) · [Tổng hợp](CONCLUSION.md)

## 1. Sổ kiểm chứng

Đối chiếu [CSV gốc](../data_FraudDetection_JAR2020.csv) theo fyear, misstate và p_aaer. Dùng lại phép kiểm tra điểm đã lưu ở lượt trước. Không huấn luyện, không suy ra tất cả các tệp được tạo từ cùng phiên bản mã.

| Tập | Dòng | Dương | Tỷ lệ | Văn bản khả dụng | Dương có văn bản |
|---|---:|---:|---:|---:|---:|
| Train 1991–2001 | 67.166 | 499 | 0,743% | 259 | 2 |
| Test 2003–2008 | 35.166 | 261 | 0,742% | 197 | 0 |

Nguồn độ phủ dựa trên [text_embed_index.csv](../multimodal/outputs/text_embed_index.csv) theo năm và cờ text_available. Đã đối chiếu riêng 197 khóa test với dữ liệu gốc. Năm 2002 nằm ngoài hai tập [bước 1, dòng 39–40](../step1_data_processing.py#L39). Không suy ra khoảng cách một năm đủ để mọi nhãn được công bố.

## 2. Đối chiếu các con số

ROC-AUC và AP tính từ y_test.npy và sáu tệp proba_*.npy khớp [bảng chính](../outputs/comparison_results.csv) ở độ chính xác được báo cáo. Số dương trong top 351 lấy từ sắp điểm giảm dần trên toàn bộ test. Cột cuối đếm hồ sơ bất kể nhãn.

| Mô hình | ROC-AUC | AP | Dương trong 351 | Điểm ≥ 0,50 |
|---|---:|---:|---:|---:|
| RUSBoost | 0,7417 | 0,0198 | 13 | 10.277 |
| RUSBoost + GAN | 0,7195 | 0,0242 | 14 | 0 |
| XGBoost | 0,7071 | 0,0240 | 14 | 168 |
| XGBoost + GAN | 0,7433 | 0,0333 | 16 | 1 |
| LightGBM | 0,7156 | 0,0189 | 12 | 336 |
| LightGBM + GAN | 0,7433 | 0,0240 | 15 | 1 |

- **So cùng XGBoost**, AP tăng 0,0093, tương đương 0,93 điểm phần trăm hay 38,75% tương đối từ số đã làm tròn. Số dòng dương tăng ròng 2. Chưa biết số ca mới riêng biệt do có thể đổi thành phần danh sách.
- **So với chọn ngẫu nhiên**, kỳ vọng 351 × 261 / 35.166 ≈ 2,61. XGBoost + GAN đạt Precision@351 = 16/351 = 4,56% và Recall@351 = 16/261 = 6,13%. Có 335 dòng âm trong danh sách, bỏ sót 245 dòng dương. Không dùng mức gấp 6,1 lần ngẫu nhiên để mô tả hiệu ứng GAN.
- **So giữa mô hình**, hai cấu hình GAN đồng hạng ROC-AUC ở bốn chữ số. RUSBoost giảm 0,0222 AUC dù AP tăng. Bằng chứng không ủng hộ khẳng định tăng mọi chỉ số. AP theo [bước 3, dòng 138–139](../step3_model_comparison.py#L138) không mặc định bằng diện tích PR nội suy hình thang.

## 3. Các nguy cơ và phép thử quyết định

### M1 · Thông tin tương lai trong đầu vào — P0

[Bước 1, dòng 133–151](../step1_data_processing.py#L133) tính median, phân vị 1% và 99% cùng scaler trước khi chia ở dòng 163–164. Dòng 184 lấy train_raw từ df đã xử lý. [Bước 2, dòng 99](../step2_ctgan.py#L99) chỉ fit trên dòng dương train, nhưng thừa hưởng biến đổi toàn mẫu. Đây là rò rỉ phân phối. Mức và chiều tác động chưa biết.

**Kiểm tra đạt** khi thay đổi dữ liệu test không làm đổi tham số tiền xử lý hoặc ma trận train. Fit riêng từng cửa sổ huấn luyện, lưu cả giới hạn cắt và thứ tự cột. Kiểm tra [API, dòng 171–188](../web_app/app.py#L171) cho cùng vector với mã ngoại tuyến, kể cả đầu vào thiếu hoặc cực trị.

### M2 · Sự phụ thuộc theo vụ việc — P0 nếu tuyên bố phát hiện vụ mới

Lọc misstate = 1, lập tập mã p_aaer của train, đếm các dòng test dương có mã thuộc tập này. **39 mã chung, 88/261 dòng dương test (33,72%)**. Đây là phép đếm theo mã trong CSV, chưa xác minh ngày xử lý hay quan hệ một mã với một vụ. Không có bằng chứng mã được dùng làm đặc trưng.

**Kiểm tra đạt** khi xác minh định nghĩa mã, thời điểm nhãn có thể biết và báo cáo hai mục tiêu riêng. Giữ toàn bộ test để so lịch sử, đánh giá thêm các mã chưa gặp với tập âm và ngân sách công bố rõ. Nếu lợi ích chỉ còn ở mã lặp, thu hẹp tuyên bố về vụ mới. Không mặc định loại mọi doanh nghiệp lặp vì có thể cần dự báo năm sau của doanh nghiệp cũ.

### M3 · Trọng số, chất lượng sinh và lựa chọn mô hình — P1

[Bước 3, dòng 128](../step3_model_comparison.py#L128) tính lại tỷ số âm/dương cho XGBoost và LightGBM. Từ 66.667/499 ≈ 133,6 về 1 khi thêm [66.168 dòng tổng hợp](../outputs/synthetic_fraud_samples.csv). Đối chứng hiện tại thay đổi cả phân phối lẫn trọng số. [Bảng kiểm chất lượng, dòng 2](../outputs/ctgan_quality_check.csv) cho thấy trung bình ch_rsst thực 0,1155 và sinh 0,3049. Sai lệch một biến chưa đại diện toàn bảng.

**Đề xuất** cố định XGBoost, so gốc, chỉ trọng số, lấy mẫu lặp, SMOTE, CTGAN với cùng ngân sách tìm tham số. So các phương pháp tăng mẫu ở cùng tỷ lệ, cùng trọng số, thêm nhánh điều chỉnh trọng số riêng. Kiểm tra trùng dòng, hàng xóm gần nhất, phân vị, tương quan và ràng buộc kế toán. Không coi dữ liệu sinh là 66.168 quan sát độc lập.

### M4 · Kiểm chứng ngoài mẫu và độ bất định — P1

Dùng các cửa sổ tiến dần trong 1991–2001, ví dụ huấn luyện đến 1997 và xác thực 1999, sau đó đến 1999 và xác thực 2001 nếu đủ ca. Fit lại mọi biến đổi và GAN trong từng cửa sổ. Chốt tiêu chí chính là số dương ở ngân sách 1%, quy tắc hòa điểm và định nghĩa ngân sách từng năm trước khi chọn mô hình. Báo cáo cả top 351 gộp để đối chiếu. Test cũ đã được xem nên ghi là đánh giá hồi cứu. Cần kỳ chưa dùng nếu tuyên bố xác nhận độc lập.

Lặp nhiều seed gồm cả bước sinh. Báo cáo biến thiên theo seed riêng với khoảng tin cậy 95% cho chênh lệch ghép cặp theo cụm gvkey, lấy cùng cụm cho hai mô hình và xếp hạng lại mỗi lần. Kiểm tra nhạy cảm theo năm và mã vụ. Nếu khoảng chứa 0, chưa phân biệt được lợi ích với dao động. Chỉ đề xuất CTGAN khi hiệu quả vượt đối chứng đơn giản, ổn định và đáng chi phí.

### M5 · Độ phủ MD&A — P1 nếu giữ Q2

[Bảng đa phương thức, dòng 8–10](../multimodal/outputs/comparison_results_multimodal.csv) ghi AP lần lượt 0,0244, 0,0332, 0,0161. [Bước 7, dòng 307–309](../multimodal/step7_multimodal_fusion.py#L307) dùng lại điểm bảng khi thiếu văn bản. Với 0 dòng dương có văn bản trong test, thay đổi xếp hạng có thể chỉ đến từ dịch chuyển điểm dòng âm. Recall riêng nhóm có văn bản không xác định.

Cần kiểm tra ngày nộp so với ngày dự báo, so tỷ lệ thiếu theo năm, quy mô và nhãn, đặt mục tiêu số ca theo độ rộng khoảng tin cậy mong muốn. Đánh giá trên cùng khóa có đủ hai lớp và riêng toàn bộ quần thể. Nếu chưa đủ, chỉ báo cáo tính khả thi thu thập.

### M6 · Sử dụng có trách nhiệm và tái lập — P2

[API, dòng 260–272](../web_app/app.py#L260) đặt ngưỡng cố định. Điểm sau tăng mẫu chưa được xác nhận là xác suất thực. Chọn ngưỡng theo chi phí trên validation có tỷ lệ tự nhiên, đo Brier và biểu đồ hiệu chuẩn. Giữ người rà soát quyết định, tránh gán nhãn doanh nghiệp từ điểm máy. SHAP giải thích đóng góp vào điểm, không suy ra nguyên nhân. [requirements.txt](../requirements.txt) dùng nhiều cận dưới. Lưu bản khóa môi trường, seed, mã phiên bản, dấu kiểm dữ liệu, khóa dòng cho từng dự đoán và nhật ký chạy để đối chiếu.
