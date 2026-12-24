# Vòng 1 · Hiện trạng và câu hỏi nghiên cứu

19/12/2026 · HEAD `bc09e58` · [Kết luận và tiến độ](CONCLUSION.md) · [Vòng 2](LITERATURE_GAP.md)

## Phạm vi bằng chứng

Đây là đề tài đã có thực nghiệm sơ bộ. Đã xem có chọn lọc mã bước 1–7, API, dữ liệu gốc, bảng kết quả và các đoạn liên quan trong [báo cáo sơ bộ IE105](../multimodal/Bao_cao_so_bo_Multimodal_IE105.docx). Số đoạn dưới đây đếm các đoạn cấp thân bài DOCX từ 1, kể cả đoạn trống, không tính ô bảng. Đọc XML trực tiếp, không dùng OCR, chưa đối chiếu bố cục, hình và toàn bộ bảng trong Word. Chưa có rubric, hạn nộp, thông số máy hay xác nhận bản thảo cuối. Không chạy lại thực nghiệm. Phiên bản mã là mốc tham chiếu, chưa xác nhận mã đã tạo mọi tệp đầu ra.

## Vấn đề và phạm vi

Đơn vị quan sát là **doanh nghiệp–năm**. Trong 35.166 dòng kiểm thử chỉ 261 dòng có misstate = 1. Nếu chỉ đủ sức rà soát 351 dòng, việc xếp hạng quyết định số trường hợp có thể phát hiện. Nhãn lịch sử là thước đo thay thế cho gian lận được ghi nhận. Một dòng không đồng nghĩa một vụ độc lập hoặc một kết luận pháp lý.

Tên tại đoạn 2 phản ánh cả CTGAN và MD&A. Đoạn 9 gọi 600 dòng là mẫu đại diện, nhưng [bước 5, dòng 371–387](../multimodal/step5_fetch_10k_text.py#L371) chỉ chọn doanh nghiệp có ánh xạ CIK từ 1996 rồi cắt ở 600 dòng. Nên gọi đây là mẫu thử. Tên đề xuất **Đánh giá CTGAN trong xếp hạng rủi ro sai phạm báo cáo tài chính theo thời gian**. Đưa MD&A vào mục thăm dò cho đến khi có đủ quan sát dương tính.

## Đối chiếu theo câu hỏi

Các câu hỏi dưới đây do người rà soát hệ thống hóa từ mục 1–4 của báo cáo. Chưa thấy giả thuyết đăng ký trước.

| Câu hỏi | Vấn đề và khoảng trống | Mục tiêu | Phương pháp và dữ liệu | Kết quả quan sát | Kết luận và đóng góp có thể bảo vệ | Mắt xích thiếu |
|---|---|---|---|---|---|---|
| Q1. CTGAN có giúp chọn đúng nhiều hồ sơ hơn ở cùng ngân sách? | Lớp dương hiếm, lợi ích tăng mẫu chưa nhất quán | Đo phần tăng thêm trong top 1% | So sánh ba mô hình trước và sau tăng mẫu, 42 biến, train 1991–2001, test 2003–2008 | XGBoost tăng từ 14 lên 16 dòng dương trong 351 dòng [1] | Có chênh lệch mô tả trong lần chạy đã lưu. Có thể đóng góp bằng kiểm chứng độ bền | Chưa tách tác động trọng số, tỷ lệ sinh và các vụ kéo dài |
| Q2. MD&A có cung cấp thông tin bổ sung? | Báo cáo có thể chứa tín hiệu ngoài số liệu | Đo lợi ích trên cùng công ty–năm | Ghép gvkey và fyear, so sánh kết hợp sớm, muộn và mạng có cổng [2] | 197 dòng test có văn bản, 0 dòng dương [3] | Có bằng chứng ghép dữ liệu. Chưa đo được khả năng nhận diện ca dương trong nhóm có văn bản | Thiếu đối chứng cùng mẫu và mốc công bố |
| Q3. Điểm dự đoán hỗ trợ rà soát đến đâu? | Điểm cao và xác suất thực có ý nghĩa khác nhau | Kiểm tra lựa chọn hồ sơ và giải thích | SHAP và ngưỡng API [4] | Chỉ 1 điểm XGBoost + GAN đạt 0,50 trên test [1] | Có nguyên mẫu hỗ trợ rà soát | Chưa có bằng chứng hiệu chuẩn, kiểm thử người dùng hay xác nhận giải thích |

## Nguồn nội bộ và cách kiểm

1. [Bước 1, dòng 39–40](../step1_data_processing.py#L39), [bảng kết quả, dòng 2–7](../outputs/comparison_results.csv), y_test.npy và proba_xgboost_*.npy trong outputs. Dùng kết quả kiểm tra trước trong cùng phiên, sắp điểm giảm dần, lấy phần nguyên của 1% số dòng. Xem [vòng 3](METHODOLOGY_REVIEW.md) để phân biệt chỉ số.
2. [Bảng đa phương thức, dòng 8–10](../multimodal/outputs/comparison_results_multimodal.csv), báo cáo đoạn 30–34.
3. [Chỉ mục embedding](../multimodal/outputs/text_embed_index.csv), text_available = 1, ghép với [bảng gốc](../data_FraudDetection_JAR2020.csv) theo khóa trên và lọc 2003–2008. Đoạn 20 báo cáo tỷ lệ lấy được 456/600, khác mẫu số của độ phủ test.
4. [Bước 4, dòng 114](../step4_shap.py#L114) và [API, dòng 260–272](../web_app/app.py#L260). Có mã triển khai, chưa kiểm thử giao diện.

**Quyết định sau vòng 1.** Dữ liệu sẵn có đủ để thiết kế lại Q1. Q2 cần mở rộng mẫu. Q3 nên là tiêu chí ứng dụng phụ. [Xem đối chiếu nghiên cứu trước](LITERATURE_GAP.md).
