# Vòng 4 · Quyết định và lộ trình

19/12/2026 · bc09e58 · [Vòng 3](METHODOLOGY_REVIEW.md) · [Kết luận và tiến độ](CONCLUSION.md)

**Giữ** cách chia theo năm, ba bộ phân loại và điểm dự đoán từng dòng. **Rủi ro lớn nhất** là phân phối test đã đi vào bước tiền xử lý. **Làm trước** việc tách dữ liệu thô và kiểm tra tính độc lập trước khi dành thêm tài nguyên cho GAN.

## Bảng quyết định đề xuất

M1–M6 dẫn đến các mục của [vòng 3](METHODOLOGY_REVIEW.md). P0 ảnh hưởng tính đúng đắn, P1 cần cho mục tiêu chính, P2 nâng chất lượng, P3 tùy chọn. Công sức tính tương đối cho một người đã quen mã.

| Hạng mục | Hiện trạng và bằng chứng | Quyết định | Tác động | Hành động và lợi ích | Công sức | Ưu tiên | Phụ thuộc | Tiêu chí hoàn thành |
|---|---|---|---|---|---|---|---|---|
| T1 Dữ liệu | M1, fit toàn mẫu | IMPROVE | Mọi mô hình | Tách trước, lưu biến đổi train để ngăn thông tin tương lai | Vừa | P0 | Không | Thay test không đổi train |
| T2 Nhãn | M2, 39 mã chung | ADD | Suy luận vụ mới | Xác minh thời điểm, tách phân tích mã lặp | Vừa | P0 | Khóa dòng | Bảng đối chiếu 88 dòng, ghi giả định nhãn và phạm vi tuyên bố |
| T3 Đối chứng lịch sử | Vòng 3 mục 2, có sáu bộ điểm | KEEP | So sánh được | Lưu kết quả cũ riêng để đo tác động sửa lỗi | Nhỏ | P1 | Trước khi ghi đè | Có mã phiên bản và bảng trước/sau |
| T4 Đánh giá | M4, test đã xem | ADD | Giảm chọn theo test | Khóa chỉ số, ngân sách, cửa sổ và seed | Vừa | P1 | T1–T3 | Có giao thức và số ca từng cửa sổ |
| T5 CTGAN | M3, trọng số thay đổi | IMPROVE | Tách hiệu ứng | Đối chứng cùng tỷ lệ và trọng số, kiểm chất lượng sinh | Lớn | P1 | T4 | Có bảng ghép cặp, khoảng tin cậy và chi phí |
| T6 Phát biểu | Vòng 2 và M5 | REMOVE | Tránh kết luận quá mức | Bỏ khẳng định tính mới tuyệt đối hoặc MD&A đã cải thiện nếu có | Nhỏ | P0 | Không | Mọi kết luận gắn số liệu và giới hạn |
| T7 API | M6, chỉ 1 điểm ≥ 0,50 | IMPROVE | Giảm diễn giải sai | Dùng cùng tiền xử lý, hiệu chuẩn và kiểm thử ngưỡng | Vừa | P2 | T5 | Kiểm thử đầu vào biên và bảng sai số theo ngưỡng |
| T8 Văn bản | M5, 0 ca dương test có MD&A | RECONSIDER | Phạm vi đề tài | Giữ thăm dò, mở rộng khi đủ nguồn lực | Lớn | P3 | T2, T4 | Nếu đưa vào kết luận chính, nâng lên P1 và phải đủ hai lớp, có phân tích độ chính xác ước lượng |

## Chọn quy mô

Ước lượng sơ bộ theo ngày làm việc của một người đã có môi trường và dữ liệu. Chưa đo thời gian GPU, tải EDGAR hay chờ xác minh nhãn. Các khoảng dưới đây phục vụ lập kế hoạch, không phải cam kết tiến độ.

| Phương án | Phạm vi và nguồn lực | Lợi ích | Rủi ro còn lại | Công sức |
|---|---|---|---|---|
| A · Tối thiểu | T1–T4, T6, chạy lại cặp XGBoost, máy hiện có | Có kết quả mô tả sau sửa | Chưa cô lập CTGAN | 3–5 ngày |
| B · Cân bằng | A và T5, T7, nhiều lượt huấn luyện trên máy hiện có hoặc GPU | Trả lời được Q1 và đánh giá chi phí | Ít ca dương có thể làm khoảng ước lượng rộng | 2–4 tuần |
| C · Chuyên sâu | B và T8, thêm kỳ độc lập nếu tiếp cận được, lưu trữ và xử lý 10-K | Có thể kiểm tra Q2 và độ bền ngoài kỳ | Phụ thuộc độ phủ, quyền truy cập, thời điểm công bố | 1–3 tháng hoặc hơn |

**Chọn B** nếu mục tiêu là nghiên cứu thực nghiệm. Dừng ở A khi thời gian hạn chế và giới hạn kết luận ở mức mô tả. Chỉ mở C khi đã kiểm kê số ca có thể thu thập, tránh phân bổ GPU cho mô hình thiếu dữ liệu đánh giá.

## 15 câu hỏi phản biện khi bảo vệ

| # | Câu hỏi | Vì sao hỏi | Điểm yếu cần kiểm | Trả lời theo bằng chứng | Cần bổ sung |
|---|---|---|---|---|---|
| 1 | Đơn vị phát hiện là gì? | Xác định lợi ích | Đếm trùng vụ | 261 dòng dương theo doanh nghiệp–năm | Đếm mã vụ riêng |
| 2 | Điểm mới so với Fukas là gì? | Đánh giá đóng góp | Trùng thiết kế | [Vòng 2](LITERATURE_GAP.md) cho thấy trùng giai đoạn, GAN và XGBoost | Kiểm định theo ngân sách và mã lặp |
| 3 | Vì sao bỏ năm 2002? | Xác định mốc dự báo | Trễ công bố | Mã để trống một năm, chưa xác nhận đủ trễ | Ngày thanh tra và công bố |
| 4 | Train có độc lập với test? | Kiểm tra tính hợp lệ | Biến đổi toàn mẫu | Chưa, M1 xác nhận | Kiểm thử bất biến |
| 5 | Mô hình phát hiện vụ mới không? | Đánh giá tổng quát | 39 mã chung | Chưa biết hiệu quả trên mã mới | Đánh giá theo M2 |
| 6 | 499 dòng dương có đủ học GAN? | Kiểm tra ghi nhớ | Sinh quá nhiều | Đã sinh 66.168 dòng, chưa xác nhận đa dạng | Khoảng cách gần nhất, đường học |
| 7 | Mẫu sinh có hợp lý về kế toán? | Kiểm tra cấu trúc | Sai quan hệ biến | ch_rsst lệch trung bình, chưa đủ kết luận tổng thể | Kiểm công thức và phân phối chung |
| 8 | Vì sao cân bằng 1:1? | Đánh giá độ nhạy | Chọn tỷ lệ tùy ý | Là cấu hình hiện tại, chưa chứng minh tối ưu | So dải tỷ lệ trên validation |
| 9 | Trọng số có giải thích mức tăng? | Tách nguyên nhân | Hai yếu tố đổi cùng lúc | Có thể, M3 cho thấy trọng số giảm | So cùng trọng số |
| 10 | GAN hơn lấy mẫu lặp không? | Cân nhắc chi phí | Thiếu đối chứng | Chưa thấy trong bảng chính | Thêm ROS và SMOTE |
| 11 | Tăng 38,75% có nghĩa gì? | Tránh phóng đại | Nhầm tỷ lệ và điểm phần trăm | AP tăng 0,0093 từ số làm tròn | Báo cả mức tuyệt đối và khoảng tin cậy |
| 12 | Chọn 351 hồ sơ thu được gì? | Đo ích lợi | Chi phí cảnh báo sai | 16 dương, 335 âm, tăng ròng 2 dương so với XGBoost | Đánh giá theo năm và chi phí |
| 13 | Hai dòng tăng thêm có ổn định? | Đo bất định | Một lần chạy | Chưa đủ bằng chứng | Seed và bootstrap ghép cặp |
| 14 | MD&A có cải thiện phát hiện? | Kiểm tra Q2 | Không có dương trong nhóm test có chữ | Chưa thể kết luận | Mở rộng độ phủ và so cùng mẫu |
| 15 | Có thể gọi điểm là xác suất gian lận? | Tránh gây hại | Mất hiệu chuẩn | Chưa có bằng chứng hiệu chuẩn, SHAP chỉ giải thích điểm | Validation tự nhiên, Brier và người duyệt |
