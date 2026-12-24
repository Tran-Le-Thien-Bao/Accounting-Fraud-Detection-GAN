# Kết luận rà soát nghiên cứu · Accounting Fraud Detection GAN

19/12/2026 · Mốc mã bc09e58 · Đã hoàn tất 4 vòng đánh giá. Chưa sửa mã, thay dữ liệu hoặc huấn luyện lại.

**Nên giữ CTGAN làm giả thuyết chính và MD&A làm nghiên cứu thăm dò.** Câu hỏi trọng tâm là liệu CTGAN có giúp tìm thêm trường hợp sai phạm với cùng số hồ sơ cần kiểm tra, sau khi loại bỏ ảnh hưởng từ dữ liệu tương lai và kiểm soát trọng số lớp.

## Hồ sơ bốn vòng

| Trạng thái | Tệp | Quyết định chính |
|---|---|---|
| Đã rà soát | [1 · Hiện trạng](RESEARCH_AUDIT.md) | Phân biệt dòng doanh nghiệp–năm, vụ việc và điểm rủi ro |
| Đã rà soát | [2 · Cơ sở khoa học](LITERATURE_GAP.md) | Đối chiếu trực tiếp với Fukas và cộng sự (2022), tránh nhận tính mới từ tổ hợp thuật toán |
| Đã rà soát | [3 · Phương pháp và kết quả](METHODOLOGY_REVIEW.md) | Kiểm soát rò rỉ, mã vụ lặp, trọng số và độ phủ |
| Đã rà soát | [4 · Lộ trình và 15 câu hỏi bảo vệ](IMPROVEMENT_PLAN.md) | Đề xuất phương án B, 2–4 tuần theo giả định tại vòng 4 |

## Kết luận có thể dùng trong bản thảo hiện tại

Trong kết quả hồi cứu 2003–2008, ở ngân sách 351 hồ sơ, XGBoost với CTGAN chọn được 16 quan sát dương tính so với 14 của XGBoost gốc. Average Precision lần lượt là 0,0333 và 0,0240. Quy trình tiền xử lý sử dụng thống kê toàn mẫu và trọng số lớp thay đổi khi tăng mẫu. Vì vậy chưa thể quy phần cải thiện cho riêng CTGAN. Trong 197 quan sát kiểm thử có văn bản, không có quan sát dương tính để đánh giá khả năng nhận diện sai phạm của nhánh MD&A. [Số liệu và phép kiểm](METHODOLOGY_REVIEW.md)

Cần phân biệt hiệu quả theo năm với khả năng phát hiện vụ mới. Trong 261 dòng dương test, 88 dòng có mã p_aaer cũng xuất hiện trong nhóm dương train. Đây là dấu hiệu phụ thuộc cần đánh giá thêm. Chưa có căn cứ kết luận 88 dòng này chắc chắn bị rò rỉ nhãn.

## Theo dõi sau đánh giá

Đánh dấu khi có bằng chứng hoàn thành. Mã T khớp bảng quyết định vòng 4.

- [ ] T3 — Lưu riêng kết quả gốc và phiên bản tái lập trước khi chạy mới.
- [ ] T1 — Chứng minh thay đổi test không làm đổi bất kỳ biến đổi train nào.
- [ ] T2 — Xác minh ngày biết nhãn và đối chiếu 39 mã chung.
- [ ] T6 — Sửa tên, phạm vi và các tuyên bố vượt bằng chứng trong bản thảo.
- [ ] T4 — Chốt cửa sổ xác thực, ngân sách, chỉ số chính và cách xử lý hòa điểm.
- [ ] T5 — Hoàn thành đối chứng tăng mẫu, nhiều seed, khoảng tin cậy và chi phí.
- [ ] T7 — Kiểm chứng API và hiệu chuẩn trước khi sử dụng điểm làm xác suất.
- [ ] T8 — Quyết định mở rộng hay giữ MD&A ở phạm vi thăm dò theo số ca thu được.

**Quy tắc kết luận lần tới.** Nếu CTGAN vượt đối chứng đơn giản ở cùng ngân sách, chênh lệch ổn định và đủ bù chi phí, có thể khuyến nghị cho phạm vi đã kiểm chứng. Nếu khoảng tin cậy còn chứa 0, ghi nhận kết quả chưa phân định. Nếu chỉ cải thiện trên mã lặp, giới hạn kết luận ở bối cảnh đó. Kết quả âm vẫn giúp trả lời câu hỏi nghiên cứu.

## Nhật ký cập nhật

| Ngày | Mốc | Bằng chứng | Trạng thái |
|---|---|---|---|
| 19/12/2026 | bc09e58 | Bốn báo cáo liên kết ở trên | Hoàn tất rà soát ban đầu, các đề xuất còn mở |
