# Vòng 2 · Cơ sở khoa học và khoảng trống

19/12/2026 · bc09e58 · [Vòng 1](RESEARCH_AUDIT.md) · [Vòng 3](METHODOLOGY_REVIEW.md) · [Tổng hợp](CONCLUSION.md)

## Phát hiện quyết định hướng nghiên cứu

**Fukas và cộng sự (2022) đã thử thiết kế rất gần với Q1.** Họ dùng dữ liệu công ty Mỹ giai đoạn 1991–2008, chia năm giống dự án, huấn luyện GAN trên các quan sát gian lận, thử XGBoost với 42 biến và đánh giá cả NDCG. Họ không ghi nhận lợi ích chung từ việc tăng mẫu. Xem [tóm tắt chính thức](https://aisel.aisnet.org/wi2022/analytics_talks/analytics_talks/4/) và [bản toàn văn, đoạn sau Hình 1 đến trước bảng kết quả](https://www.researchgate.net/publication/358525657_Augmenting_Data_with_Generative_Adversarial_Networks_to_Improve_Machine_Learning-Based_Fraud_Detection).

Vì vậy, câu hỏi có giá trị hơn là **trong điều kiện nào CTGAN giúp tìm thêm ca dương ở cùng ngân sách, sau khi kiểm soát trọng số lớp và sự lặp lại của vụ việc?** Đây là giả thuyết để kiểm tra. Chưa đủ căn cứ tuyên bố đây là nghiên cứu đầu tiên.

## Đối chiếu bằng chứng

| Nguồn và mức độ gần | Câu hỏi, cơ sở và thiết kế | Kết quả công bố và giới hạn chuyển giao | Hàm ý cho dự án |
|---|---|---|---|
| [Bao et al., 2020, Abstract](https://onlinelibrary.wiley.com/doi/10.1111/1475-679X.12292) · bài tạp chí, gần về bài toán | Dùng lý thuyết kế toán chọn số liệu gốc và học quan hệ giữa các khoản mục để phát hiện gian lận ở công ty Mỹ | Báo cáo ưu thế của mô hình dùng số liệu gốc so với các đối chứng của bài. Không kiểm định lợi ích CTGAN của dự án | Giữ RUSBoost. So sánh 28 biến gốc và 42 biến trên cùng tập trước khi gọi là tái lập |
| [Xu et al., 2019, Abstract](https://proceedings.neurips.cc/paper_files/paper/2019/hash/254ed7d2de3b23ab10936522dd547b78-Abstract.html) · bài phương pháp NeurIPS | CTGAN xử lý phân phối đa đỉnh và biến rời rạc mất cân bằng trên bảng hỗn hợp | Thử trên 7 tập mô phỏng và 8 tập thực. Kết quả benchmark không chứng minh tính hợp lệ của quan hệ kế toán | Bước 2 chỉ học dòng dương. Cần kiểm tra quan hệ giữa khoản mục gốc và tỷ số, mức sao chép và ích lợi dự báo |
| [Fukas et al., 2022, Abstract và thiết kế sau Hình 1](https://aisel.aisnet.org/wi2022/analytics_talks/analytics_talks/4/) · kỷ yếu, gần nhất trong tập đọc | Thử logit, SVM và XGBoost, tỷ lệ dương trên âm 1%, 2%, 5%, 10%, 20% | Kết luận chung trái chiều với diễn giải ở đoạn 30 báo cáo. Dự án đặt lớp dương bằng 50% tổng mẫu, tức 100% số âm | Đối chiếu ở cùng mẫu số, cùng AUC và NDCG trước khi giải thích khác biệt. AP là tiêu chí bổ sung |
| [Purda & Skillicorn, 2015, Abstract](https://onlinelibrary.wiley.com/doi/10.1111/1911-3846.12089) · bài tạp chí, gần Q2 | Phân tích ngôn ngữ báo cáo để nhận diện dấu hiệu lừa dối ngoài biến kế toán | Tín hiệu từ ngôn ngữ có giá trị trong thiết kế của tác giả. Chưa xác nhận hiệu quả FinBERT trên mẫu hiện tại | So sánh số liệu, văn bản và kết hợp trên cùng hồ sơ, kiểm soát biến có hay thiếu văn bản |

## Cơ chế và dự đoán có thể bác bỏ

- **Giả thuyết về lớp hiếm.** Nếu dữ liệu sinh giúp mô hình nhận ra cấu trúc ít gặp, CTGAN phải vượt lấy mẫu lặp ở cùng tỷ lệ và trọng số. Nếu hai cách tương đương, chưa có bằng chứng về giá trị riêng của GAN.
- **Giả thuyết về thông tin kế toán.** Khi tỷ số được sinh riêng với khoản mục, mô hình có thể học quan hệ không nhất quán. Đối chiếu các công thức tái tạo được, có xét dữ liệu trễ, và so độ bền 28 so với 42 biến.
- **Giả thuyết về công bố.** Nếu nội dung MD&A có thông tin bổ sung, kết hợp phải vượt mô hình chỉ thêm cờ có văn bản. Thử hoán vị văn bản trong năm để kiểm tra phụ thuộc nội dung.

## Phạm vi tra cứu và tài liệu tham khảo

Tra cứu công khai có mục tiêu ngày 19/12/2026 với nhóm từ khóa “financial statement fraud”, “CTGAN”, “AAER”, “Bao RUSBoost”, “10-K fraud Purda Skillicorn”. Ưu tiên trang nhà xuất bản và kỷ yếu. Đọc tóm tắt của bốn nguồn và đoạn phương pháp bản tác giả của Fukas. Chưa rà toàn văn có hệ thống hoặc xác nhận trùng từng dòng dữ liệu. Loại nghiên cứu giao dịch thanh toán khỏi đối chứng trực tiếp vì khác đơn vị quan sát.

- Bao, Y., Ke, B., Li, B., Yu, Y. J., & Zhang, J. (2020). Detecting accounting fraud in publicly traded U.S. firms using a machine learning approach. *Journal of Accounting Research, 58*(1), 199–235. https://doi.org/10.1111/1475-679X.12292
- Fukas, P., Menzel, L., & Thomas, O. (2022). Augmenting data with generative adversarial networks to improve machine learning-based fraud detection. *Wirtschaftsinformatik 2022 Proceedings*, Article 4. https://aisel.aisnet.org/wi2022/analytics_talks/analytics_talks/4/
- Purda, L., & Skillicorn, D. (2015). Accounting variables, deception, and a bag of words: Assessing the tools of fraud detection. *Contemporary Accounting Research, 32*(3), 1193–1223. https://doi.org/10.1111/1911-3846.12089
- Xu, L., Skoularidou, M., Cuesta-Infante, A., & Veeramachaneni, K. (2019). Modeling tabular data using conditional GAN. *Advances in Neural Information Processing Systems, 32*. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2019/hash/254ed7d2de3b23ab10936522dd547b78-Abstract.html)
