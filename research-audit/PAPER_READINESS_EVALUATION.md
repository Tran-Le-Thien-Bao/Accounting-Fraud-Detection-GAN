# Đánh giá khả năng chuyển thể thành bài báo nghiên cứu khoa học

**Ngày đánh giá:** 25/12/2026  
**Mốc Git cục bộ:** `e810517` (`origin/main`)  
**Khung đánh giá:** *Scientific Critical Thinking* (kiểm định tính hợp lệ thiết kế, thiên lệch/nhiễu, thống kê, chất lượng bằng chứng và phạm vi kết luận)  
**Đối tượng rà soát:** Báo cáo tổng kết NCKH sinh viên (46 trang, tháng 12/2026) — *"Tăng cường dữ liệu bằng CTGAN và tín hiệu văn bản MD&A trong phát hiện gian lận báo cáo tài chính"*  
**Liên kết hồ sơ liên quan:** [CONCLUSION.md](CONCLUSION.md) · [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md) · [LITERATURE_GAP.md](LITERATURE_GAP.md) · [METHODOLOGY_REVIEW.md](METHODOLOGY_REVIEW.md) · [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md)

---

## Kết luận nhanh (Executive Verdict)

> **CHƯA thể nộp ngay cho tạp chí/hội nghị quốc tế có phản biện chặt ở trạng thái hiện tại, NHƯNG dự án ĐÃ CÓ nền tảng ý tưởng và phát hiện thực nghiệm đủ tốt để phát triển thành một bài báo khoa học thực thụ** (theo hướng *Methodological Critique / Controlled Re-evaluation Study*).
>
> - **Hội nghị/NCKH cấp trường & trong nước (FAIR, RIVF, KSE, NICS):** Đạt **~80–85%** (chỉ cần vá nhanh các lỗi phương pháp tự thừa nhận và bổ sung trích dẫn).
> - **Hội nghị quốc tế Scopus / Workshop (*ACM ICAIF, IEEE Workshops, ACIIDS*) hoặc Tạp chí Q2–Q3 (*IJAIS, Finance Research Letters, IEEE Access*):** Đạt **~60–65%** (cần thêm bootstrap theo cụm, expanding window và mở rộng đối chứng sinh dữ liệu/văn bản).
> - **Tạp chí top Q1 (*DSS, ESWA, JAR, RAST*):** Đạt **~35–40%** (cần kiểm chứng sâu lỗi *as-reported* vs *restated* ở `L8`, mở rộng giai đoạn kiểm thử và đối chứng mô hình mạnh hơn).

---

## 1. Tóm tắt đối tượng và phạm vi bằng chứng

- **Đơn vị quan sát & khung kiểm định:** Doanh nghiệp–năm (`146.045` quan sát giai đoạn `1990–2014`, `964` gian lận = `0,66%`).
  - **Nhánh dữ liệu số (28 biến thô):** Train `1991–2001` (`67.166` dòng / `499` gian lận); bỏ năm đệm `2002`; Test `2003–2008` (`35.166` dòng / `261` FULL / `173` UNSEEN).
  - **Nhánh văn bản MD&A (mẫu ghép cặp `1:3` từ 1996 trở đi):** `2.528` dòng thu thập → `2.060` MD&A hợp lệ → loại `40` bản nộp trễ `>180` ngày → phân tích `2.020` dòng (Train `1.237` / `348` gian lận; Test `783` / `233` FULL / `157` UNSEEN).
- **Bản chất đóng góp:** Nghiên cứu đánh giá lại có kiểm soát (*confirmatory / methodological critique*), thiên về **kết quả âm có giá trị cảnh báo phương pháp** hơn là đề xuất thuật toán mới.
- **Lưu ý đối chiếu mã nguồn:** Một số tệp mới được liệt kê ở Phụ lục B (Bảng B.1, tr. 45) chưa có trên repo cục bộ tại mốc `e810517`. Đánh giá này dựa trên nội dung và số liệu trình bày trong bản báo cáo PDF 46 trang kết hợp hồ sơ `research-audit/`.

---

## 2. Điểm mạnh có giá trị công bố thực sự (Strengths)

Khác với đa số đề tài chỉ dừng ở việc chạy mô hình rồi khẳng định "phương pháp mới tốt hơn", bản thảo này đã sở hữu **3 phát hiện có tính khoa học cao**:

1. **Định lượng rõ rò rỉ theo thực thể (Entity / Serial-Fraud Leakage — Mục 4.3, tr. 28–29 & Mục 4.8, tr. 36–37):**
   - Chứng minh việc không xử lý gian lận kéo dài (`88/261` quan sát kiểm tra trùng mã `p_aaer` với tập huấn luyện) làm AUC bị đội **`+0,040` đến `+0,057`** (Bảng 4.2, Hình 4.3).
   - Ở nhánh văn bản (Mục 4.8, tr. 36), phát hiện **`51%` văn bản MD&A của công ty lặp năm có láng giềng FinBERT gần nhất (cosine) chính là công ty đó** (so với `~0,1%` ngẫu nhiên) — chứng minh FinBERT đang "nhận mặt công ty", tạo ra mức tăng AUC ảo `+0,029` trước khi gán lại nhãn.
2. **Thiết kế đối chứng tách nhiễu trọng số lớp (Confounder Isolation — Mục 3.6, tr. 24; Mục 4.5, tr. 32–34):**
   - Chỉ ra biến gây nhiễu ẩn thường bị bỏ qua trong văn liệu: thêm mẫu tổng hợp làm `scale_pos_weight` tự động giảm từ `167` xuống `1–9`. Đối chứng **`W-x` so với `GAN-x`** (Bảng 4.5, Hình 4.7) chứng minh phần lớn mức tăng AUC đến từ việc hạ trọng số lớp (`LightGBM` tăng từ `0,665 → 0,706` chỉ nhờ đổi trọng số), còn mẫu CTGAN không tạo cải thiện ổn định ở cùng trọng số (chỉ `1/12` phép so sánh có CI95 dương; `0/6` trên `UNSEEN`).
   - Kết hợp **SHAP (Mục 4.7, tr. 35–36, Hình 4.9)** giải thích cơ chế phía sau: 4 biến đứng đầu của `GAN-30` (`pstk`, `lt`, `ppegt`, `ivao`) trùng khít với 4 biến thô có phân phối tổng hợp lệch nặng nhất (`KS = 0,621–0,770`; tương quan hạng Spearman với Baseline chỉ `ρ = 0,06`).
3. **Kiểm soát nhiễu quy mô công ty ở phân tích văn bản (Mục 4.8, tr. 37, Bảng 4.8):**
   - Áp dụng kiểm định Mann–Whitney + hiệu chỉnh đa kiểm định Holm + kiểm soát quy mô (`log(tổng tài sản)` bậc 2), năm và gộp mỗi công ty một lần. Kết quả cho thấy 3 chỉ số Loughran–McDonald từng khác biệt có ý nghĩa (`p ≤ 0,005`: độ dài, % từ phức, % từ không chắc chắn) đều **mất ý nghĩa** sau khi loại yếu tố quy mô.

---

## 3. Các vấn đề theo mức độ nghiêm trọng (Concerns)

### 3.1. Vấn đề NGHIÊM TRỌNG (Critical — có thể dẫn tới *Reject / Major Revision*)

1. **Tự mâu thuẫn về chống rò rỉ dữ liệu (`L1` & `L2` — Mục 3.2 tr. 22, Mục 3.4 tr. 23, Mục 5.4 tr. 39):**
   - **Quan sát:** Trung vị, ngưỡng cắt `1%–99%` và `RobustScaler` vẫn tính trên **toàn bộ `1990–2014`** (`L1`). Nghiêm trọng hơn, **CTGAN chỉ được huấn luyện 1 lần *trước khi* gán nhãn `0` cho 99 dòng gian lận kéo dài** (`L2`) và không huấn luyện lại theo 5 seed.
   - **Hệ quả khoa học:** Một bài báo có luận điểm trung tâm là *"chống rò rỉ dữ liệu"* nhưng lại giữ hai nguồn rò rỉ dễ khắc phục nhất sẽ mất uy tín ngay ở vòng phản biện đầu. Riêng `L2` khiến CTGAN đã học từ 39 vụ gian lận gối đầu sang Test, nên ngay cả kết quả dương hiếm hoi (`LightGBM GAN-10` trên `FULL`, `+0,025`) cũng bị nghi ngờ do rò rỉ.
   - **Khắc phục:** Fit toàn bộ tiền xử lý chỉ trên `1991–2001`; loại 99 dòng gối đầu **trước**, rồi huấn luyện CTGAN trên `400` dòng gian lận sạch theo **5 seed độc lập**.

2. **Vi phạm giả định độc lập trong Bootstrap ghép cặp & Không đồng nhất môi trường chạy (Mục 3.7 tr. 24, Mục 3.9 tr. 26, Bảng 4.5 tr. 33):**
   - **Quan sát:**
     - Bootstrap ở Mục 3.7 lấy mẫu có hoàn lại theo **từng dòng công ty–năm**, bỏ qua phụ thuộc giữa nhiều năm liên tiếp của cùng một công ty (`gvkey`).
     - Mục 3.9 ghi nhận `step3b/3c/3d` chạy trên **Linux (Python 3.10, XGBoost 3.2.0, sklearn 1.7.2)** còn `step3e` (`W-x`) và nhánh văn bản chạy trên **Windows (Python 3.9, XGBoost 2.1.4, sklearn 1.6.1)**, khiến cùng mô hình `XGBoost Baseline` cho hai số khác nhau (`0,694` ở Bảng 4.3 vs `0,695` ở Bảng 4.5).
   - **Hệ quả khoa học:** Bootstrap theo dòng tạo **khoảng tin cậy hẹp giả tạo (*anti-conservative CI*)** — các kết quả sát biên `0` (như `CI95 [+0,002; +0,027]` của `LightGBM GAN-10`) có thể không còn ý nghĩa khi lấy mẫu theo cụm công ty. Hai môi trường thư viện khác nhau làm giảm tính tái lập.
   - **Khắc phục:** Chạy lại toàn bộ trên **1 môi trường cố định duy nhất**, đổi sang **Clustered Paired Bootstrap theo `gvkey`**, và áp dụng hiệu chỉnh đa kiểm định (Holm / Benjamini–Hochberg) cho 12 phép so sánh ở Bảng 4.5.

3. **Chỉ đánh giá trên một cửa sổ thời gian tĩnh duy nhất (`L4` — Mục 3.6, tr. 24):**
   - **Quan sát:** Nghiên cứu gốc Bao et al. (2020) dùng **cửa sổ mở rộng theo từng năm kiểm tra** (*expanding window*: train `1991..t-2`, test năm `t`), trong khi báo cáo chỉ train 1 lần trên `1991–2001` (trước đạo luật SOX 2002) và test cố định trên `2003–2008` (sau SOX), không có tập validation chọn siêu tham số/trọng số lớp.
   - **Hệ quả khoa học:** Phản biện sẽ chất vấn liệu kết luận *"hạ `scale_pos_weight` vượt CTGAN"* có bền vững qua các giai đoạn khác nhau hay chỉ là đặc thù của cú sốc phân phối hậu-SOX 2002 (Hình 4.1).
   - **Khắc phục:** Bổ sung đánh giá **expanding-window** (tối thiểu cho `RUSBoost` vs `W-x` vs `GAN-x`) và chọn `scale_pos_weight` trên năm validation riêng (ví dụ `2000–2001`).

---

### 3.2. Vấn đề QUAN TRỌNG (Important — ảnh hưởng sức thuyết phục và phạm vi kết luận)

4. **Thiếu trích dẫn các công trình sát sườn nhất trong Tổng quan tài liệu (Mục 2.2, Bảng 2.1, tr. 12–13 & tr. 41–43):**
   - Dù [LITERATURE_GAP.md](LITERATURE_GAP.md) đã chỉ ra **Fukas, Menzel & Thomas (2022)** (*Wirtschaftsinformatik 2022*) — bài đã thử CTGAN + XGBoost trên đúng dữ liệu Bao et al. (2020) giai đoạn `1991–2008` và cũng ghi nhận kết luận âm — **báo cáo PDF hiện tại hoàn toàn không trích dẫn bài này**.
   - Ngoài ra còn thiếu các công trình then chốt về văn bản 10-K/MD&A như **Craja, Kim & Lessmann (2020, *Decision Support Systems*)** và **Brown, Crowley & Elliott (2020, *Journal of Accounting Research*)**.
   - **Khắc phục:** Bổ sung trực tiếp các nguồn này vào Mục 2.2, Bảng 2.1 và Mục 2.9 để định vị rõ điểm mới của nhóm (bóc tách `W-x`, SHAP phát hiện dấu vết dữ liệu giả, kiểm soát rò rỉ FinBERT `51%`, kiểm soát quy mô công ty ở LM).

5. **Rủi ro ngụy biện "không thấy hiệu quả = không có hiệu quả" (*Absence of Evidence ≠ Evidence of Absence*):**
   - **Nhánh CTGAN:** Chỉ thử 1 bộ sinh duy nhất với cấu hình mặc định (`batch_size = 500` trên `400–499` mẫu gian lận, tức **1 batch/epoch**, không điều kiện rời rạc — Mục 2.4.3). Cần thu hẹp phát biểu hoặc thử điều chỉnh `batch_size` nhỏ hơn (`50–100`) và bổ sung ít nhất 1 bộ sinh mạnh cho dữ liệu nhỏ (ví dụ **TVAE**).
   - **Nhánh MD&A (`L6`, tr. 25 & 39):**
     - Mẫu ghép cặp `1:3` (tỷ lệ gian lận `29,8%`) làm biến đổi mạnh phân phối nền so với bài toán gốc (`0,74%`), nên không thể đánh giá trực tiếp `P@1%` / `NDCG@1%`.
     - Tỷ lệ thu được văn bản chênh `17,5` điểm phần trăm (`94,6%` gian lận vs `77,1%` không gian lận — *selection bias* gắn với quy mô và loại hồ sơ 10-K vs 20-F).
     - Dùng `yiyanghkust/finbert-tone` đóng băng (huấn luyện cho sắc thái 3 lớp trên câu ngắn), cắt cứng 8 đoạn đầu (chỉ đọc trung vị `48%` số token, `17%` đọc trọn) và PCA không giám sát 50 chiều. Cần tránh kết luận *"MD&A không có thông tin"*; nên giới hạn ở *"biểu diễn FinBERT đóng băng 8 đoạn đầu + PCA không giám sát trên mẫu ghép cặp chưa bổ sung tín hiệu có ý nghĩa"*, hoặc thử thêm đặc trưng **thay đổi văn bản theo năm (`ΔMD&A`)** / encoder ngữ cảnh dài.

6. **Phát hiện đắt giá nhưng chưa khai thác hết (`L8`, tr. 39):**
   - Báo cáo phát hiện **`7,9%` quan sát gian lận (so với `1,0%` không gian lận)** trong mẫu văn bản không khớp số liệu trên 10-K gốc (dấu hiệu **Compustat chứa số liệu đã điều chỉnh lại sau restatement** — một nguồn rò rỉ nằm ngay trong bộ dữ liệu benchmark chuẩn).
   - Nếu kiểm chứng có hệ thống phát hiện này trên diện rộng (*as-reported* vs *restated*), đây có thể trở thành đóng góp nổi bật ở tầm tạp chí Q1/Q2.

---

### 3.3. Vấn đề NHỎ (Minor)

- **Đồng bộ mã nguồn tái lập:** Đẩy đầy đủ các tệp nêu ở Phụ lục B (`step3b`–`step3e`, `multimodal/build_matched_sample.py`, `check_filings.py`, `step6b_text_coverage.py`, `step7d_serial_check.py`, `step8_lm_features.py`, `generate_charts_v2.py`) lên một nhánh/tag thống nhất trên GitHub.
- **Bổ sung `NDCG@1%`:** Là thước đo xếp hạng chính của Bao et al. (2020), nên thêm vào Bảng 4.3 và Bảng 4.5 để đối chiếu trực tiếp với văn liệu kế toán.
- **Giữ nguyên các tệp đối chứng:** Đảm bảo lưu mã phiên bản và seed cố định để người phản biện có thể tái lập 100% số liệu từng bảng.

---

## 4. Lộ trình khuyến nghị theo mục tiêu công bố

| Mục tiêu công bố | Khả năng hiện tại | Việc bắt buộc phải làm trước khi nộp | Thời gian ước tính |
| :--- | :---: | :--- | :---: |
| **Hội nghị SV / NCKH cấp trường, Hội nghị trong nước (FAIR, RIVF, KSE, NICS)** | **~80–85%** (Rất khả thi) | Sửa **`L1`** (fit tiền xử lý trên Train) + **`L2`** (train lại CTGAN 5 seed sau lọc `p_aaer`); chạy lại trên **1 môi trường duy nhất**; bổ sung trích dẫn **Fukas et al. (2022)**, **Craja et al. (2020)**, **Brown et al. (2020)**; đồng bộ mã nguồn GitHub. | **3–5 ngày** |
| **Hội nghị quốc tế Scopus / Workshop (*ACM ICAIF, IEEE Workshops, ACIIDS*) hoặc Tạp chí Q2–Q3 (*IJAIS, Finance Research Letters, IEEE Access*)** | **~60–65%** (Khả thi) | Hoàn thành mục trên + **(1)** đổi sang **Cluster Bootstrap theo `gvkey`** + hiệu chỉnh Holm/BH; **(2)** chạy **expanding-window** kiểu Bao et al. (2020) và chọn `scale_pos_weight` trên validation; **(3)** chỉnh `batch_size` CTGAN + thêm 1 bộ sinh (**TVAE**); **(4)** bổ sung đặc trưng **`ΔMD&A`** hoặc encoder dài hơn (hoặc thu hẹp chặt phát biểu nhánh văn bản); **(5)** định vị bài báo rõ là *"Methodological Pitfalls in Evaluating Synthetic Data and 10-K Text for Accounting Fraud Detection"*. | **2–4 tuần** |
| **Tạp chí top Q1 (*DSS, ESWA, JAR, RAST*)** | **~35–40%** (Chưa đủ) | Toàn bộ mục trên + kiểm chứng sâu **`L8`** (so sánh số liệu *as-reported* từ 10-K gốc với Compustat *restated*), kiểm thử thêm giai đoạn ngoài `2003–2008`, và đối chứng mô hình ngôn ngữ lớn (LLM) hoặc fine-tune end-to-end. | **2–3 tháng** |

---

## 5. Kết luận tổng thể

Dự án đã **vượt xa mức đồ án thông thường** nhờ tư duy phản biện định lượng sắc bén: phát hiện rò rỉ theo thực thể ở cả dữ liệu bảng (`+0,040–0,057` AUC) lẫn FinBERT (`51%` tự khớp công ty), bóc tách biến nhiễu trọng số lớp bằng `W-x`, kiểm soát quy mô công ty cho từ điển Loughran–McDonald, và dùng SHAP chứng minh mô hình `GAN-30` bám vào dấu vết dữ liệu tổng hợp.

**Hành động ưu tiên ngay lúc này** để biến bản thảo thành bài báo vững chắc cho hội nghị quốc tế Scopus hoặc tạp chí Q2–Q3:
1. Vá dứt điểm **`L1`** và **`L2`** (train lại CTGAN 5 seed sau lọc `p_aaer`).
2. Chạy lại toàn bộ thực nghiệm trên **một môi trường cố định duy nhất** và đồng bộ lên GitHub.
3. Đổi bootstrap ghép cặp sang **Clustered Bootstrap theo `gvkey`** kèm hiệu chỉnh đa kiểm định.
4. Trích dẫn và đối chiếu trực tiếp với **Fukas et al. (2022)**, **Craja et al. (2020)** và **Brown et al. (2020)**.
5. Bổ sung kiểm tra **`expanding-window`** theo đúng giao thức Bao et al. (2020) và thước đo **`NDCG@1%`**.

---

## Tài liệu tham chiếu cốt lõi cần bổ sung / đối chiếu

- Bao, Y., Ke, B., Li, B., Yu, Y. J., & Zhang, J. (2020). Detecting accounting fraud in publicly traded U.S. firms using a machine learning approach. *Journal of Accounting Research, 58*(1), 199–235.
- Brown, N. C., Crowley, R. M., & Elliott, W. B. (2020). What are you saying? Using topic to detect financial misreporting. *Journal of Accounting Research, 58*(1), 237–291.
- Craja, P., Kim, A., & Lessmann, S. (2020). Deep learning for detecting financial statement fraud. *Decision Support Systems, 139*, 113421.
- Fukas, P., Menzel, L., & Thomas, O. (2022). Augmenting data with generative adversarial networks to improve machine learning-based fraud detection. *Wirtschaftsinformatik 2022 Proceedings*, Article 4.
- Xu, L., Skoularidou, M., Cuesta-Infante, A., & Veeramachaneni, K. (2019). Modeling tabular data using conditional GAN. *Advances in Neural Information Processing Systems, 32*.
