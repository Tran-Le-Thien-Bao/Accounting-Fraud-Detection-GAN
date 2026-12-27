# Nhánh Multimodal — IE105 Fraud Detection

Mở rộng đề tài gốc (GAN-augmented tabular fraud detection) bằng cách thêm
modality văn bản: **MD&A (Item 7)** trích từ báo cáo 10-K trên SEC EDGAR,
khớp với đúng các công ty/năm tài chính trong `data_FraudDetection_JAR2020.csv`.

## Cấu trúc thư mục

Các file của nhánh Multimodal đã được đặt gọn trong `multimodal/` ngang cấp
với `step1_data_processing.py` (không làm thay đổi code gốc của repo):

```
Accounting-Fraud-Detection-GAN/
├── step1_data_processing.py        (code gốc của nhóm)
├── step2_ctgan.py                  (code gốc của nhóm)
├── step3_model_comparison.py       (code gốc của nhóm)
├── step4_shap.py                   (code gốc của nhóm)
├── outputs/                        (do step1-4 tạo ra)
└── multimodal/                     ← thư mục này
    ├── README.md
    ├── step5_fetch_10k_text.py
    ├── step6_text_embeddings.py
    ├── step7_multimodal_fusion.py
    ├── outputs/
    ├── raw_cache/                  (10-K gốc tải từ SEC, không đưa lên git)
    └── text_cache_v2/              (đoạn MD&A trích từ raw_cache)
```

## Những lỗi đã được khắc phục trong nhánh Multimodal

1. **Step 5 (`step5_fetch_10k_text.py`)**:
   - **Chống look-ahead leakage & lệch năm tài chính:** Loại bỏ các bản sửa đổi `10-K/A` (chỉ nhận bản gốc `10-K`, `10-K405`, `10-KSB`, `10KSB`, `10-KT`) và quy đổi `reportDate` theo chuẩn Compustat (`month <= 5 -> year - 1`) kèm chọn bản nộp sớm nhất thay vì khớp nhầm sang năm `fyear + 1`.
   - **Phân trang lịch sử SEC EDGAR:** Tự động duyệt thêm `filings.files` khi hồ sơ 1991–2008 không còn nằm trong `filings.recent`.
   - **Lấy đúng tài liệu 10-K:** Tải trọn hồ sơ `{accession}.txt` rồi giữ phần 10-K và phụ lục EX-13. Không ghép URL từ `primaryDocument`, vì trường này rỗng ở hồ sơ trước ~2001 và URL sẽ trỏ vào trang liệt kê thư mục.
   - **Chọn đúng công ty:** Một `gvkey` có thể gắn với nhiều CIK (sáp nhập, tách công ty) và bảng CIK có vài liên kết sai thời kỳ. Chỉ một CIK có hiệu lực lúc nộp 10-K thì dùng luôn; còn lại phải đối chiếu 16 số liệu của dataset với 10-K, không khớp thì ghi `cik_mismatch`.
   - **Chọn đúng năm khi hồ sơ SEC ghi sai ngày:** Vài hồ sơ ghi ngày nộp vào ô ngày kết thúc năm tài chính, hoặc ghi nhầm sang năm trước. Step 5 tính lại năm cho các hồ sơ này.
   - **Trích xuất MD&A theo tiêu đề:** Lấy đoạn dài nhất (>= 1,000 ký tự) từ tiêu đề MD&A tới tiêu đề mục kế tiếp, kể cả Item 6 của 10-KSB và MD&A nằm trong EX-13. `extract_mode` (`item7` / `ex13` / `title` / `exhibit` / `review`, giải thích trong `extract_mda`) được lưu vào `fetch_index_v2.csv`. Không tìm thấy thì ghi `no_mda`, không thay bằng đoạn văn bản khác. Công ty nộp lại nguyên văn MD&A của năm trước thì ghi `repeated_mda`.
   - **Resume & Retry:** Lỗi mạng/5xx được thử lại và ghi là lỗi tạm thời; bị SEC chặn (429/403) thì dừng hẳn. 10-K gốc nằm trong `raw_cache/` nên sửa cách trích không phải tải lại.
2. **Step 6 (`step6_text_embeddings.py`)**:
   - **Batched FinBERT + Attention-Masked Mean Pooling:** Gom chunk thành mini-batch (`BATCH_SIZE = 16`) và tính trung bình có che token padding theo `attention_mask`.
   - **Sửa cờ `text_available` & Checkpoint:** Chỉ đánh dấu `text_available = 1` khi văn bản thực sự sinh được embedding khác rỗng, khử trùng lặp `(gvkey, fyear)` và lưu checkpoint định kỳ mỗi 500 dòng.
3. **Step 7 (`step7_multimodal_fusion.py`)**:
   - **PCA Zero-Reset:** Sau khi fit PCA trên các dòng train có text thật, ép các dòng `text_available == 0` về `0.0` (tránh bị lệch hằng số `-pca.mean_`).
   - **Kịch bản C2 (`Multimodal + GAN`) bằng Logit Late Fusion:** Do `step2_ctgan.py` gốc shuffle `train_augmented.csv` và không giữ `gvkey`/`fyear`, Step 7 kết hợp nhánh Tabular-GAN và nhánh Multimodal trong không gian logit cho các mẫu có 10-K (tránh gán sai dòng và tránh bẫy shortcut `text_available = 0` trên dữ liệu tổng hợp).
   - **Nâng cấp `GatedFusionNet`:** Thêm `LayerNorm`, mask `gate_logits` của nhánh text về `-1e9` khi `text_available == 0`, huấn luyện mini-batch với `DataLoader`, chia validation theo thời gian (`fyear >= 2000`) và `early stopping`.
   - **Chuẩn đánh giá JAR 2020 & biểu đồ:** Bổ sung `NDCG@1%`, `Sens@1%`, xuất thêm bảng đánh giá riêng trên tập con có 10-K (`comparison_text_subset.csv`) và map màu động theo tên `Dataset` ở `chart9_multimodal_comparison.png`.

## Trước khi chạy

1. Chạy `step1_data_processing.py`, `step2_ctgan.py` và `step3_model_comparison.py` ở thư mục gốc trước để tạo đủ `outputs/X_test.npy`, `outputs/y_test.npy`, `outputs/scaler.pkl`, `outputs/train_raw.csv`, `outputs/train_augmented.csv` (và `comparison_results.csv` / `proba_*.npy`).
2. Tải 2 file từ https://github.com/JarFraud/FraudDetection đặt vào **thư mục gốc** (ngang cấp `step1_data_processing.py`):
   - `data_FraudDetection_JAR2020.csv`
   - `identifiers.csv` (chỉ cần cho Step 5 khi không có `multimodal/outputs/gvkey_cik_crosswalk.csv`, và phải có cột CIK)
3. Khai báo tên và email thật của bạn qua biến môi trường `SEC_USER_AGENT` (SEC bắt buộc). Không ghi thẳng vào code để tránh đẩy email lên git.
4. Cài thư viện cần thiết:
   ```
   pip install requests transformers torch scikit-learn xgboost matplotlib pandas numpy
   ```

## Chạy theo thứ tự

```bash
cd multimodal
export SEC_USER_AGENT="Ho Ten email@that.com"      # PowerShell: $env:SEC_USER_AGENT = "..."
python step5_fetch_10k_text.py --limit 50           # chạy thử 50 dòng trước
python step5_fetch_10k_text.py                      # toàn bộ mẫu
python step6_text_embeddings.py
python step7_multimodal_fusion.py
```

Các bước dùng cho số liệu trong báo cáo (chạy sau Step 5 và Step 6, kết quả nằm trong `outputs/v2/`):

```bash
python check_filings.py             # đối chiếu số liệu dataset với 10-K: đúng công ty, đúng năm
python step6b_text_coverage.py      # FinBERT đọc được bao nhiêu phần mỗi MD&A
python step7b_matched_fusion.py     # A (số) / B (số + văn bản) / C (văn bản), 1 seed
python step7c_robustness_shap.py    # như trên với 5 seed, kèm SHAP
python step7d_serial_check.py       # xử lý gian lận kéo dài — kết quả chính của báo cáo
python step8_lm_features.py         # chỉ số Loughran–McDonald (cần pip install pysentiment2)
```

## Lưu ý khi viết báo cáo

- 10-K nộp quá trễ thường đã nói thẳng về việc điều chỉnh số liệu hoặc điều tra nội bộ, tức là làm lộ nhãn gian lận. `step7b_matched_fusion.py` bỏ các báo cáo nộp trễ hơn 180 ngày; `step7_multimodal_fusion.py` chưa có bước lọc này.
- Kết quả của Step 6 và các bước sau nằm trong `outputs/v2/`. Các file kết quả ngay trong `outputs/` tính trên văn bản do bản Step 5 cũ tải (dính lỗi `primaryDocument` nêu trên), chỉ giữ để đối chiếu.
- Coverage văn bản sẽ không đạt 100% vì EDGAR mới bắt buộc nộp điện tử từ khoảng năm 1996 (giai đoạn 1991–1995 thiếu nhiều hơn). Hãy dùng bảng tỷ lệ `ok` theo năm do Step 5 in ra và bảng `comparison_text_subset.csv` do Step 7 xuất ra để phân tích trong phần **Data Limitations** và **Ablation Study**.
