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
    └── text_cache/
```

## Những lỗi đã được khắc phục trong nhánh Multimodal

1. **Step 5 (`step5_fetch_10k_text.py`)**:
   - **Chống look-ahead leakage & lệch năm tài chính:** Loại bỏ các bản sửa đổi `10-K/A` (chỉ nhận bản gốc `10-K`, `10-K405`, `10-KSB`, `10KSB`, `10-KT`) và quy đổi `reportDate` theo chuẩn Compustat (`month <= 5 -> year - 1`) kèm chọn bản nộp sớm nhất thay vì khớp nhầm sang năm `fyear + 1`.
   - **Phân trang lịch sử SEC EDGAR:** Tự động duyệt thêm `filings.files` khi hồ sơ 1991–2008 không còn nằm trong `filings.recent`.
   - **Trích xuất MD&A an toàn với Mục lục:** Dùng `finditer` chọn đoạn khớp dài nhất (>= 1,000 ký tự, hỗ trợ thêm Item 6 cho 10-KSB) và lưu `extract_mode` (`mda_matched` / `fallback` / `cached`) vào `fetch_index.csv`.
   - **Resume & Retry:** Kiểm tra `SEC_USER_AGENT` trước khi chạy, sử dụng `requests.Session` với retry/backoff (429/5xx), tái sử dụng `text_cache/*.txt` và lưu checkpoint định kỳ mỗi 50 dòng.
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
   - `identifiers.csv` (khớp `gvkey` ↔ `CIK`, cần cho Step 5)
3. Mở `multimodal/step5_fetch_10k_text.py`, sửa `SEC_USER_AGENT` thành tên và email thật của bạn — SEC trả HTTP 403 nếu dùng giá trị mặc định.
4. Cài thư viện cần thiết:
   ```
   pip install requests beautifulsoup4 lxml transformers torch scikit-learn xgboost matplotlib pandas numpy
   ```

## Chạy theo thứ tự

```bash
cd multimodal
python step5_fetch_10k_text.py      # chậm — nên đặt LIMIT_ROWS = 50 để test trước
python step6_text_embeddings.py
python step7_multimodal_fusion.py
```

## Lưu ý khi viết báo cáo

- Coverage văn bản sẽ không đạt 100% vì EDGAR mới bắt buộc nộp điện tử từ khoảng năm 1996 (giai đoạn 1991–1995 thiếu nhiều hơn). Hãy dùng bảng tỷ lệ `ok` theo năm do Step 5 in ra và bảng `comparison_text_subset.csv` do Step 7 xuất ra để phân tích trong phần **Data Limitations** và **Ablation Study**.
