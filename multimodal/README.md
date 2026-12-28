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
    ├── build_matched_sample.py     (chọn mẫu ghép cặp)
    ├── step5_fetch_10k_text.py     (tải 10-K, trích MD&A và thuyết minh)
    ├── step6_text_embeddings.py    (FinBERT)
    ├── step7b … step7f, step8      (chấm mô hình)
    ├── outputs/
    ├── raw_cache/                  (10-K gốc tải từ SEC, không đưa lên git)
    ├── text_cache_v2/              (đoạn MD&A trích từ raw_cache)
    └── notes_cache_v2/             (báo cáo tài chính, thuyết minh, báo cáo kiểm toán)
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
3. **Step 7 cũ (`step7_multimodal_fusion.py`) đã bỏ:**
   - Bản đó chấm trên toàn bộ test và đưa cờ `text_available` vào mô hình. Mẫu lấy mọi ca gian lận nhưng chỉ một phần nhỏ dòng thường, nên riêng cờ này đã gần như lộ nhãn. Bỏ cờ cũng không đủ, vì dòng không có văn bản vẫn mang vector 0. `step7b_matched_fusion.py` thay thế: chỉ học và chấm trên các dòng có văn bản.
4. **Khoảng tin cậy (step3b–3e, step7b–7f, step8)** rút bootstrap theo **công ty**, không theo dòng, vì các năm của một công ty thường thuộc cùng một vụ gian lận.

## Trước khi chạy

1. Chạy `step1_data_processing.py`, `step2_ctgan.py` và `step3_model_comparison.py` ở thư mục gốc trước để tạo đủ `outputs/` (nhánh văn bản chỉ cần `scaler.pkl`; step3b–3e cần thêm `train_raw.csv`, `synthetic_fraud_samples.csv`, `X_test.npy`, `y_test.npy`).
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
export SEC_USER_AGENT="Ho Ten email@that.com"      # PowerShell: $env:SEC_USER_AGENT = "..."
python multimodal/build_matched_sample.py           # chỉ khi muốn tạo lại mẫu
python multimodal/step5_fetch_10k_text.py --limit 50    # chạy thử 50 dòng trước
python multimodal/step5_fetch_10k_text.py           # toàn bộ mẫu
python multimodal/step6_text_embeddings.py          # nên có GPU
python multimodal/check_filings.py                  # đối chiếu số liệu dataset với 10-K: đúng công ty, đúng năm
python multimodal/step6b_text_coverage.py           # FinBERT đọc được bao nhiêu phần mỗi MD&A
python multimodal/step7b_matched_fusion.py          # A (số) / B (số + văn bản) / C (văn bản), 1 seed
python multimodal/step7c_robustness_shap.py         # như trên với 5 seed, kèm SHAP
python multimodal/step7d_serial_check.py            # xử lý gian lận kéo dài, thêm mốc A_full — kết quả chính của báo cáo
python multimodal/step7e_rolling_text.py            # chấm từng năm 2000–2008: TF-IDF, thuyết minh, đối chứng quy mô công ty
python multimodal/step5_fetch_10k_text.py --holdout # mẫu holdout_sample.csv: 2002 và 2009–2014
python multimodal/step7e_rolling_text.py --holdout  # lặp lại phép kiểm trên mẫu holdout
python multimodal/step7f_pu_learning.py             # học Positive-Unlabeled, chỉ dùng số liệu, 2000–2014
python multimodal/step8_lm_features.py              # chỉ số Loughran–McDonald (cần pip install pysentiment2)
python generate_charts_v2.py fig8 fig11             # vẽ lại hai hình của nhánh văn bản
```

Kết quả nằm trong `outputs/v2/`: `rolling_text.csv`, `rolling_text_holdout.csv` và `pu_learning.csv` chạy trên máy Windows, các tệp chấm mô hình khác chạy trên Colab (`moi_truong_colab.txt`). Bộ dữ liệu và kịch bản thử nghiệm ghi ở mục 2 và 3 của `Bao_cao_so_bo_Multimodal_IE105.docx`. Step 5 không tải lại hồ sơ đã có trong `raw_cache/`: chạy lại chỉ để trích lại văn bản.

Kiểm tra code sau khi sửa (không cần mạng, không cần dữ liệu, chưa tới một phút):

```bash
python -m unittest discover tests
```

## Lưu ý khi viết báo cáo

- Cùng seed mà khác máy thì AUC vẫn lệch vài phần nghìn: XGBoost chọn mẫu con theo từng luồng, nên đổi số luồng là đổi kết quả, và Colab (Linux) với Windows cũng ra số khác nhau. Step 3e, 7e và 7f đã cố định số luồng; step 7e chạy lại trên cùng máy ra đúng số cũ.
- 10-K nộp quá trễ thường đã nói thẳng về việc điều chỉnh số liệu hoặc điều tra nội bộ, tức là làm lộ nhãn gian lận. `step7b_matched_fusion.py` và các bước sau bỏ những báo cáo nộp trễ hơn 180 ngày.
- Khi so B với A, nhớ đọc thêm cột so với `A_full` trong `serial_check.csv`: A chỉ được học hơn một nghìn dòng có văn bản, còn mô hình số có thể học toàn bộ 67.166 dòng train.
- Trong `rolling_text.csv`, đọc mức tăng của văn bản trên nền `số liệu + tổng tài sản`. Công ty gian lận trong mẫu lớn hơn hẳn nhóm đối chứng, nên mức tăng trên nền `số liệu` có thể chỉ do quy mô.
- Mẫu holdout gồm mọi ca gian lận của 2002 và 2009–2014 (189) và 567 đối chứng chọn trong các công ty có mã CIK. Danh sách hồ sơ được tra bằng bảng CIK cũ (`identifiers.csv`), chưa tra lại bằng `gvkey_cik_crosswalk.csv`: 212 dòng ghi `no_10k_for_fyear` có thể tìm thêm được. Muốn tra lại thì xóa các dòng đó khỏi `fetch_index_holdout.csv` rồi chạy step 5 `--holdout` có mạng.
- Coverage văn bản sẽ không đạt 100% vì EDGAR mới bắt buộc nộp điện tử từ khoảng năm 1996 (giai đoạn 1991–1995 thiếu nhiều hơn). Hãy dùng bảng tỷ lệ `ok` theo năm do Step 5 in ra để phân tích trong phần **Data Limitations**.
