# CLAUDE.md — Context cho Claude Code

> File này giúp Claude Code hiểu toàn bộ bối cảnh dự án và tiếp tục từ đúng nơi đã dừng.

---

## Tổng quan đề tài

**Tên:** Financial Transaction Fraud Detection (IE105)
**Nguồn gốc:** Dựa trên paper *Bao et al. (2020) — Detecting Accounting Fraud in Publicly Traded U.S. Firms Using a Machine Learning Approach*, Journal of Accounting Research.
**Dataset:** `data_FraudDetection_JAR2020.csv` — 146,045 dòng, 46 cột, giai đoạn 1990–2014.

### Thống kê dataset gốc
- Tổng mẫu: 146,045
- Fraud (misstate=1): 964 (0.66%) ← **cực kỳ mất cân bằng**
- Non-fraud (misstate=0): 145,081
- 28 biến kế toán thô (KHÔNG có null)
- 14 financial ratios (có null → fill median)

---

## Hướng mở rộng được thầy yêu cầu

Thầy (giảng viên hướng dẫn) đã xác nhận pipeline như sau:

```
[1] Chạy mô hình trên dataset cũ (baseline)
         ↓
[2] Dùng GAN tạo dataset mới từ dataset cũ (giải quyết imbalance)
         ↓
[3] Huấn luyện lại mô hình trên dataset mới
         ↓
[4] So sánh kết quả → đây là contribution của đề tài
```

**Lý do dùng GAN thay vì SMOTE/RUSBoost:**
Dataset fraud chỉ có 0.66% → RUSBoost (paper gốc) xử lý bằng cách bỏ bớt mẫu non-fraud → mất thông tin. GAN (CTGAN) sinh thêm mẫu fraud tổng hợp có phân phối gần thật → không mất dữ liệu gốc.

---

## Cấu trúc file

```
FraudDetection/
├── data_FraudDetection_JAR2020.csv     ← Dataset gốc
├── requirements.txt                    ← Thư viện cần cài
├── start.bat                           ← Menu chạy project (Windows)
├── CLAUDE.md                           ← File này
│
├── step1_data_processing.py            ← EDA + preprocessing + baseline
├── step2_ctgan.py                      ← Train CTGAN + sinh fraud samples
├── step3_model_comparison.py           ← So sánh baseline vs GAN-augmented
├── step4_shap.py                       ← [CHƯA TẠO] SHAP explainability
├── generate_charts.py                  ← Vẽ lại toàn bộ charts đẹp
│
├── outputs/                            ← Kết quả (tự sinh ra khi chạy)
│   ├── scaler.pkl                      ← {'scaler': RobustScaler, 'medians': Series}
│   ├── train_raw.csv                   ← Training data (raw, 1991–2001)
│   ├── train_augmented.csv             ← Training data sau GAN (50% fraud ratio)
│   ├── fraud_samples_for_gan.csv       ← Chỉ mẫu fraud (input CTGAN)
│   ├── X_train.npy / y_train.npy      ← Train arrays (scaled)
│   ├── X_test.npy  / y_test.npy       ← Test arrays (scaled, 2003–2008)
│   ├── baseline_rusboost.pkl           ← Baseline RUSBoost model
│   ├── baseline_xgb.pkl                ← Baseline XGBoost model
│   ├── baseline_lgbm.pkl               ← Baseline LightGBM model
│   ├── baseline_metrics.csv            ← AUC baseline (trước GAN)
│   ├── ctgan_model.pkl                 ← CTGAN đã train (300 epochs)
│   ├── synthetic_fraud_samples.csv     ← Fraud samples do GAN sinh ra
│   ├── ctgan_quality_check.csv         ← So sánh real vs synthetic
│   ├── model_rusboost_gan.pkl          ← RUSBoost sau GAN
│   ├── model_xgboost_gan.pkl           ← XGBoost sau GAN
│   ├── model_lightgbm_gan.pkl          ← LightGBM sau GAN
│   ├── proba_{model}_{baseline|gan}.npy ← Probability arrays cho charting
│   ├── comparison_results.csv          ← Bảng AUC so sánh đầy đủ
│   └── chart*.png                      ← 8 charts đã vẽ lại đẹp
│
└── web_app/
    ├── app.py                          ← FastAPI backend (cần cập nhật)
    ├── model.pkl                       ← Model hiện tại (RUSBoost cũ)
    ├── requirements.txt
    ├── start.bat
    └── static/                         ← Frontend HTML/CSS/JS
```

---

## Features

### 28 biến kế toán thô (FEATURES_28)
`act, ap, at, ceq, che, cogs, csho, dlc, dltis, dltt, dp, ib, invt, ivao, ivst, lct, lt, ni, ppegt, pstk, re, rect, sale, sstk, txp, txt, xint, prcc_f`

### 14 financial ratios (FEATURES_14)
`dch_wc, ch_rsst, dch_rec, dch_inv, soft_assets, ch_cs, ch_cm, ch_roa, issue, bm, dpi, reoa, EBIT, ch_fcf`

### ALL_FEATURES = FEATURES_28 + FEATURES_14 (42 features tổng cộng)

### Target
`misstate` — 1=fraud, 0=non-fraud

---

## Train/Test split

| Split | Năm | Ghi chú |
|-------|-----|---------|
| Train | 1991–2001 | Giữ nguyên theo paper gốc |
| (Gap) | 2002 | Bỏ qua (transition year) |
| Test  | 2003–2008 | Holdout cố định — KHÔNG được thay đổi |

---

## Kết quả thực nghiệm đã có

### Baseline vs GAN-augmented (comparison_results.csv)

| Model    | AUC Baseline | AUC GAN | Cải thiện | AP Baseline | AP GAN |
|----------|-------------|---------|-----------|------------|--------|
| RUSBoost | 0.7417      | 0.7385  | -0.43%    | 0.0198     | 0.0272 |
| XGBoost  | 0.7151      | 0.7455  | **+4.25%**| 0.0208     | 0.0340 |
| LightGBM | 0.7156      | 0.7431  | **+3.84%**| 0.0189     | 0.0271 |

**Nhận xét:** XGBoost GAN-augmented là mô hình tốt nhất (AUC=0.7455).
Average Precision tăng đáng kể (~37-63%) → quan trọng hơn với imbalanced data.
RUSBoost giảm nhẹ vì nó đã tự xử lý imbalance nội bộ, GAN ít ảnh hưởng.

### CTGAN Quality (ctgan_quality_check.csv)
- **Tốt:** soft_assets (13.9%), sale (18%), at (19.8%)
- **Trung bình:** act (44%), ch_rsst (62%)
- **Kém:** dch_rec (87%), ni (126%), reoa (283%), EBIT (451%)
- CTGAN học tốt các biến tổng hợp lớn, kém với financial ratios phức tạp
- Nguyên nhân: chỉ có 964 mẫu fraud để học — quá ít cho các biến phân phối phức tạp

### GAN Fraud Ratio
- Hiện tại dùng **50%** (đã thay đổi từ 30% trước đó)
- Vùng tối ưu theo lý thuyết: **15–30%** (tránh mismatch với test set 1% fraud)
- Có thể thử nghiệm so sánh 10%, 30%, 50% để phân tích sensitivity

---

## Tiến độ hiện tại

- [x] **Step 1** — `step1_data_processing.py` — HOÀN THÀNH
- [x] **Step 2** — `step2_ctgan.py` — HOÀN THÀNH (TARGET_FRAUD_RATIO=0.5)
- [x] **Step 3** — `step3_model_comparison.py` — HOÀN THÀNH
- [x] **Charts** — `generate_charts.py` — HOÀN THÀNH (8 charts)
- [ ] **Step 4** — `step4_shap.py` — **CHƯA LÀM** ← ƯU TIÊN 1
- [ ] **Step 5** — Cập nhật `web_app/app.py` — **CHƯA LÀM** ← ƯU TIÊN 2

---

## Việc cần làm tiếp theo

### ƯU TIÊN 1 — Tạo `step4_shap.py`

```python
# Spec đầy đủ:
# 1. Load model tốt nhất: outputs/model_xgboost_gan.pkl (AUC=0.7455)
# 2. Load scaler: outputs/scaler.pkl → saved['scaler'], saved['medians']
# 3. Load test set: outputs/X_test.npy, outputs/y_test.npy
# 4. Dùng shap.TreeExplainer (XGBoost là tree-based)
# 5. Tính shap_values = explainer.shap_values(X_test)
# 6. Vẽ các plots sau và lưu vào outputs/:
#    - shap_summary_bar.png     → feature importance tổng thể
#    - shap_beeswarm.png        → phân phối SHAP theo từng feature
#    - shap_waterfall_fraud.png → giải thích 1 mẫu fraud cụ thể
#    - shap_waterfall_normal.png→ giải thích 1 mẫu non-fraud
# 7. Lưu top 10 features theo SHAP vào outputs/shap_top_features.csv
# 8. Lưu explainer vào outputs/shap_explainer.pkl để web app dùng

# Feature names cần truyền vào:
FEATURE_NAMES = ['act','ap','at','ceq','che','cogs','csho','dlc','dltis','dltt',
                 'dp','ib','invt','ivao','ivst','lct','lt','ni','ppegt','pstk',
                 're','rect','sale','sstk','txp','txt','xint','prcc_f',
                 'dch_wc','ch_rsst','dch_rec','dch_inv','soft_assets','ch_cs',
                 'ch_cm','ch_roa','issue','bm','dpi','reoa','EBIT','ch_fcf']
```

### ƯU TIÊN 2 — Cập nhật `web_app/app.py`

```python
# Cần thay đổi trong web_app/app.py:
# 1. Đổi model load: từ model.pkl sang ../outputs/model_xgboost_gan.pkl
# 2. Đổi scaler load: từ None sang ../outputs/scaler.pkl
# 3. Preprocessing input: fill median + scale trước khi predict
#    (hiện tại app chỉ fillna(0), chưa dùng RobustScaler)
# 4. Thêm SHAP endpoint:
#    POST /api/explain → nhận FinancialInput → trả về SHAP values per feature
# 5. Cập nhật feature_importances dùng SHAP thay vì RF feature_importances_
# 6. Trong response /api/predict, thêm field shap_values: [{name, shap, value}]

# Lưu ý quan trọng:
# - web_app/app.py hiện dùng 28 features (FEATURE_NAMES chỉ có FEATURES_28)
# - Model mới dùng 42 features (ALL_FEATURES = 28 + 14)
# - Cần cập nhật FinancialInput Pydantic model để nhận thêm 14 ratio fields
# - Hoặc tính 14 ratios từ 28 raw inputs (phức tạp hơn nhưng UX tốt hơn)
# - Cách đơn giản nhất: giữ 28 inputs, fill 14 ratios bằng median từ scaler.pkl
```

---

## Ghi chú kỹ thuật quan trọng

- **scaler.pkl format:** `{'scaler': RobustScaler, 'medians': pd.Series}` — KHÔNG phải chỉ là scaler
- **Feature order:** Luôn giữ đúng thứ tự FEATURES_28 + FEATURES_14 = 42 features
- **Test set cố định:** KHÔNG được thay đổi test split (2003–2008) để kết quả so sánh công bằng
- **CTGAN target ratio:** Hiện là 50% — có thể thử 30% để xem kết quả tốt hơn không
- **Web app port:** FastAPI chạy tại localhost:8000
- **Best model:** XGBoost GAN-augmented (AUC=0.7455, AP=0.0340)

---

## Thư viện

```
pandas, numpy, scikit-learn, xgboost, lightgbm
imbalanced-learn   ← RUSBoost
ctgan              ← CTGAN để sinh dữ liệu
shap               ← Explainability (CHƯA CÀI — cần pip install shap)
matplotlib, seaborn
fastapi, uvicorn   ← Web app
```

Cài tất cả: `pip install -r requirements.txt`

---

## Liên hệ / Ngữ cảnh

Cuộc trò chuyện được thực hiện qua **Claude Cowork** (desktop app).
Thầy hướng dẫn đã xác nhận: *"chạy mô hình với dataset cũ → dùng GAN tạo dataset mới từ dataset cũ → huấn luyện trên dataset mới"*

**Hành động tiếp theo khi đọc file này: tạo `step4_shap.py` theo spec ở trên.**
