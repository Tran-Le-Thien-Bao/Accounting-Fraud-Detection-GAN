# =============================================================================
# STEP 1 — DATA PROCESSING & BASELINE MODEL
# Đề tài: Financial Transaction Fraud Detection | IE105
#
# Pipeline tổng thể:
#   [Step 1] Dataset gốc → EDA → Preprocess → Baseline model (file này)
#   [Step 2] CTGAN sinh dữ liệu fraud mới → Dataset cân bằng
#   [Step 3] Huấn luyện lại mô hình → So sánh với baseline
#
# Cài thư viện trước khi chạy:
#   pip install -r requirements.txt
# =============================================================================

import warnings
warnings.filterwarnings('ignore')

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, ConfusionMatrixDisplay
)

# ---------------------------------------------------------------------------
# 0. CONFIG
# ---------------------------------------------------------------------------
DATA_PATH   = Path(__file__).parent / "data_FraudDetection_JAR2020.csv"
OUTPUT_DIR  = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Chia theo năm như paper gốc (Bao et al., 2020)
TRAIN_START, TRAIN_END = 1991, 2001
TEST_START,  TEST_END  = 2003, 2008

# 28 biến kế toán thô — KHÔNG có null → feature chính
FEATURES_28 = [
    'act', 'ap', 'at', 'ceq', 'che', 'cogs', 'csho', 'dlc', 'dltis', 'dltt',
    'dp', 'ib', 'invt', 'ivao', 'ivst', 'lct', 'lt', 'ni', 'ppegt', 'pstk',
    're', 'rect', 'sale', 'sstk', 'txp', 'txt', 'xint', 'prcc_f'
]

# 14 financial ratios — có null → fill median
FEATURES_14 = [
    'dch_wc', 'ch_rsst', 'dch_rec', 'dch_inv', 'soft_assets', 'ch_cs',
    'ch_cm', 'ch_roa', 'issue', 'bm', 'dpi', 'reoa', 'EBIT', 'ch_fcf'
]

ALL_FEATURES = FEATURES_28 + FEATURES_14  # 42 features


# ===========================================================================
# 1. LOAD & EXPLORATORY DATA ANALYSIS
# ===========================================================================
print("=" * 65)
print("STEP 1/5 — LOAD & EXPLORATORY DATA ANALYSIS")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

print(f"  Tổng số dòng      : {len(df):,}")
print(f"  Số cột            : {df.shape[1]}")
print(f"  Năm               : {df['fyear'].min()} – {df['fyear'].max()}")
print(f"  Fraud (=1)        : {df['misstate'].sum():,}  ({df['misstate'].mean()*100:.2f}%)")
print(f"  Non-fraud (=0)    : {(df['misstate']==0).sum():,}")
print(f"  Null tổng         : {df.isnull().sum().sum():,}")
print()

# --- Biểu đồ 1: Tỷ lệ fraud theo năm ---
fraud_by_year = df.groupby('fyear')['misstate'].agg(fraud='sum', total='count')
fraud_by_year['rate'] = fraud_by_year['fraud'] / fraud_by_year['total'] * 100

fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(fraud_by_year.index, fraud_by_year['rate'], color='#e74c3c', alpha=0.8)
ax.axvline(TRAIN_END + 0.5, color='black', linestyle='--', label='Train/Test split')
ax.set_xlabel('Năm tài chính')
ax.set_ylabel('Tỷ lệ fraud (%)')
ax.set_title('Tỷ lệ gian lận kế toán theo năm (1990–2014)')
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_fraud_by_year.png", dpi=150)
plt.close()
print("  [Chart] eda_fraud_by_year.png saved")

# --- Biểu đồ 2: Class imbalance ---
fig, ax = plt.subplots(figsize=(5, 4))
counts = df['misstate'].value_counts()
ax.bar(['Non-fraud (0)', 'Fraud (1)'], counts.values,
       color=['#2ecc71', '#e74c3c'], alpha=0.85)
for i, v in enumerate(counts.values):
    ax.text(i, v + 500, f'{v:,}', ha='center', fontweight='bold')
ax.set_title('Class Imbalance: Non-fraud vs Fraud')
ax.set_ylabel('Số mẫu')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_class_imbalance.png", dpi=150)
plt.close()
print("  [Chart] eda_class_imbalance.png saved")

# --- Biểu đồ 3: So sánh phân phối key features ---
key_features = ['ch_rsst', 'dch_rec', 'soft_assets', 'reoa', 'EBIT']
fig, axes = plt.subplots(1, 5, figsize=(18, 4))
for ax, feat in zip(axes, key_features):
    for label, color, name in [(0,'#2ecc71','Non-fraud'), (1,'#e74c3c','Fraud')]:
        vals = df[df['misstate'] == label][feat].dropna()
        # Clip cho dễ nhìn
        lo, hi = vals.quantile(0.05), vals.quantile(0.95)
        vals = vals.clip(lo, hi)
        ax.hist(vals, bins=40, alpha=0.6, color=color, label=name, density=True)
    ax.set_title(feat)
    ax.legend(fontsize=7)
plt.suptitle('Phân phối features chính: Fraud vs Non-fraud', y=1.02)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_feature_distributions.png", dpi=150)
plt.close()
print("  [Chart] eda_feature_distributions.png saved")


# ===========================================================================
# 2. PREPROCESSING
# ===========================================================================
print()
print("=" * 65)
print("STEP 2/5 — PREPROCESSING")
print("=" * 65)

# 2a. Fill null cho 14 ratios bằng median (robust hơn mean với fraud data)
medians = df[FEATURES_14].median()
df[FEATURES_14] = df[FEATURES_14].fillna(medians)
df['misstate']  = df['misstate'].fillna(0).astype(int)
print(f"  Null sau khi fill : {df[ALL_FEATURES].isnull().sum().sum()}")

# 2b. Clip outliers cực đoan [1%–99%] để GAN học distribution ổn định hơn
for col in FEATURES_28:
    lo = df[col].quantile(0.01)
    hi = df[col].quantile(0.99)
    df[col] = df[col].clip(lo, hi)
print("  Outlier clipping [1–99 percentile] trên 28 raw features: ✓")

# 2c. RobustScaler — ít bị ảnh hưởng bởi outlier còn lại
scaler = RobustScaler()
df_scaled = df.copy()
df_scaled[ALL_FEATURES] = scaler.fit_transform(df[ALL_FEATURES])

with open(OUTPUT_DIR / "scaler.pkl", "wb") as f:
    pickle.dump({'scaler': scaler, 'medians': medians}, f)
print("  RobustScaler fitted & saved → outputs/scaler.pkl")


# ===========================================================================
# 3. TRAIN / TEST SPLIT THEO NĂM
# ===========================================================================
print()
print("=" * 65)
print("STEP 3/5 — TRAIN / TEST SPLIT")
print("=" * 65)

train_mask = (df_scaled['fyear'] >= TRAIN_START) & (df_scaled['fyear'] <= TRAIN_END)
test_mask  = (df_scaled['fyear'] >= TEST_START)  & (df_scaled['fyear'] <= TEST_END)

train_df = df_scaled[train_mask].copy()
test_df  = df_scaled[test_mask].copy()

X_train = train_df[ALL_FEATURES].values.astype(np.float32)
y_train = train_df['misstate'].values.astype(int)
X_test  = test_df[ALL_FEATURES].values.astype(np.float32)
y_test  = test_df['misstate'].values.astype(int)

print(f"  Train ({TRAIN_START}–{TRAIN_END}): {len(X_train):,} mẫu  | fraud={y_train.sum()} ({y_train.mean()*100:.2f}%)")
print(f"  Test  ({TEST_START}–{TEST_END}):  {len(X_test):,} mẫu  | fraud={y_test.sum()} ({y_test.mean()*100:.2f}%)")

# Lưu splits (scaled) để dùng ở Step 3 (model comparison)
np.save(OUTPUT_DIR / "X_train.npy", X_train)
np.save(OUTPUT_DIR / "y_train.npy", y_train)
np.save(OUTPUT_DIR / "X_test.npy",  X_test)
np.save(OUTPUT_DIR / "y_test.npy",  y_test)

# Lưu raw train (chưa scale) → dùng làm input cho CTGAN ở Step 2
train_raw = df[train_mask].copy()
train_raw[ALL_FEATURES + ['misstate']].to_csv(OUTPUT_DIR / "train_raw.csv", index=False)

# Chỉ lấy mẫu fraud để CTGAN học distribution
fraud_only = train_raw[train_raw['misstate'] == 1]
fraud_only[ALL_FEATURES + ['misstate']].to_csv(
    OUTPUT_DIR / "fraud_samples_for_gan.csv", index=False)

n_fraud     = (y_train == 1).sum()
n_nonfraud  = (y_train == 0).sum()
need_to_gen = n_nonfraud - n_fraud  # để đạt 1:1

print(f"\n  Fraud thật trong train    : {n_fraud}")
print(f"  Non-fraud trong train     : {n_nonfraud:,}")
print(f"  Cần sinh thêm (để 1:1)   : {need_to_gen:,}")
print("  Saved: train_raw.csv, fraud_samples_for_gan.csv → outputs/")


# ===========================================================================
# 4. BASELINE MODELS
# ===========================================================================
print()
print("=" * 65)
print("STEP 4/5 — BASELINE MODELS")
print("=" * 65)

results = {}

# ---- 4a. RUSBoost (mô hình gốc của paper) ----
print("\n  [4a] RUSBoost (BalancedRandomForest — tương đương paper gốc)")
try:
    from imblearn.ensemble import BalancedRandomForestClassifier

    rusboost = BalancedRandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        sampling_strategy=1.0,
        replacement=True,
        bootstrap=False,
        random_state=42,
        n_jobs=-1,
    )
    rusboost.fit(X_train, y_train)
    y_prob_rus = rusboost.predict_proba(X_test)[:, 1]

    auc_rus = roc_auc_score(y_test, y_prob_rus)
    ap_rus  = average_precision_score(y_test, y_prob_rus)
    results['RUSBoost'] = {'AUC-ROC': round(auc_rus, 4), 'Avg Precision': round(ap_rus, 4)}
    print(f"     AUC-ROC       : {auc_rus:.4f}")
    print(f"     Avg Precision : {ap_rus:.4f}")

    with open(OUTPUT_DIR / "baseline_rusboost.pkl", "wb") as f:
        pickle.dump(rusboost, f)

except ImportError:
    print("     [SKIP] imbalanced-learn chưa cài → pip install imbalanced-learn")

# ---- 4b. XGBoost ----
print("\n  [4b] XGBoost với scale_pos_weight")
try:
    from xgboost import XGBClassifier

    spw = n_nonfraud / n_fraud
    xgb = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=spw,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='auc',
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    y_prob_xgb = xgb.predict_proba(X_test)[:, 1]

    auc_xgb = roc_auc_score(y_test, y_prob_xgb)
    ap_xgb  = average_precision_score(y_test, y_prob_xgb)
    results['XGBoost'] = {'AUC-ROC': round(auc_xgb, 4), 'Avg Precision': round(ap_xgb, 4)}
    print(f"     AUC-ROC       : {auc_xgb:.4f}")
    print(f"     Avg Precision : {ap_xgb:.4f}")

    with open(OUTPUT_DIR / "baseline_xgb.pkl", "wb") as f:
        pickle.dump(xgb, f)

except ImportError:
    print("     [SKIP] xgboost chưa cài → pip install xgboost")

# ---- 4c. LightGBM ----
print("\n  [4c] LightGBM")
try:
    from lightgbm import LGBMClassifier

    lgbm = LGBMClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=n_nonfraud / n_fraud,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(X_train, y_train)
    y_prob_lgbm = lgbm.predict_proba(X_test)[:, 1]

    auc_lgbm = roc_auc_score(y_test, y_prob_lgbm)
    ap_lgbm  = average_precision_score(y_test, y_prob_lgbm)
    results['LightGBM'] = {'AUC-ROC': round(auc_lgbm, 4), 'Avg Precision': round(ap_lgbm, 4)}
    print(f"     AUC-ROC       : {auc_lgbm:.4f}")
    print(f"     Avg Precision : {ap_lgbm:.4f}")

    with open(OUTPUT_DIR / "baseline_lgbm.pkl", "wb") as f:
        pickle.dump(lgbm, f)

except ImportError:
    print("     [SKIP] lightgbm chưa cài → pip install lightgbm")


# ===========================================================================
# 5. TỔNG KẾT & LƯU KẾT QUẢ
# ===========================================================================
print()
print("=" * 65)
print("STEP 5/5 — TỔNG KẾT BASELINE")
print("=" * 65)

if results:
    results_df = pd.DataFrame(results).T.reset_index()
    results_df.columns = ['Model', 'AUC-ROC', 'Avg Precision']
    results_df['Stage'] = 'Baseline (dataset gốc)'
    results_df.to_csv(OUTPUT_DIR / "baseline_metrics.csv", index=False)

    print()
    print(results_df.to_string(index=False))
    print()

    # Biểu đồ so sánh baseline
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(results_df))
    bars = ax.bar(x, results_df['AUC-ROC'], color=['#3498db','#e74c3c','#2ecc71'][:len(results_df)],
                  alpha=0.85, width=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(results_df['Model'])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel('AUC-ROC')
    ax.set_title('Baseline Models — AUC-ROC (Dataset gốc, chưa dùng GAN)')
    for bar, val in zip(bars, results_df['AUC-ROC']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "baseline_comparison.png", dpi=150)
    plt.close()
    print("  [Chart] baseline_comparison.png saved")

print()
print("  Files đã tạo trong outputs/:")
for f in sorted(OUTPUT_DIR.iterdir()):
    print(f"    {f.name}")

print()
print("=" * 65)
print("STEP 1 HOÀN THÀNH ✓")
print("Tiếp theo: chạy  python step2_ctgan.py")
print("=" * 65)
