# =============================================================================
# STEP 3 — SO SÁNH MÔ HÌNH: DATASET CŨ vs DATASET MỚI (GAN-augmented)
# Đề tài: Financial Transaction Fraud Detection | IE105
#
# Kết quả của step này = CONTRIBUTION chính của đề tài:
#   Chứng minh GAN giúp cải thiện khả năng phát hiện fraud
# =============================================================================

import warnings
warnings.filterwarnings('ignore')

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, roc_curve, precision_recall_curve
)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path(__file__).parent / "outputs"

FEATURES_28 = [
    'act', 'ap', 'at', 'ceq', 'che', 'cogs', 'csho', 'dlc', 'dltis', 'dltt',
    'dp', 'ib', 'invt', 'ivao', 'ivst', 'lct', 'lt', 'ni', 'ppegt', 'pstk',
    're', 'rect', 'sale', 'sstk', 'txp', 'txt', 'xint', 'prcc_f'
]
FEATURES_14 = [
    'dch_wc', 'ch_rsst', 'dch_rec', 'dch_inv', 'soft_assets', 'ch_cs',
    'ch_cm', 'ch_roa', 'issue', 'bm', 'dpi', 'reoa', 'EBIT', 'ch_fcf'
]
ALL_FEATURES = FEATURES_28 + FEATURES_14

# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
print("=" * 65)
print("STEP 3: SO SÁNH MÔ HÌNH — Baseline vs GAN-augmented")
print("=" * 65)

# Kiểm tra file cần thiết
for fname in ["train_raw.csv", "train_augmented.csv", "scaler.pkl",
              "X_test.npy", "y_test.npy"]:
    if not (OUTPUT_DIR / fname).exists():
        print(f"[ERROR] Thiếu file {fname}. Hãy chạy step1 và step2 trước!")
        exit(1)

# Test set (giữ nguyên — không thay đổi để so sánh công bằng)
X_test = np.load(OUTPUT_DIR / "X_test.npy")
y_test = np.load(OUTPUT_DIR / "y_test.npy")

# Load scaler từ step 1
with open(OUTPUT_DIR / "scaler.pkl", "rb") as f:
    saved = pickle.load(f)
scaler  = saved['scaler']
medians = saved['medians']

def prepare_X(df):
    """Preprocess dataframe → scaled numpy array"""
    df = df.copy()
    df[FEATURES_14] = df[FEATURES_14].fillna(medians)
    return scaler.transform(df[ALL_FEATURES]).astype(np.float32)

# Dataset cũ (baseline)
train_old = pd.read_csv(OUTPUT_DIR / "train_raw.csv")
X_old = prepare_X(train_old)
y_old = train_old['misstate'].values.astype(int)

# Dataset mới (GAN-augmented)
train_new = pd.read_csv(OUTPUT_DIR / "train_augmented.csv")
X_new = prepare_X(train_new)
y_new = train_new['misstate'].values.astype(int)

print(f"  Dataset cũ  : {len(X_old):,} mẫu | fraud={y_old.sum()} ({y_old.mean()*100:.2f}%)")
print(f"  Dataset mới : {len(X_new):,} mẫu | fraud={y_new.sum()} ({y_new.mean()*100:.2f}%)")
print(f"  Test set    : {len(X_test):,} mẫu | fraud={y_test.sum()} ({y_test.mean()*100:.2f}%)")

# ---------------------------------------------------------------------------
# 2. TRAIN & EVALUATE — mỗi mô hình trên cả 2 dataset
# ---------------------------------------------------------------------------

def get_models(spw):
    """Trả về dict các mô hình cần so sánh"""
    models = {}

    try:
        from imblearn.ensemble import BalancedRandomForestClassifier
        models['RUSBoost'] = BalancedRandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, sampling_strategy=1.0,
            replacement=True, bootstrap=False, random_state=42, n_jobs=-1)
    except ImportError:
        pass

    try:
        from xgboost import XGBClassifier
        models['XGBoost'] = XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8,
            eval_metric='auc', random_state=42, n_jobs=-1, verbosity=0)
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier
        models['LightGBM'] = LGBMClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbose=-1)
    except ImportError:
        pass

    return models

all_results = []
proba_store = {}  # lưu probabilities để vẽ ROC curve

for dataset_name, X_tr, y_tr in [
    ("Baseline (gốc)", X_old, y_old),
    ("GAN-augmented",  X_new, y_new)
]:
    spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    models = get_models(spw)

    print(f"\n  --- {dataset_name} ---")
    for model_name, model in models.items():
        print(f"    Training {model_name} ...", end=' ', flush=True)
        model.fit(X_tr, y_tr)
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)

        auc = roc_auc_score(y_test, y_prob)
        ap  = average_precision_score(y_test, y_prob)

        print(f"AUC={auc:.4f}  AP={ap:.4f}")

        all_results.append({
            'Dataset':       dataset_name,
            'Model':         model_name,
            'AUC-ROC':       round(auc, 4),
            'Avg Precision': round(ap, 4),
        })
        proba_store[f"{model_name}_{dataset_name}"] = y_prob

        # Lưu mô hình tốt nhất (GAN-augmented)
        if dataset_name == "GAN-augmented":
            with open(OUTPUT_DIR / f"model_{model_name.lower()}_gan.pkl", "wb") as f:
                pickle.dump(model, f)
            # Lưu probability array riêng để generate_charts.py dùng mà không cần load model
            np.save(OUTPUT_DIR / f"proba_{model_name.lower()}_gan.npy", y_prob)
        else:
            np.save(OUTPUT_DIR / f"proba_{model_name.lower()}_baseline.npy", y_prob)

# ---------------------------------------------------------------------------
# 3. BẢNG KẾT QUẢ & BIỂU ĐỒ SO SÁNH
# ---------------------------------------------------------------------------
print()
print("=" * 65)
print("  KẾT QUẢ SO SÁNH")
print("=" * 65)

results_df = pd.DataFrame(all_results)
results_df.to_csv(OUTPUT_DIR / "comparison_results.csv", index=False)

# In bảng pivot
pivot = results_df.pivot_table(
    index='Model', columns='Dataset', values='AUC-ROC')
print()
print(pivot.to_string())
print()

# Tính % cải thiện
if "Baseline (gốc)" in pivot.columns and "GAN-augmented" in pivot.columns:
    pivot['Cải thiện (%)'] = (
        (pivot['GAN-augmented'] - pivot['Baseline (gốc)']) /
        pivot['Baseline (gốc)'] * 100
    ).round(2)
    print("  Cải thiện AUC-ROC nhờ GAN:")
    print(pivot[['Cải thiện (%)']].to_string())

# --- Biểu đồ 1: Grouped bar chart AUC-ROC ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, metric in zip(axes, ['AUC-ROC', 'Avg Precision']):
    pivot_m = results_df.pivot_table(index='Model', columns='Dataset', values=metric)
    x = range(len(pivot_m))
    width = 0.35

    bars1 = ax.bar([i - width/2 for i in x], pivot_m.iloc[:, 0],
                   width, label=pivot_m.columns[0], color='#95a5a6', alpha=0.9)
    bars2 = ax.bar([i + width/2 for i in x], pivot_m.iloc[:, 1],
                   width, label=pivot_m.columns[1], color='#e74c3c', alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(pivot_m.index)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel(metric)
    ax.set_title(f'{metric}: Baseline vs GAN-augmented')
    ax.legend()

    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', fontsize=8)

plt.suptitle('So sánh hiệu suất: Dataset gốc vs Dataset GAN-augmented', fontsize=13)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "comparison_bar_chart.png", dpi=150)
plt.close()
print("\n  [Chart] comparison_bar_chart.png saved")

# --- Biểu đồ 2: ROC Curves ---
fig, ax = plt.subplots(figsize=(8, 6))
colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f39c12', '#1abc9c']
for (key, y_prob), color in zip(proba_store.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    linestyle = '--' if 'Baseline' in key else '-'
    ax.plot(fpr, tpr, color=color, lw=1.8, linestyle=linestyle,
            label=f'{key} (AUC={auc:.3f})')

ax.plot([0,1],[0,1], 'k--', lw=0.8, alpha=0.4)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves: Baseline vs GAN-augmented')
ax.legend(fontsize=8, loc='lower right')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_curves.png", dpi=150)
plt.close()
print("  [Chart] roc_curves.png saved")

# --- Biểu đồ 3: Precision-Recall Curves ---
fig, ax = plt.subplots(figsize=(8, 6))
for (key, y_prob), color in zip(proba_store.items(), colors):
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    linestyle = '--' if 'Baseline' in key else '-'
    ax.plot(rec, prec, color=color, lw=1.8, linestyle=linestyle,
            label=f'{key} (AP={ap:.3f})')

ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('Precision-Recall Curves: Baseline vs GAN-augmented')
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "pr_curves.png", dpi=150)
plt.close()
print("  [Chart] pr_curves.png saved")

print()
print("=" * 65)
print("STEP 3 HOÀN THÀNH ✓")
print("Files kết quả:")
print("  outputs/comparison_results.csv   — Bảng AUC so sánh đầy đủ")
print("  outputs/comparison_bar_chart.png — Biểu đồ so sánh AUC")
print("  outputs/roc_curves.png           — ROC curves")
print("  outputs/pr_curves.png            — Precision-Recall curves")
print("  outputs/model_*_gan.pkl          — Models sau GAN")
print()
print("Tiếp theo: chạy  python step4_shap.py")
print("=" * 65)
