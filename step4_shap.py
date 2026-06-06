# =============================================================================
# STEP 4 — SHAP EXPLAINABILITY
# Đề tài: Financial Transaction Fraud Detection | IE105
#
# Mục tiêu:
#   Giải thích quyết định của mô hình XGBoost GAN-augmented
#   bằng SHAP (SHapley Additive exPlanations)
#
# Output:
#   outputs/shap_summary_bar.png      ← Feature importance tổng thể
#   outputs/shap_beeswarm.png         ← Phân phối SHAP theo feature
#   outputs/shap_waterfall_fraud.png  ← Giải thích 1 mẫu fraud
#   outputs/shap_waterfall_normal.png ← Giải thích 1 mẫu non-fraud
#   outputs/shap_top_features.csv     ← Top features theo SHAP
#   outputs/shap_values.npy           ← SHAP values matrix (N x 42)
#   outputs/shap_explainer.pkl        ← TreeExplainer để web app dùng
#
# Chạy:
#   python step4_shap.py
#   pip install shap  ← nếu chưa cài
# =============================================================================

import warnings
warnings.filterwarnings('ignore')

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt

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

# Model ưu tiên: XGBoost GAN (AUC=0.7455), fallback LightGBM, rồi RUSBoost
MODEL_PRIORITY = [
    ("XGBoost", OUTPUT_DIR / "model_xgboost_gan.pkl"),
    ("LightGBM", OUTPUT_DIR / "model_lightgbm_gan.pkl"),
    ("RUSBoost", OUTPUT_DIR / "model_rusboost_gan.pkl"),
]

# ---------------------------------------------------------------------------
# 0. KIỂM TRA THƯ VIỆN
# ---------------------------------------------------------------------------
try:
    import shap
    print(f"  shap version: {shap.__version__}")
except ImportError:
    print("[ERROR] Thư viện SHAP chưa được cài.")
    print("  Chạy: pip install shap")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 1. LOAD MODEL VÀ DỮ LIỆU
# ---------------------------------------------------------------------------
print("=" * 65)
print("STEP 4: SHAP EXPLAINABILITY")
print("=" * 65)

# Load model tốt nhất có thể dùng
model = None
model_name = None
for name, path in MODEL_PRIORITY:
    if path.exists():
        with open(path, "rb") as f:
            model = pickle.load(f)
        model_name = name
        print(f"  Model loaded: {name} ({path.name})")
        break

if model is None:
    print("[ERROR] Không tìm thấy model GAN nào. Hãy chạy step3_model_comparison.py trước!")
    sys.exit(1)

# Load test set
X_test_path = OUTPUT_DIR / "X_test.npy"
y_test_path = OUTPUT_DIR / "y_test.npy"
if not X_test_path.exists() or not y_test_path.exists():
    print("[ERROR] Không tìm thấy X_test.npy / y_test.npy. Hãy chạy step1 trước!")
    sys.exit(1)

X_test = np.load(X_test_path)
y_test = np.load(y_test_path)
print(f"  Test set    : {X_test.shape[0]:,} mẫu | fraud={y_test.sum()} ({y_test.mean()*100:.2f}%)")

# Tạo DataFrame với feature names để SHAP plots hiển thị tên
X_test_df = pd.DataFrame(X_test, columns=ALL_FEATURES)

# ---------------------------------------------------------------------------
# 2. TÍNH SHAP VALUES
# ---------------------------------------------------------------------------
print()
print("  Đang tính SHAP values ...")
print("  (Có thể mất 1-5 phút tùy số lượng test samples)")

# TreeExplainer hoạt động tốt nhất với XGBoost / LightGBM / RandomForest
explainer = shap.TreeExplainer(model)

# Tính SHAP values — dùng toàn bộ test set
# Nếu test set quá lớn, có thể sample: X_test_df.sample(min(5000, len(X_test_df)))
shap_values = explainer.shap_values(X_test_df)

# Đối với binary classification:
# - XGBoost/LightGBM: shap_values là array 2D (N x F) cho class=1
# - RUSBoost (RandomForest): shap_values là list [class0_array, class1_array]
if isinstance(shap_values, list):
    shap_values_pos = shap_values[1]   # class 1 = fraud
else:
    shap_values_pos = shap_values      # XGBoost/LightGBM trả thẳng

print(f"  SHAP values shape: {shap_values_pos.shape}")

# Lưu SHAP values để dùng lại
np.save(OUTPUT_DIR / "shap_values.npy", shap_values_pos)
print("  Saved: shap_values.npy → outputs/")

# Lưu explainer để web app dùng
with open(OUTPUT_DIR / "shap_explainer.pkl", "wb") as f:
    pickle.dump(explainer, f)
print("  Saved: shap_explainer.pkl → outputs/")

# ---------------------------------------------------------------------------
# 3. TOP FEATURES THEO SHAP (mean |SHAP|)
# ---------------------------------------------------------------------------
print()
print("=" * 65)
print("  TOP FEATURES THEO |SHAP| TRUNG BÌNH")
print("=" * 65)

mean_abs_shap = np.abs(shap_values_pos).mean(axis=0)
top_features_df = pd.DataFrame({
    'Feature': ALL_FEATURES,
    'Mean_Abs_SHAP': mean_abs_shap
}).sort_values('Mean_Abs_SHAP', ascending=False).reset_index(drop=True)

print()
print(top_features_df.head(15).to_string(index=False))
top_features_df.to_csv(OUTPUT_DIR / "shap_top_features.csv", index=False)
print()
print("  Saved: shap_top_features.csv → outputs/")

# ---------------------------------------------------------------------------
# 4. VẼ SHAP SUMMARY BAR CHART (Top 20 features, global importance)
# ---------------------------------------------------------------------------
print()
print("  Đang vẽ SHAP Summary Bar Chart ...")

fig, ax = plt.subplots(figsize=(9, 7))
top20 = top_features_df.head(20)
colors = ['#e74c3c' if i < 5 else '#3498db' if i < 10 else '#95a5a6'
          for i in range(len(top20))]

bars = ax.barh(range(len(top20)), top20['Mean_Abs_SHAP'].values[::-1],
               color=colors[::-1], edgecolor='white', height=0.7)
ax.set_yticks(range(len(top20)))
ax.set_yticklabels(top20['Feature'].values[::-1], fontsize=10)
ax.set_xlabel('Mean |SHAP value|', fontsize=11)
ax.set_title(f'SHAP Feature Importance — {model_name} GAN-augmented\n'
             f'(Top 20 / {len(ALL_FEATURES)} features)', fontsize=12, pad=12)

# Thêm giá trị trên bar
for i, bar in enumerate(bars):
    w = bar.get_width()
    ax.text(w + max(top20['Mean_Abs_SHAP']) * 0.01, bar.get_y() + bar.get_height()/2,
            f'{w:.4f}', va='center', ha='left', fontsize=8, color='#555')

# Legend
from matplotlib.patches import Patch
legend_els = [Patch(color='#e74c3c', label='Top 1–5'),
              Patch(color='#3498db', label='Top 6–10'),
              Patch(color='#95a5a6', label='Top 11–20')]
ax.legend(handles=legend_els, loc='lower right', fontsize=9)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='x', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "shap_summary_bar.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: shap_summary_bar.png → outputs/")

# ---------------------------------------------------------------------------
# 5. VẼ SHAP BEESWARM PLOT (phân phối SHAP, top 15 features)
# ---------------------------------------------------------------------------
print("  Đang vẽ SHAP Beeswarm Plot ...")

# Chọn top 15 features
top15_cols = top_features_df.head(15)['Feature'].tolist()
top15_idx  = [ALL_FEATURES.index(f) for f in top15_cols]

shap_top15 = shap_values_pos[:, top15_idx]
X_top15    = X_test_df[top15_cols]

# Tạo SHAP Explanation object để dùng shap.plots
explanation = shap.Explanation(
    values=shap_top15,
    base_values=explainer.expected_value if not isinstance(explainer.expected_value, np.ndarray)
                else explainer.expected_value[-1],
    data=X_top15.values,
    feature_names=top15_cols
)

fig, ax = plt.subplots(figsize=(10, 8))
shap.plots.beeswarm(explanation, max_display=15, show=False)
plt.title(f'SHAP Beeswarm — {model_name} GAN-augmented\n'
          f'Màu đỏ = giá trị feature cao, xanh = thấp', fontsize=11, pad=10)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "shap_beeswarm.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: shap_beeswarm.png → outputs/")

# ---------------------------------------------------------------------------
# 6. VẼ SHAP WATERFALL — MẪU FRAUD CỤ THỂ
# ---------------------------------------------------------------------------
print("  Đang vẽ SHAP Waterfall cho mẫu fraud ...")

# Tìm index của mẫu fraud trong test set
fraud_indices = np.where(y_test == 1)[0]
if len(fraud_indices) == 0:
    print("  [WARN] Không có mẫu fraud trong test set, skip waterfall fraud.")
else:
    # Chọn mẫu fraud có fraud probability cao nhất (mẫu "điển hình")
    y_prob = model.predict_proba(X_test)[:, 1]
    fraud_probs = y_prob[fraud_indices]
    best_fraud_idx = fraud_indices[np.argmax(fraud_probs)]

    # Tạo Explanation cho 1 mẫu
    base_val = explainer.expected_value if not isinstance(explainer.expected_value, np.ndarray) \
               else explainer.expected_value[-1]
    exp_fraud = shap.Explanation(
        values=shap_values_pos[best_fraud_idx],
        base_values=base_val,
        data=X_test_df.iloc[best_fraud_idx].values,
        feature_names=ALL_FEATURES
    )

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.plots.waterfall(exp_fraud, max_display=15, show=False)
    plt.title(
        f'SHAP Waterfall — Mẫu FRAUD (index={best_fraud_idx})\n'
        f'Fraud prob = {y_prob[best_fraud_idx]:.3f} | {model_name} GAN-augmented',
        fontsize=11, pad=10
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_waterfall_fraud.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: shap_waterfall_fraud.png (sample idx={best_fraud_idx}, prob={y_prob[best_fraud_idx]:.3f})")

# ---------------------------------------------------------------------------
# 7. VẼ SHAP WATERFALL — MẪU NORMAL CỤ THỂ
# ---------------------------------------------------------------------------
print("  Đang vẽ SHAP Waterfall cho mẫu non-fraud ...")

normal_indices = np.where(y_test == 0)[0]
if len(normal_indices) == 0:
    print("  [WARN] Không có mẫu non-fraud trong test set, skip waterfall normal.")
else:
    # Lấy mẫu non-fraud có fraud prob thấp nhất (rõ ràng nhất)
    if 'y_prob' not in dir():
        y_prob = model.predict_proba(X_test)[:, 1]
    normal_probs = y_prob[normal_indices]
    best_normal_idx = normal_indices[np.argmin(normal_probs)]

    base_val = explainer.expected_value if not isinstance(explainer.expected_value, np.ndarray) \
               else explainer.expected_value[-1]
    exp_normal = shap.Explanation(
        values=shap_values_pos[best_normal_idx],
        base_values=base_val,
        data=X_test_df.iloc[best_normal_idx].values,
        feature_names=ALL_FEATURES
    )

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.plots.waterfall(exp_normal, max_display=15, show=False)
    plt.title(
        f'SHAP Waterfall — Mẫu NON-FRAUD (index={best_normal_idx})\n'
        f'Fraud prob = {y_prob[best_normal_idx]:.4f} | {model_name} GAN-augmented',
        fontsize=11, pad=10
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_waterfall_normal.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: shap_waterfall_normal.png (sample idx={best_normal_idx}, prob={y_prob[best_normal_idx]:.4f})")

# ---------------------------------------------------------------------------
# 8. TÓM TẮT KẾT QUẢ
# ---------------------------------------------------------------------------
print()
print("=" * 65)
print("STEP 4 HOÀN THÀNH ✓")
print("=" * 65)
print()
print("Top 10 features theo SHAP:")
print(top_features_df.head(10).to_string(index=False))
print()
print("Files đã lưu:")
print("  outputs/shap_summary_bar.png      — Feature importance bar chart")
print("  outputs/shap_beeswarm.png         — Beeswarm distribution plot")
print("  outputs/shap_waterfall_fraud.png  — Waterfall cho 1 mẫu fraud")
print("  outputs/shap_waterfall_normal.png — Waterfall cho 1 mẫu non-fraud")
print("  outputs/shap_top_features.csv     — Top features CSV")
print("  outputs/shap_values.npy           — SHAP values matrix")
print("  outputs/shap_explainer.pkl        — Explainer object cho web app")
print()
print("Tiếp theo: khởi động web app  →  start.bat → [7]")
print("=" * 65)
