# =============================================================================
# GENERATE CHARTS — Vẽ lại toàn bộ biểu đồ với style chuyên nghiệp
# Chạy: python generate_charts.py
# =============================================================================

import warnings
warnings.filterwarnings('ignore')

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as mticker

# Style chung
plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'font.size':         11,
    'axes.titlesize':    13,
    'axes.titleweight':  'bold',
    'axes.labelsize':    11,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.grid':         True,
    'axes.grid.axis':    'y',
    'grid.alpha':        0.3,
    'grid.linestyle':    '--',
    'figure.dpi':        150,
    'savefig.dpi':       180,
    'savefig.bbox':      'tight',
    'legend.framealpha': 0.9,
    'legend.edgecolor':  '#cccccc',
})

OUTPUT_DIR = Path(__file__).parent / "outputs"

# Palette màu nhất quán
C_BASELINE = '#5B8DB8'   # xanh dương nhạt — Baseline
C_GAN      = '#E05C5C'   # đỏ san hô — GAN-augmented
C_FRAUD    = '#E05C5C'
C_NFRAUD   = '#5B8DB8'
MODELS     = ['RUSBoost', 'XGBoost', 'LightGBM']
MODEL_COLORS = ['#5B8DB8', '#E07B39', '#4BAE8A']

print("Đang vẽ lại toàn bộ charts...")

# ============================================================
# CHART 1: Fraud rate theo năm
# ============================================================
df_raw = pd.read_csv(Path(__file__).parent / "data_FraudDetection_JAR2020.csv")
by_year = df_raw.groupby('fyear')['misstate'].agg(fraud='sum', total='count')
by_year['rate'] = by_year['fraud'] / by_year['total'] * 100

fig, ax = plt.subplots(figsize=(13, 5))

train_years = by_year[by_year.index <= 2001]
test_years  = by_year[(by_year.index >= 2003) & (by_year.index <= 2008)]
other_years = by_year[~by_year.index.isin(list(train_years.index) + list(test_years.index))]

ax.bar(train_years.index, train_years['rate'], color=C_BASELINE, alpha=0.85,
       label='Train (1991–2001)', zorder=3)
ax.bar(test_years.index,  test_years['rate'],  color=C_GAN,      alpha=0.85,
       label='Test (2003–2008)',  zorder=3)
ax.bar(other_years.index, other_years['rate'], color='#AAAAAA',  alpha=0.6,
       label='Ngoài phạm vi',     zorder=3)

ax.axvline(2001.5, color='#333333', linestyle='--', lw=1.5, zorder=4)
ax.axvline(2002.5, color='#333333', linestyle='--', lw=1.5, zorder=4)
ax.text(2001.55, 1.3, 'Gap\n2002', fontsize=9, color='#555555', ha='left')

ax.set_xlabel('Năm tài chính')
ax.set_ylabel('Tỷ lệ fraud (%)')
ax.set_title('Tỷ lệ gian lận kế toán theo năm (1990–2014)')
ax.set_xticks(range(1990, 2015, 2))
ax.legend(loc='upper left')
ax.set_ylim(0, 1.55)

# Chú thích đỉnh dot-com bubble
ax.annotate('Dot-com\nbubble peak', xy=(2001, 1.27), xytext=(1996.5, 1.42),
            arrowprops=dict(arrowstyle='->', color='#555555', lw=1.2),
            fontsize=9, color='#555555')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "chart1_fraud_by_year.png")
plt.close()
print("  ✓ chart1_fraud_by_year.png")

# ============================================================
# CHART 2: Class imbalance
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

counts = df_raw['misstate'].value_counts().sort_index()

# Subplot trái: bar chart
ax = axes[0]
bars = ax.bar(['Non-fraud (0)', 'Fraud (1)'],
              [counts[0], counts[1]],
              color=[C_NFRAUD, C_FRAUD], width=0.5, alpha=0.88, zorder=3)
ax.set_title('Số lượng mẫu theo nhãn')
ax.set_ylabel('Số mẫu')
for bar, val in zip(bars, [counts[0], counts[1]]):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 800,
            f'{val:,}', ha='center', fontweight='bold', fontsize=12)
ax.set_ylim(0, 165000)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

# Subplot phải: pie chart
ax2 = axes[1]
wedge_props = dict(width=0.45, edgecolor='white', linewidth=2)
wedges, texts, autotexts = ax2.pie(
    [counts[0], counts[1]],
    labels=['Non-fraud\n(99.34%)', 'Fraud\n(0.66%)'],
    autopct='%1.2f%%',
    colors=[C_NFRAUD, C_FRAUD],
    startangle=90,
    wedgeprops=wedge_props,
    textprops={'fontsize': 10},
    pctdistance=0.75,
)
for at in autotexts:
    at.set_fontweight('bold')
    at.set_fontsize(9)
ax2.set_title('Tỷ lệ phân phối nhãn')

plt.suptitle('Class Imbalance — Dataset gốc (146,045 mẫu)', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "chart2_class_imbalance.png")
plt.close()
print("  ✓ chart2_class_imbalance.png")

# ============================================================
# CHART 3: So sánh phân phối key features
# ============================================================
key_features = [
    ('ch_rsst',    'RSST Accruals'),
    ('dch_rec',    'Thay đổi Receivables'),
    ('soft_assets','% Soft Assets'),
    ('reoa',       'Retained Earnings / TA'),
    ('EBIT',       'EBIT / Total Assets'),
]

fraud_df    = df_raw[df_raw['misstate'] == 1]
nonfraud_df = df_raw[df_raw['misstate'] == 0]

fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
for ax, (feat, label) in zip(axes, key_features):
    for data, color, name in [
        (nonfraud_df[feat], C_NFRAUD, 'Non-fraud'),
        (fraud_df[feat],    C_FRAUD,  'Fraud'),
    ]:
        vals = data.dropna()
        lo, hi = vals.quantile(0.05), vals.quantile(0.95)
        vals = vals.clip(lo, hi)
        ax.hist(vals, bins=35, alpha=0.65, color=color, label=name, density=True)
    ax.set_title(label, fontsize=10, pad=6)
    ax.set_xlabel(feat, fontsize=9)
    ax.legend(fontsize=8)
    ax.set_ylabel('Mật độ' if feat == key_features[0][0] else '')

plt.suptitle('Phân phối features: Fraud vs Non-fraud', fontsize=13, fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "chart3_feature_distributions.png")
plt.close()
print("  ✓ chart3_feature_distributions.png")

# ============================================================
# CHART 4: CTGAN quality — Real vs Synthetic
# ============================================================
synth_path = OUTPUT_DIR / "synthetic_fraud_samples.csv"
fraud_csv  = OUTPUT_DIR / "fraud_samples_for_gan.csv"
if synth_path.exists() and fraud_csv.exists():
    synth_df = pd.read_csv(synth_path)
    real_df  = pd.read_csv(fraud_csv)

    gan_feats = [
        ('ch_rsst',    'RSST Accruals'),
        ('dch_rec',    'Thay đổi Recv.'),
        ('soft_assets','Soft Assets %'),
        ('sale',       'Doanh thu'),
        ('at',         'Tổng tài sản'),
        ('ni',         'Lợi nhuận ròng'),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for ax, (feat, label) in zip(axes, gan_feats):
        r = real_df[feat].dropna()
        lo, hi = r.quantile(0.05), r.quantile(0.95)
        r_clip = r.clip(lo, hi)
        s_clip = synth_df[feat].clip(lo, hi)

        # Chuẩn hoá về [0,1] để tránh y-axis quá nhỏ với số lớn (sale, at)
        span = (hi - lo) if (hi - lo) > 0 else 1
        r_norm = (r_clip - lo) / span
        s_norm = (s_clip - lo) / span

        ax.hist(r_norm, bins=30, alpha=0.65, color=C_FRAUD,   label='Fraud thật',            density=True)
        ax.hist(s_norm, bins=30, alpha=0.65, color='#7B68EE', label='Fraud tổng hợp (CTGAN)', density=True)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel('Giá trị chuẩn hoá [0–1]', fontsize=8)
        ax.set_ylabel('Mật độ', fontsize=8)
        ax.legend(fontsize=7.5)
        # Hiển thị giá trị thực tế ở góc
        ax.text(0.97, 0.95, f'min≈{lo:.2g}\nmax≈{hi:.2g}',
                transform=ax.transAxes, fontsize=7, va='top', ha='right',
                color='#555555')

    plt.suptitle('CTGAN Quality Check — Phân phối Fraud thật vs Tổng hợp',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "chart4_ctgan_quality.png")
    plt.close()
    print("  ✓ chart4_ctgan_quality.png")

# ============================================================
# CHART 5: Comparison — AUC & Avg Precision (Fixed)
# ============================================================
results_df = pd.read_csv(OUTPUT_DIR / "comparison_results.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, (metric, title, ylim, fmt) in zip(axes, [
    ('AUC-ROC',       'AUC-ROC',         (0.60, 0.80), '.4f'),
    ('Avg Precision', 'Average Precision',(0.0,  0.045), '.4f'),
]):
    baseline = results_df[results_df['Dataset'].str.contains('gốc')]
    gan      = results_df[results_df['Dataset'].str.contains('GAN')]

    # Sắp xếp đồng nhất theo tên model
    b = baseline.set_index('Model')[metric].reindex(MODELS)
    g = gan.set_index('Model')[metric].reindex(MODELS)

    x = np.arange(len(MODELS))
    w = 0.32

    bars_b = ax.bar(x - w/2, b.values, w, label='Baseline (dataset gốc)',
                    color=C_BASELINE, alpha=0.88, zorder=3)
    bars_g = ax.bar(x + w/2, g.values, w, label='GAN-augmented',
                    color=C_GAN,      alpha=0.88, zorder=3)

    # Label trên cột
    for bar in list(bars_b) + list(bars_g):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2,
                h + (ylim[1] - ylim[0]) * 0.015,
                f'{h:{fmt}}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=11)
    ax.set_ylim(ylim)
    ax.set_title(title)
    ax.legend(fontsize=9)

    # Mũi tên cải thiện
    for i, (bv, gv) in enumerate(zip(b.values, g.values)):
        if not (np.isnan(bv) or np.isnan(gv)):
            diff = gv - bv
            color = '#2ecc71' if diff > 0 else '#e74c3c'
            sign  = '+' if diff >= 0 else ''
            ax.text(x[i], max(bv, gv) + (ylim[1]-ylim[0])*0.065,
                    f'{sign}{diff*100:.1f}%\n↑' if diff > 0 else f'{sign}{diff*100:.1f}%\n↓',
                    ha='center', fontsize=8.5, color=color, fontweight='bold')

plt.suptitle('So sánh hiệu suất mô hình: Dataset gốc vs GAN-augmented',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "chart5_model_comparison.png")
plt.close()
print("  ✓ chart5_model_comparison.png")

# ============================================================
# CHART 6 & 7: ROC + PR Curves — dùng .npy probability arrays
# (được lưu bởi step3_model_comparison.py, không cần load model)
# ============================================================
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score

y_test = np.load(OUTPUT_DIR / "y_test.npy")

# Map tên model → tên file npy
MODEL_FILE_MAP = {
    'RUSBoost': 'rusboost',
    'XGBoost':  'xgboost',
    'LightGBM': 'lightgbm',
}

# Kiểm tra có ít nhất 1 file .npy không
has_proba = any(
    (OUTPUT_DIR / f"proba_{v}_baseline.npy").exists() or
    (OUTPUT_DIR / f"proba_{v}_gan.npy").exists()
    for v in MODEL_FILE_MAP.values()
)

if has_proba:
    # --- Chart 6: ROC Curves ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, stage, suffix, title in [
        (axes[0], 'Baseline', 'baseline', 'ROC — Baseline (dataset gốc)'),
        (axes[1], 'GAN',      'gan',      'ROC — GAN-augmented'),
    ]:
        for model_name, color in zip(MODELS, MODEL_COLORS):
            fkey = MODEL_FILE_MAP[model_name]
            npy_path = OUTPUT_DIR / f"proba_{fkey}_{suffix}.npy"
            if not npy_path.exists():
                continue
            y_prob = np.load(npy_path)
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            ax.plot(fpr, tpr, color=color, lw=2.2, label=f'{model_name} (AUC={auc:.3f})')

        ax.plot([0,1],[0,1], 'k--', lw=1, alpha=0.35, label='Random')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(title)
        ax.legend(fontsize=9, loc='lower right')
        ax.set_aspect('equal')

    plt.suptitle('ROC Curves: Baseline vs GAN-augmented', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "chart6_roc_curves.png")
    plt.close()
    print("  ✓ chart6_roc_curves.png")

    # --- Chart 7: PR Curves ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, suffix, title in [
        (axes[0], 'baseline', 'PR Curve — Baseline (dataset gốc)'),
        (axes[1], 'gan',      'PR Curve — GAN-augmented'),
    ]:
        for model_name, color in zip(MODELS, MODEL_COLORS):
            fkey = MODEL_FILE_MAP[model_name]
            npy_path = OUTPUT_DIR / f"proba_{fkey}_{suffix}.npy"
            if not npy_path.exists():
                continue
            y_prob = np.load(npy_path)
            prec, rec, _ = precision_recall_curve(y_test, y_prob)
            ap = average_precision_score(y_test, y_prob)
            ax.plot(rec, prec, color=color, lw=2.2, label=f'{model_name} (AP={ap:.3f})')

        base_rate = y_test.mean()
        ax.axhline(base_rate, color='gray', lw=1.2, linestyle='--',
                   label=f'No-skill ({base_rate:.3f})')
        ax.set_xlim(0, 1); ax.set_ylim(0, 0.5)
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(title)
        ax.legend(fontsize=9)

    plt.suptitle('Precision-Recall Curves: Baseline vs GAN-augmented',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "chart7_pr_curves.png")
    plt.close()
    print("  ✓ chart7_pr_curves.png")
else:
    print("  [SKIP] chart6 & chart7: Chưa có file proba_*.npy")
    print("         → Chạy step3_model_comparison.py trước để tạo file này")

# ============================================================
# CHART 8: Tổng hợp improvement summary
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))

b_vals = results_df[results_df['Dataset'].str.contains('gốc')].set_index('Model')['AUC-ROC'].reindex(MODELS)
g_vals = results_df[results_df['Dataset'].str.contains('GAN')].set_index('Model')['AUC-ROC'].reindex(MODELS)
improve = ((g_vals - b_vals) / b_vals * 100).fillna(0)

colors_imp = ['#2ecc71' if v >= 0 else '#e74c3c' for v in improve.values]
bars = ax.barh(MODELS, improve.values, color=colors_imp, alpha=0.85, height=0.45, zorder=3)

for bar, val in zip(bars, improve.values):
    sign = '+' if val >= 0 else ''
    ax.text(val + (0.01 if val >= 0 else -0.01),
            bar.get_y() + bar.get_height()/2,
            f'{sign}{val:.2f}%', va='center',
            ha='left' if val >= 0 else 'right',
            fontweight='bold', fontsize=11)

ax.axvline(0, color='black', lw=1, zorder=4)
ax.set_xlabel('Thay đổi AUC-ROC (%)')
ax.set_title('Cải thiện AUC-ROC nhờ GAN Augmentation\n(+% = GAN tốt hơn Baseline)',
             fontsize=13)
ax.set_xlim(-3, 6)
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "chart8_improvement_summary.png")
plt.close()
print("  ✓ chart8_improvement_summary.png")

print()
print("=" * 50)
print("Tất cả 8 charts đã được vẽ lại!")
print(f"Xem trong: {OUTPUT_DIR}")
print("=" * 50)
