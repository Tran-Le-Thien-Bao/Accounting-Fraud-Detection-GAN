# =============================================================================
# GENERATE CHARTS — Vẽ lại toàn bộ biểu đồ với style chuyên nghiệp
# Chạy: python generate_charts.py
# Yêu cầu: pip install seaborn --upgrade
# =============================================================================

import sys
# Fix UTF-8 output trên Windows console (cp1252 → utf-8)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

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
from sklearn.metrics import (roc_curve, roc_auc_score,
                             precision_recall_curve, average_precision_score)
import seaborn as sns

# Publication-ready style
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams.update({
    'font.family':        'serif',
    'font.serif':         ['DejaVu Serif', 'Times New Roman', 'Georgia'],
    'font.size':          12,
    'axes.titlesize':     14,
    'axes.titleweight':   'bold',
    'axes.labelsize':     12,
    'xtick.labelsize':    10,
    'ytick.labelsize':    10,
    'legend.fontsize':    10,
    'legend.framealpha':  0.9,
    'figure.dpi':         150,
    'savefig.dpi':        300,
    'savefig.bbox':       'tight',
    'savefig.facecolor':  'white',
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'grid.alpha':         0.4,
    'grid.linestyle':     '--',
})

# Color palette nhất quán xuyên suốt tất cả charts
PALETTE = {
    'baseline':  '#6C757D',   # xám — baseline
    'gan':       '#C0392B',   # đỏ đậm — GAN-augmented
    'fraud':     '#E74C3C',   # đỏ — fraud
    'nonfraud':  '#2980B9',   # xanh — non-fraud
    'highlight': '#F39C12',   # cam — highlight/annotation
    'positive':  '#27AE60',   # xanh lá — cải thiện
    'negative':  '#E74C3C',   # đỏ — giảm
    'neutral':   '#95A5A6',   # xám nhạt
}

OUTPUT_DIR = Path(__file__).parent / "outputs"

# Alias backward compat
C_BASELINE   = PALETTE['baseline']
C_GAN        = PALETTE['gan']
C_FRAUD      = PALETTE['fraud']
C_NFRAUD     = PALETTE['nonfraud']
MODELS       = ['RUSBoost', 'XGBoost', 'LightGBM']
MODEL_COLORS = ['#5B8DB8', '#E07B39', '#4BAE8A']


def add_caption(ax):
    """Thêm caption nhỏ ở góc dưới phải (subplot cuối hoặc axes chính)."""
    ax.text(1.0, -0.12,
            'IE105 — Fraud Detection | Bao et al. (2020)',
            transform=ax.transAxes, ha='right', fontsize=8,
            color='gray', fontstyle='italic')


print("Đang vẽ lại toàn bộ charts...")

# ============================================================
# CHART 1: Fraud rate theo năm
# ============================================================
df_raw  = pd.read_csv(Path(__file__).parent / "data_FraudDetection_JAR2020.csv")
by_year = df_raw.groupby('fyear')['misstate'].agg(fraud='sum', total='count')
by_year['rate'] = by_year['fraud'] / by_year['total'] * 100

fig, ax = plt.subplots(figsize=(13, 5))

train_years = by_year[by_year.index <= 2001]
test_years  = by_year[(by_year.index >= 2003) & (by_year.index <= 2008)]
other_years = by_year[~by_year.index.isin(
    list(train_years.index) + list(test_years.index))]

# Bars
ax.bar(train_years.index, train_years['rate'], color=C_BASELINE, alpha=0.85,
       label='Train (1991–2001)', zorder=3)
ax.bar(test_years.index,  test_years['rate'],  color=C_GAN,      alpha=0.85,
       label='Test (2003–2008)',  zorder=3)
ax.bar(other_years.index, other_years['rate'], color=PALETTE['neutral'], alpha=0.6,
       label='Ngoài phạm vi',     zorder=3)

# fill_between tô nhẹ vùng train / test
YLIM_TOP = 1.68
if len(train_years) > 0:
    ax.fill_between(
        [train_years.index.min() - 0.5, train_years.index.max() + 0.5],
        0, YLIM_TOP,
        color=C_BASELINE, alpha=0.07, zorder=1
    )
if len(test_years) > 0:
    ax.fill_between(
        [test_years.index.min() - 0.5, test_years.index.max() + 0.5],
        0, YLIM_TOP,
        color=C_GAN, alpha=0.07, zorder=1
    )

# Gap marker
ax.axvline(2001.5, color='#333333', linestyle='--', lw=1.5, zorder=4)
ax.axvline(2002.5, color='#333333', linestyle='--', lw=1.5, zorder=4)
ax.text(2001.60, 1.30, 'Gap\n2002', fontsize=9, color='#555555', ha='left')

# Số lượng fraud label trên mỗi bar có fraud > 0
for idx, row in by_year.iterrows():
    if row['fraud'] > 0:
        ax.text(idx, row['rate'] + 0.03, f"{int(row['fraud'])}",
                ha='center', va='bottom', fontsize=7, color='#333333')

ax.set_xlabel('Năm tài chính')
ax.set_ylabel('Tỷ lệ fraud (%)')
ax.set_xticks(range(1990, 2015, 2))
ax.legend(loc='upper left')
ax.set_ylim(0, YLIM_TOP)

# Annotation Dot-com Bubble với mũi tên
rate_2001 = by_year.loc[2001, 'rate'] if 2001 in by_year.index else 1.27
ax.annotate(
    'Dot-com Bubble\n(2000–2002)',
    xy=(2001, rate_2001),
    xytext=(1995.5, 1.52),
    arrowprops=dict(arrowstyle='->', color='#555555', lw=1.2,
                    connectionstyle='arc3,rad=0.1'),
    fontsize=9, color='#555555', ha='center',
)

add_caption(ax)
fig.suptitle('Tỷ lệ gian lận kế toán theo năm (1990–2014)',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout(pad=2.0)
plt.savefig(OUTPUT_DIR / "chart1_fraud_by_year.png", dpi=300)
plt.savefig(OUTPUT_DIR / "chart1_fraud_by_year.pdf")
plt.close()
print("  ✓ chart1_fraud_by_year.png + .pdf")

# ============================================================
# CHART 2: Class imbalance
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

counts = df_raw['misstate'].value_counts().sort_index()

# Subplot trái: bar chart
ax = axes[0]
bars = ax.bar(
    ['Non-fraud (0)', 'Fraud (1)'],
    [counts[0], counts[1]],
    color=[PALETTE['nonfraud'], PALETTE['fraud']],
    width=0.5, alpha=0.88, zorder=3
)
ax.set_title('Số lượng mẫu theo nhãn')
ax.set_ylabel('Số mẫu')
for bar, val in zip(bars, [counts[0], counts[1]]):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 800,
            f'{val:,}', ha='center', fontweight='bold', fontsize=13)
ax.set_ylim(0, 165000)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

# Subplot phải: donut chart (explode nhẹ phần fraud)
ax2 = axes[1]
ax2.grid(False)
explode     = (0.0, 0.06)
wedge_props = dict(width=0.45, edgecolor='white', linewidth=2)
wedges, texts, autotexts = ax2.pie(
    [counts[0], counts[1]],
    labels=['Non-fraud\n(99.34%)', 'Fraud\n(0.66%)'],
    autopct='%1.2f%%',
    colors=[PALETTE['nonfraud'], PALETTE['fraud']],
    startangle=90,
    explode=explode,
    wedgeprops=wedge_props,
    textprops={'fontsize': 11},
    pctdistance=0.75,
)
for at in autotexts:
    at.set_fontweight('bold')
    at.set_fontsize(11)
ax2.set_title('Tỷ lệ phân phối nhãn')

add_caption(axes[-1])
fig.suptitle('Class Imbalance — Dataset gốc (146,045 mẫu)',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout(pad=2.0)
plt.savefig(OUTPUT_DIR / "chart2_class_imbalance.png", dpi=300)
plt.savefig(OUTPUT_DIR / "chart2_class_imbalance.pdf")
plt.close()
print("  ✓ chart2_class_imbalance.png + .pdf")

# ============================================================
# CHART 3: So sánh phân phối key features (KDE)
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

fig, axes = plt.subplots(1, 5, figsize=(22, 5))
for ax, (feat, label) in zip(axes, key_features):
    for data, color, name in [
        (nonfraud_df[feat], PALETTE['nonfraud'], 'Non-fraud'),
        (fraud_df[feat],    PALETTE['fraud'],    'Fraud'),
    ]:
        vals = data.dropna()
        lo, hi = vals.quantile(0.05), vals.quantile(0.95)
        vals_c = vals.clip(lo, hi)

        # KDE thay cho histogram — đường cong mượt + fill alpha
        sns.kdeplot(vals_c, ax=ax, color=color, label=name,
                    linewidth=2, fill=True, alpha=0.3)

        # Đường dashed vertical tại median
        med = vals_c.median()
        ax.axvline(med, color=color, linestyle='--', lw=1.3, alpha=0.75)

    ax.set_title(label, fontsize=11, pad=6)
    ax.set_xlabel(feat, fontsize=9)
    ax.legend(fontsize=8)
    ax.set_ylabel('Mật độ' if feat == key_features[0][0] else '')

add_caption(axes[-1])
fig.suptitle('Phân phối features: Fraud vs Non-fraud',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout(pad=2.0)
plt.savefig(OUTPUT_DIR / "chart3_feature_distributions.png", dpi=300)
plt.savefig(OUTPUT_DIR / "chart3_feature_distributions.pdf")
plt.close()
print("  ✓ chart3_feature_distributions.png + .pdf")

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

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.flatten()

    for ax, (feat, label) in zip(axes_flat, gan_feats):
        r  = real_df[feat].dropna()
        lo, hi = r.quantile(0.05), r.quantile(0.95)
        r_clip = r.clip(lo, hi)
        s_clip = synth_df[feat].clip(lo, hi)

        # Chuẩn hoá về [0,1] — tránh y-axis quá nhỏ với sale, at
        span   = (hi - lo) if (hi - lo) > 0 else 1
        r_norm = (r_clip - lo) / span
        s_norm = (s_clip - lo) / span

        # KDE plots với fill
        sns.kdeplot(r_norm, ax=ax, color=PALETTE['fraud'],
                    label='Fraud thật', linewidth=2, fill=True, alpha=0.35)
        sns.kdeplot(s_norm, ax=ax, color='#7B68EE',
                    label='Fraud tổng hợp (CTGAN)', linewidth=2, fill=True, alpha=0.35)

        ax.set_title(label, fontsize=11)
        ax.set_xlabel('Giá trị chuẩn hoá [0–1]', fontsize=9)
        ax.set_ylabel('Mật độ', fontsize=9)
        ax.legend(fontsize=8)

        # Range info góc trên phải
        ax.text(0.97, 0.97, f'min≈{lo:.2g}\nmax≈{hi:.2g}',
                transform=ax.transAxes, fontsize=7.5, va='top', ha='right',
                color='#555555')

        # Tính Mean_diff% → label Good / Fair / Poor
        mean_diff_pct = (abs(s_norm.mean() - r_norm.mean())
                         / (abs(r_norm.mean()) + 1e-8) * 100)
        if mean_diff_pct < 30:
            qlabel, qcolor = 'Good', PALETTE['positive']
        elif mean_diff_pct <= 70:
            qlabel, qcolor = 'Fair', PALETTE['highlight']
        else:
            qlabel, qcolor = 'Poor', PALETTE['negative']

        ax.text(0.97, 0.76, qlabel,
                transform=ax.transAxes, fontsize=12, fontweight='bold',
                va='top', ha='right', color=qcolor,
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                          edgecolor=qcolor, alpha=0.85))

    add_caption(axes_flat[-1])
    fig.suptitle('CTGAN Quality Check — Phân phối Fraud thật vs Tổng hợp',
                 fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout(pad=2.0)
    plt.savefig(OUTPUT_DIR / "chart4_ctgan_quality.png", dpi=300)
    plt.savefig(OUTPUT_DIR / "chart4_ctgan_quality.pdf")
    plt.close()
    print("  ✓ chart4_ctgan_quality.png + .pdf")

# ============================================================
# CHART 5: Comparison — AUC & Avg Precision (grouped bar)
# ============================================================
results_df = pd.read_csv(OUTPUT_DIR / "comparison_results.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, (metric, title, ylim, fmt) in zip(axes, [
    ('AUC-ROC',       'AUC-ROC',          (0.60, 0.82), '.4f'),
    ('Avg Precision', 'Average Precision', (0.0,  0.05), '.4f'),
]):
    baseline = results_df[results_df['Dataset'].str.contains('gốc')]
    gan      = results_df[results_df['Dataset'].str.contains('GAN')]

    b = baseline.set_index('Model')[metric].reindex(MODELS)
    g = gan.set_index('Model')[metric].reindex(MODELS)

    x = np.arange(len(MODELS))
    w = 0.32

    bars_b = ax.bar(x - w/2, b.values, w,
                    label='Baseline (dataset gốc)',
                    color=PALETTE['baseline'], alpha=0.88, zorder=3)
    bars_g = ax.bar(x + w/2, g.values, w,
                    label='GAN-augmented',
                    color=PALETTE['gan'], alpha=0.88, zorder=3)

    # Đường ngang baseline tham chiếu
    baseline_mean = float(np.nanmean(b.values))
    ax.axhline(baseline_mean, color=PALETTE['baseline'], lw=1.2,
               linestyle=':', alpha=0.75, zorder=2,
               label=f'Baseline mean ({baseline_mean:{fmt}})')

    # Label trên cột
    for bar in list(bars_b) + list(bars_g):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2,
                h + (ylim[1] - ylim[0]) * 0.015,
                f'{h:{fmt}}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=11)
    ax.set_ylim(ylim)
    ax.set_title(title)
    ax.legend(fontsize=8.5)

    # Annotation cải thiện % — ax.annotate() với arrowprops
    y_range = ylim[1] - ylim[0]
    for i, (bv, gv) in enumerate(zip(b.values, g.values)):
        if not (np.isnan(bv) or np.isnan(gv)):
            diff      = gv - bv
            color     = PALETTE['positive'] if diff >= 0 else PALETTE['negative']
            sign      = '+' if diff >= 0 else ''
            label_str = f'{sign}{diff * 100:.1f}%'
            bar_top   = max(bv, gv)

            ax.annotate(
                label_str,
                xy=(x[i], bar_top + y_range * 0.03),
                xytext=(x[i], bar_top + y_range * 0.13),
                ha='center', va='center',
                fontsize=9, color=color, fontweight='bold',
                arrowprops=dict(
                    arrowstyle='->',
                    color=color, lw=1.5,
                    connectionstyle='arc3,rad=0',
                ),
            )

add_caption(axes[-1])
fig.suptitle('So sánh hiệu suất mô hình: Dataset gốc vs GAN-augmented',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout(pad=2.0)
plt.savefig(OUTPUT_DIR / "chart5_model_comparison.png", dpi=300)
plt.savefig(OUTPUT_DIR / "chart5_model_comparison.pdf")
plt.close()
print("  ✓ chart5_model_comparison.png + .pdf")

# ============================================================
# CHART 6 & 7: ROC + PR Curves — dùng .npy probability arrays
# ============================================================
MODEL_FILE_MAP = {
    'RUSBoost': 'rusboost',
    'XGBoost':  'xgboost',
    'LightGBM': 'lightgbm',
}

_y_test_path = OUTPUT_DIR / "y_test.npy"
has_proba = (
    _y_test_path.exists() and
    any(
        (OUTPUT_DIR / f"proba_{v}_baseline.npy").exists() or
        (OUTPUT_DIR / f"proba_{v}_gan.npy").exists()
        for v in MODEL_FILE_MAP.values()
    )
)

if has_proba:
    y_test = np.load(_y_test_path)

    # --- Chart 6: ROC Curves ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, suffix, title in [
        (axes[0], 'baseline', 'ROC — Baseline (dataset gốc)'),
        (axes[1], 'gan',      'ROC — GAN-augmented'),
    ]:
        panel_best_auc   = -1
        panel_best_curve = None   # (fpr, tpr, color)

        for model_name, color in zip(MODELS, MODEL_COLORS):
            fkey     = MODEL_FILE_MAP[model_name]
            npy_path = OUTPUT_DIR / f"proba_{fkey}_{suffix}.npy"
            if not npy_path.exists():
                continue
            y_prob               = np.load(npy_path)
            fpr, tpr, thresholds = roc_curve(y_test, y_prob)
            auc                  = roc_auc_score(y_test, y_prob)
            ax.plot(fpr, tpr, color=color, lw=2.2,
                    label=f'{model_name} (AUC={auc:.3f})')

            # Điểm tối ưu — Youden's J
            j_idx = int(np.argmax(tpr - fpr))
            ax.scatter(fpr[j_idx], tpr[j_idx], color=color, s=65,
                       zorder=5, edgecolors='white', linewidth=1.5)

            if auc > panel_best_auc:
                panel_best_auc   = auc
                panel_best_curve = (fpr, tpr, color)

        # Tô vùng dưới đường ROC tốt nhất (GAN panel)
        if suffix == 'gan' and panel_best_curve is not None:
            bfpr, btpr, bcol = panel_best_curve
            ax.fill_between(bfpr, btpr, alpha=0.08, color=bcol)

        ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.35, label='Random')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(title)
        ax.legend(fontsize=9, loc='lower right',
                  frameon=True, framealpha=0.9, edgecolor='#cccccc')
        ax.set_aspect('equal')

    add_caption(axes[-1])
    fig.suptitle('ROC Curves: Baseline vs GAN-augmented',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout(pad=2.0)
    plt.savefig(OUTPUT_DIR / "chart6_roc_curves.png", dpi=300)
    plt.savefig(OUTPUT_DIR / "chart6_roc_curves.pdf")
    plt.close()
    print("  ✓ chart6_roc_curves.png + .pdf")

    # --- Chart 7: PR Curves ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    base_rate = float(y_test.mean())

    for ax, suffix, title in [
        (axes[0], 'baseline', 'PR Curve — Baseline (dataset gốc)'),
        (axes[1], 'gan',      'PR Curve — GAN-augmented'),
    ]:
        panel_best_ap = -1
        panel_best_pr = None   # (rec, prec, color)

        for model_name, color in zip(MODELS, MODEL_COLORS):
            fkey     = MODEL_FILE_MAP[model_name]
            npy_path = OUTPUT_DIR / f"proba_{fkey}_{suffix}.npy"
            if not npy_path.exists():
                continue
            y_prob        = np.load(npy_path)
            prec, rec, _  = precision_recall_curve(y_test, y_prob)
            ap            = average_precision_score(y_test, y_prob)
            ax.plot(rec, prec, color=color, lw=2.2,
                    label=f'{model_name} (AP={ap:.3f})')

            if ap > panel_best_ap:
                panel_best_ap = ap
                panel_best_pr = (rec, prec, color)

        # Tô vùng dưới đường PR tốt nhất (GAN panel)
        if suffix == 'gan' and panel_best_pr is not None:
            br, bp, bc = panel_best_pr
            ax.fill_between(br, bp, alpha=0.08, color=bc)

        # No-skill baseline + annotation
        ax.axhline(base_rate, color=PALETTE['neutral'], lw=1.5,
                   linestyle='--', zorder=2)
        ax.annotate(
            f'No-skill baseline ({base_rate:.3f})',
            xy=(0.55, base_rate),
            xytext=(0.55, base_rate + 0.030),
            ha='center', fontsize=8.5, color='gray',
            arrowprops=dict(arrowstyle='->', color='gray', lw=1.0),
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 0.5)
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(title)
        ax.legend(fontsize=9, loc='upper right',
                  frameon=True, framealpha=0.9, edgecolor='#cccccc')

    add_caption(axes[-1])
    fig.suptitle('Precision-Recall Curves: Baseline vs GAN-augmented',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout(pad=2.0)
    plt.savefig(OUTPUT_DIR / "chart7_pr_curves.png", dpi=300)
    plt.savefig(OUTPUT_DIR / "chart7_pr_curves.pdf")
    plt.close()
    print("  ✓ chart7_pr_curves.png + .pdf")
else:
    print("  [SKIP] chart6 & chart7: Chưa có file y_test.npy hoặc proba_*.npy")
    print("         → Chạy step3_model_comparison.py trước để tạo các file này")

# ============================================================
# CHART 8: Tổng hợp improvement summary
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))

b_vals  = (results_df[results_df['Dataset'].str.contains('gốc')]
           .set_index('Model')['AUC-ROC'].reindex(MODELS))
g_vals  = (results_df[results_df['Dataset'].str.contains('GAN')]
           .set_index('Model')['AUC-ROC'].reindex(MODELS))
improve = ((g_vals - b_vals) / b_vals * 100).fillna(0)

colors_imp = [PALETTE['positive'] if v >= 0 else PALETTE['negative']
              for v in improve.values]
bars = ax.barh(MODELS, improve.values,
               color=colors_imp, alpha=0.85, height=0.45, zorder=3)

# Đường dọc tại x=0
ax.axvline(0, color='black', lw=1.5, zorder=4)

# Value label ở đầu mỗi bar
for bar, val in zip(bars, improve.values):
    sign   = '+' if val >= 0 else ''
    offset = 0.08 if val >= 0 else -0.08
    ax.text(val + offset,
            bar.get_y() + bar.get_height() / 2,
            f'{sign}{val:.2f}%', va='center',
            ha='left' if val >= 0 else 'right',
            fontweight='bold', fontsize=11)

ax.set_xlabel('Thay đổi AUC-ROC (%)')
ax.set_title('Cải thiện AUC-ROC nhờ GAN Augmentation\n(+% = GAN tốt hơn Baseline)',
             fontsize=13)
ax.set_xlim(-3, 6)
ax.invert_yaxis()

add_caption(ax)
fig.suptitle('Tổng hợp cải thiện hiệu suất: GAN vs Baseline',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout(pad=2.0)
plt.savefig(OUTPUT_DIR / "chart8_improvement_summary.png", dpi=300)
plt.savefig(OUTPUT_DIR / "chart8_improvement_summary.pdf")
plt.close()
print("  ✓ chart8_improvement_summary.png + .pdf")

print()
print("=" * 50)
print("Tất cả 8 charts đã được vẽ lại!")
print(f"Xem trong: {OUTPUT_DIR}")
print("=" * 50)
