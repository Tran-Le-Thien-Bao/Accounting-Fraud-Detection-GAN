# =============================================================================
# STEP 2 — CTGAN: SINH DỮ LIỆU FRAUD TỔNG HỢP
# Đề tài: Financial Transaction Fraud Detection | IE105
#
# Ý tưởng (theo thầy):
#   Dataset cũ → CTGAN học phân phối fraud → sinh thêm mẫu fraud
#   → Dataset mới cân bằng hơn → dùng cho Step 3
#
# Cải tiến: CTGAN chỉ sinh 28 biến thô (FEATURES_28),
#   sau đó tính lại 14 financial ratios (FEATURES_14) bằng công thức toán học
#   để đảm bảo ràng buộc giữa các biến (ví dụ EBIT = ni + txt + xint).
#
# Cài trước:
#   pip install sdv ctgan
# =============================================================================

import warnings
warnings.filterwarnings('ignore')

import sys
import pickle
from pathlib import Path

# Đảm bảo terminal Windows hiển thị đúng tiếng Việt
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Tỷ lệ fraud muốn đạt sau khi augment (0.1 = 10%, 0.5 = 50% = cân bằng 1:1)
TARGET_FRAUD_RATIO = 0.5   # 50% fraud — cân bằng 1:1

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
# HELPER: TÍNH LẠI 14 FINANCIAL RATIOS TỪ 28 BIẾN THÔ
# ---------------------------------------------------------------------------
def compute_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính lại 14 financial ratios từ 28 biến kế toán thô.
    Đảm bảo ràng buộc toán học giữa các biến (EBIT = ni + txt + xint, v.v.)
    """
    df = df.copy()
    eps = 1e-9  # tránh chia 0

    df['dch_wc']      = (df['act'] - df['lct']) / (df['at'] + eps)
    df['ch_rsst']     = (df['act'] - df['che'] - df['lct'] + df['dlc']) / (df['at'] + eps)
    df['dch_rec']     = df['rect'] / (df['sale'] + eps)
    df['dch_inv']     = df['invt'] / (df['at'] + eps)
    df['soft_assets'] = (df['at'] - df['ppegt'] - df['che']) / (df['at'] + eps)
    df['ch_cs']       = df['sale'] / (df['at'] + eps)
    df['ch_cm']       = (df['sale'] - df['cogs']) / (df['sale'] + eps)
    df['ch_roa']      = df['ni'] / (df['at'] + eps)
    df['issue']       = 1  # fraud firms thường phát hành chứng khoán mới
    df['bm']          = df['ceq'] / (df['csho'] * df['prcc_f'] + eps)
    df['dpi']         = df['dp'] / (df['ppegt'] + eps)
    df['reoa']        = df['re'] / (df['at'] + eps)
    df['EBIT']        = df['ni'] + df['txt'] + df['xint']
    # ch_fcf đơn giản hóa (không có lag): (ni + dp) / at
    df['ch_fcf']      = (df['ni'] + df['dp']) / (df['at'] + eps)

    return df

# ---------------------------------------------------------------------------
# 1. LOAD TRAINING DATA (raw, chưa scale — CTGAN cần dữ liệu gốc)
# ---------------------------------------------------------------------------
print("=" * 65)
print("STEP 2: CTGAN — SINH DỮ LIỆU FRAUD TỔNG HỢP")
print("=" * 65)

train_raw_path = OUTPUT_DIR / "train_raw.csv"
if not train_raw_path.exists():
    print("[ERROR] Chưa có train_raw.csv. Hãy chạy step1_data_processing.py trước!")
    exit(1)

train_df = pd.read_csv(train_raw_path)
fraud_df = train_df[train_df['misstate'] == 1].copy()
nonfraud_df = train_df[train_df['misstate'] == 0].copy()

n_fraud    = len(fraud_df)
n_nonfraud = len(nonfraud_df)
n_train    = len(train_df)

print(f"  Train data loaded: {n_train:,} mẫu")
print(f"  Fraud thật       : {n_fraud}  ({n_fraud/n_train*100:.2f}%)")
print(f"  Non-fraud        : {n_nonfraud:,}")

# Tính số mẫu cần sinh để đạt TARGET_FRAUD_RATIO
# TARGET = n_fraud_new / (n_nonfraud + n_fraud_new)
# → n_fraud_new = TARGET * n_nonfraud / (1 - TARGET)
n_fraud_target = int(TARGET_FRAUD_RATIO * n_nonfraud / (1 - TARGET_FRAUD_RATIO))
n_to_generate  = max(0, n_fraud_target - n_fraud)

print(f"\n  Target fraud ratio : {TARGET_FRAUD_RATIO*100:.0f}%")
print(f"  Cần fraud_new      : {n_fraud_target}")
print(f"  Cần sinh thêm      : {n_to_generate}")

# ---------------------------------------------------------------------------
# 2. TRAIN CTGAN TRÊN FRAUD SAMPLES (chỉ 28 biến thô)
#    Nếu model đã tồn tại thì load lại để tiết kiệm thời gian
# ---------------------------------------------------------------------------
print()

try:
    from ctgan import CTGAN

    ctgan_model_path = OUTPUT_DIR / "ctgan_model.pkl"

    if ctgan_model_path.exists():
        print("  Tìm thấy ctgan_model.pkl — đang load model đã train ...")
        with open(ctgan_model_path, "rb") as f:
            ctgan = pickle.load(f)
        print("  CTGAN model loaded từ outputs/ctgan_model.pkl")
    else:
        print("  Đang train CTGAN trên 28 biến thô của fraud samples ...")
        print("  (Có thể mất 5–15 phút tùy máy)")
        print()

        # Chỉ fit trên FEATURES_28 — không có discrete_columns vì 'issue'
        # sẽ được tính lại bằng công thức (gán cố định = 1)
        ctgan = CTGAN(
            epochs=300,          # Tăng lên 500 nếu muốn chất lượng cao hơn
            batch_size=500,
            generator_dim=(256, 256),
            discriminator_dim=(256, 256),
            verbose=True,
        )

        ctgan.fit(fraud_df[FEATURES_28])

        # Lưu model CTGAN để dùng lại mà không phải train lại
        with open(ctgan_model_path, "wb") as f:
            pickle.dump(ctgan, f)
        print("\n  CTGAN trained & saved → outputs/ctgan_model.pkl")

except ImportError:
    print("[ERROR] ctgan chưa cài. Chạy: pip install ctgan")
    exit(1)

# ---------------------------------------------------------------------------
# 3. SINH DỮ LIỆU FRAUD TỔNG HỢP + TÍNH LẠI 14 RATIOS
# ---------------------------------------------------------------------------
print()
print(f"  Đang sinh {n_to_generate:,} mẫu fraud tổng hợp ...")

# CTGAN sinh 28 biến thô
synthetic_fraud = ctgan.sample(n_to_generate)

print(f"  Sinh xong: {len(synthetic_fraud):,} mẫu (28 biến thô)")

# Tính lại 14 financial ratios từ 28 biến thô vừa sinh
print("  Đang tính lại 14 financial ratios từ công thức toán học ...")
synthetic_fraud = compute_ratios(synthetic_fraud)

# Clip các ratio bất thường về khoảng hợp lý [1%, 99%] của fraud thật
print("  Đang clip các ratio về khoảng [1%, 99%] của fraud thật ...")
for feat in FEATURES_14:
    lo = fraud_df[feat].quantile(0.01)
    hi = fraud_df[feat].quantile(0.99)
    synthetic_fraud[feat] = synthetic_fraud[feat].clip(lo, hi)

synthetic_fraud['misstate'] = 1  # gán nhãn fraud

print(f"  Hoàn thành: {len(synthetic_fraud):,} mẫu với đầy đủ 42 features")

# Lưu synthetic data riêng
synthetic_fraud.to_csv(OUTPUT_DIR / "synthetic_fraud_samples.csv", index=False)
print("  Saved: synthetic_fraud_samples.csv → outputs/")

# ---------------------------------------------------------------------------
# 4. ĐÁNH GIÁ CHẤT LƯỢNG DỮ LIỆU SINH RA
#    So sánh phân phối statistical giữa fraud thật vs fraud giả
# ---------------------------------------------------------------------------
print()
print("=" * 65)
print("  ĐÁNH GIÁ CHẤT LƯỢNG SYNTHETIC DATA")
print("=" * 65)

# So sánh mean và std — gồm cả biến thô lẫn ratios đã tính lại
key_feats = ['ch_rsst', 'dch_rec', 'soft_assets', 'reoa', 'EBIT',
             'act', 'sale', 'ni', 'at']

comparison = pd.DataFrame({
    'Feature': key_feats,
    'Real_mean':  [fraud_df[f].mean() for f in key_feats],
    'Synth_mean': [synthetic_fraud[f].mean() for f in key_feats],
    'Real_std':   [fraud_df[f].std()  for f in key_feats],
    'Synth_std':  [synthetic_fraud[f].std()  for f in key_feats],
})
comparison['Mean_diff%'] = abs(
    (comparison['Synth_mean'] - comparison['Real_mean']) /
    (comparison['Real_mean'].abs() + 1e-9) * 100
).round(2)
comparison['Source'] = comparison['Feature'].apply(
    lambda feat: 'ratio (computed)' if feat in FEATURES_14 else 'raw (CTGAN)'
)

print()
print(comparison.to_string(index=False))
print()
print(f"  Mean difference trung bình: {comparison['Mean_diff%'].mean():.2f}%")
print("  Ratios được tính lại bằng công thức → đảm bảo ràng buộc toán học")
print("  Biến thô (CTGAN): phụ thuộc vào chất lượng học của model")

comparison.to_csv(OUTPUT_DIR / "ctgan_quality_check.csv", index=False)

# Biểu đồ so sánh phân phối
fig, axes = plt.subplots(2, 5, figsize=(20, 7))
axes = axes.flatten()
for i, feat in enumerate(key_feats):
    ax = axes[i]
    r_vals = fraud_df[feat].clip(fraud_df[feat].quantile(0.05),
                                  fraud_df[feat].quantile(0.95))
    s_vals = synthetic_fraud[feat].clip(r_vals.min(), r_vals.max())
    ax.hist(r_vals, bins=30, alpha=0.6, color='#e74c3c', label='Fraud thật', density=True)
    ax.hist(s_vals, bins=30, alpha=0.6, color='#3498db', label='Fraud giả (GAN)', density=True)
    src = 'ratio' if feat in FEATURES_14 else 'raw'
    ax.set_title(f"{feat} ({src})", fontsize=9)
    ax.legend(fontsize=7)

# Ẩn ô thừa
for j in range(len(key_feats), len(axes)):
    axes[j].set_visible(False)

plt.suptitle('CTGAN Quality: Phân phối Fraud thật vs Fraud tổng hợp\n'
             '(Ratios tính lại bằng công thức; Biến thô do CTGAN sinh)',
             y=1.01, fontsize=12)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "ctgan_quality_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("  [Chart] ctgan_quality_comparison.png saved")

# ---------------------------------------------------------------------------
# 5. TẠO DATASET MỚI (CÂN BẰNG) ĐỂ DÙNG Ở STEP 3
# ---------------------------------------------------------------------------
print()
print("=" * 65)
print("  TẠO DATASET MỚI")
print("=" * 65)

# Gộp: non-fraud gốc + fraud gốc + fraud tổng hợp
augmented_train = pd.concat([
    nonfraud_df[ALL_FEATURES + ['misstate']],
    fraud_df[ALL_FEATURES + ['misstate']],
    synthetic_fraud[ALL_FEATURES + ['misstate']],
], ignore_index=True)

# Shuffle
augmented_train = augmented_train.sample(frac=1, random_state=42).reset_index(drop=True)

n_new        = len(augmented_train)
n_fraud_new  = augmented_train['misstate'].sum()
n_nf_new     = (augmented_train['misstate'] == 0).sum()

print(f"\n  Dataset mới:")
print(f"    Tổng mẫu   : {n_new:,}")
print(f"    Fraud      : {n_fraud_new:,}  ({n_fraud_new/n_new*100:.1f}%)")
print(f"    Non-fraud  : {n_nf_new:,}  ({n_nf_new/n_new*100:.1f}%)")

augmented_train.to_csv(OUTPUT_DIR / "train_augmented.csv", index=False)
print("  Saved: train_augmented.csv → outputs/")

print()
print("=" * 65)
print("STEP 2 HOÀN THÀNH ✓")
print("Tiếp theo: chạy  python step3_model_comparison.py")
print("=" * 65)
