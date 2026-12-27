from __future__ import annotations
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
# =============================================================================
# BUILD MATCHED SAMPLE — Case-control pair cho thí nghiệm Multimodal
#
# Logic:
#   - Lọc fyear 1996-2001 (train) và 2003-2008 (test)  ← EDGAR có data từ 1996
#   - Giữ TẤT CẢ fraud (misstate==1)
#   - Lấy non-fraud (misstate==0) gấp 3 lần, stratified theo năm
#   - Thêm cột split = "train" | "test"
#   - Lưu multimodal/outputs/matched_sample.csv
#
# Vì cả hai lớp đều được fetch, cờ has_text KHÔNG tương quan với nhãn
# → không rò rỉ thông tin vào mô hình.
# =============================================================================

from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH    = PROJECT_ROOT / "data_FraudDetection_JAR2020.csv"
OUT_DIR      = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE     = OUT_DIR / "matched_sample.csv"

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRAIN_START, TRAIN_END = 1996, 2001   # bỏ 1991-1995 (EDGAR trống)
TEST_START,  TEST_END  = 2003, 2008
NON_FRAUD_RATIO = 3                   # non-fraud = 3 × fraud
RANDOM_STATE    = 42


def main():
    if not DATA_PATH.exists():
        sys.exit(f"[ERROR] Không thấy {DATA_PATH}. "
                 "Tải từ https://github.com/JarFraud/FraudDetection")

    df = pd.read_csv(DATA_PATH, low_memory=False)
    df["fyear"]   = df["fyear"].astype(int)
    df["gvkey"]   = df["gvkey"].astype(int)
    df["misstate"] = df["misstate"].fillna(0).astype(int)

    # --- Lọc khoảng năm ---
    in_range = (
        ((df["fyear"] >= TRAIN_START) & (df["fyear"] <= TRAIN_END))
        | ((df["fyear"] >= TEST_START) & (df["fyear"] <= TEST_END))
    )
    sub = df[in_range][["gvkey", "fyear", "misstate"]].drop_duplicates()

    # --- Tách fraud / non-fraud ---
    fraud     = sub[sub["misstate"] == 1].copy()
    non_fraud = sub[sub["misstate"] == 0].copy()

    # --- Lấy non-fraud stratified theo năm ---
    parts = []
    for yr, yr_fraud in fraud.groupby("fyear"):
        n_want = len(yr_fraud) * NON_FRAUD_RATIO
        pool   = non_fraud[non_fraud["fyear"] == yr]
        if len(pool) == 0:
            continue
        n_take = min(n_want, len(pool))
        parts.append(pool.sample(n=n_take, random_state=RANDOM_STATE))

    sampled_non_fraud = pd.concat(parts, ignore_index=True)

    # --- Gộp và thêm cột split ---
    matched = pd.concat([fraud, sampled_non_fraud], ignore_index=True)
    matched["split"] = matched["fyear"].apply(
        lambda y: "train" if y <= TRAIN_END else "test"
    )
    matched = matched.sort_values(["fyear", "gvkey"]).reset_index(drop=True)

    matched.to_csv(OUT_FILE, index=False)

    # --- Báo cáo ---
    n_total   = len(matched)
    n_fraud   = (matched["misstate"] == 1).sum()
    n_nf      = (matched["misstate"] == 0).sum()
    n_train   = (matched["split"] == "train").sum()
    n_test    = (matched["split"] == "test").sum()

    print("=" * 55)
    print("BUILD MATCHED SAMPLE — xong")
    print("=" * 55)
    print(f"  Tổng dòng        : {n_total:,}")
    print(f"  Fraud (1)        : {n_fraud:,}")
    print(f"  Non-fraud (0)    : {n_nf:,}  (ratio ≈ {n_nf/max(n_fraud,1):.1f}×)")
    print(f"  Split train      : {n_train:,}")
    print(f"  Split test       : {n_test:,}")
    print()
    print("  Phân bố theo năm:")
    yr_tbl = (
        matched
        .groupby("fyear")
        .agg(total=("misstate", "count"),
             fraud=("misstate", "sum"))
        .assign(non_fraud=lambda d: d["total"] - d["fraud"])
    )
    print(yr_tbl.to_string())
    print()
    print(f"  Lưu: {OUT_FILE}")
    print("=" * 55)


if __name__ == "__main__":
    main()
