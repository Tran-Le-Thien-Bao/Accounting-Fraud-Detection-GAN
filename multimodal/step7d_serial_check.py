# =============================================================================
# STEP 7d (MULTIMODAL) — KIỂM TRA RÒ RỈ DO GIAN LẬN KÉO DÀI (SERIAL FRAUD)
# Đề tài: Financial Transaction Fraud Detection | IE105 — nhánh Multimodal
#
# Trên mẫu ghép cặp có text (step7b), một số vụ AAER kéo dài từ train sang test:
#   - 90/348 dòng fraud train thuộc vụ còn fraud ở test  → gán lại nhãn 0 (theo
#     cách xử lý serial fraud bằng p_aaer của Bao et al.)
#   - 76/233 dòng fraud test thuộc vụ đã là fraud ở train → bỏ khi đánh giá UNSEEN
# Văn bản MD&A của cùng công ty qua các năm rất giống nhau → FinBERT có thể "nhận ra
# công ty". Script so sánh A (số) / B (số + FinBERT) / C (chỉ FinBERT) trong 4 tình
# huống: nhãn gốc|gán lại × đánh giá FULL|UNSEEN. 5 seed XGBoost, xác suất trung
# bình 5 seed, CI95 bootstrap ghép cặp theo công ty (2000 lần) cho ΔAUC, ΔAP.
#
# Mốc so sánh thứ hai, A_full: vẫn 42 biến số như A, nhưng học TOÀN BỘ train 1991–2001 của
# dataset (67.166 dòng) thay vì hơn một nghìn dòng có văn bản. A bị thiệt vì chỉ được học mẫu nhỏ,
# trong khi mô hình số không cần văn bản nên không có lý do gì phải bỏ các dòng còn lại. Văn bản
# chỉ thực sự có ích khi B hơn cả A_full. Trọng số mỗi dòng gian lận giữ đúng như A và B.
#
# Chạy: python multimodal\step7d_serial_check.py
# Output: multimodal/outputs/v2/serial_check.csv
# =============================================================================
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from step7b_matched_fusion import (  # noqa: E402
    ALL_FEATURES, DATA_PATH, MM_OUT_DIR, fit_predict_xgb, make_xgb, paired_bootstrap_delta,
    prepare_data, scale_tabular,
)

SEEDS = [0, 1, 2, 3, 4]


def serial_labels(d):
    """Hai mask trên toàn mẫu: fraud train thuộc vụ còn kéo dài sang test (gán lại nhãn 0),
    và fraud test thuộc vụ đã là fraud ở train (bỏ khi đánh giá UNSEEN)."""
    keys = pd.read_csv(DATA_PATH, usecols=["gvkey", "fyear", "p_aaer"]).drop_duplicates(["gvkey", "fyear"])
    df = d["df"].merge(keys, on=["gvkey", "fyear"], how="left", validate="one_to_one")
    tr, te, y = d["tr"], d["te"], d["y"]
    test_aaer = set(df.loc[te & (y == 1), "p_aaer"].dropna())
    train_aaer = set(df.loc[tr & (y == 1), "p_aaer"].dropna())
    recode = tr & (y == 1) & df["p_aaer"].isin(test_aaer).values
    seen = te & (y == 1) & df["p_aaer"].isin(train_aaer).values
    return recode, seen


def full_train():
    """42 biến số của toàn bộ train 1991–2001, nhãn, và mask dòng fraud thuộc vụ còn kéo dài sang test."""
    full = pd.read_csv(DATA_PATH, usecols=["gvkey", "fyear", "misstate", "p_aaer"] + ALL_FEATURES)
    fraud = full["misstate"] == 1
    test_aaer = set(full.loc[fraud & full["fyear"].between(2003, 2008), "p_aaer"].dropna())
    recode = fraud & full["p_aaer"].isin(test_aaer)
    tr = full["fyear"].between(1991, 2001)
    return scale_tabular(full[tr]), fraud[tr].values.astype(int), recode[tr].values


def delta_cols(name, yy, p_new, p_ref, firms):
    """Bốn cột ΔAUC, ΔAP kèm CI95 của p_new so với p_ref."""
    ci = paired_bootstrap_delta(yy, p_new, p_ref, firms)
    return {
        f"ΔAUC_{name}": round(roc_auc_score(yy, p_new) - roc_auc_score(yy, p_ref), 4),
        f"ΔAUC_{name}_CI95": f"[{ci['auc_ci'][0]:+.4f}, {ci['auc_ci'][1]:+.4f}]",
        f"ΔAP_{name}": round(average_precision_score(yy, p_new) - average_precision_score(yy, p_ref), 4),
        f"ΔAP_{name}_CI95": f"[{ci['ap_ci'][0]:+.4f}, {ci['ap_ci'][1]:+.4f}]",
    }


def main():
    d = prepare_data()
    tr, te, y = d["tr"], d["te"], d["y"]
    recode, seen = serial_labels(d)
    print(f"  Fraud train: {int((tr & (y == 1)).sum())}, gán lại nhãn 0: {int(recode.sum())}")
    print(f"  Fraud test : {int((te & (y == 1)).sum())}, thuộc vụ đã thấy ở train: {int(seen.sum())}")

    X_full, y_full, recode_full = full_train()
    print(f"  A_full học {len(y_full):,} dòng, {y_full.sum()} fraud, gán lại nhãn 0: {int(recode_full.sum())}")

    feats = {"A": d["X_tab"], "B": np.hstack([d["X_tab"], d["text_pca"]]), "C": d["text_pca"]}
    labels = {"gốc": (y, y_full), "gán lại (serial)": (np.where(recode, 0, y), np.where(recode_full, 0, y_full))}
    probs = {}
    for lab, (yy, yy_full) in labels.items():
        for k, X in feats.items():
            probs[(lab, k)] = np.mean([fit_predict_xgb(X[tr], yy[tr], X[te], seed=s) for s in SEEDS], axis=0)
        probs[(lab, "A_full")] = np.mean(
            [make_xgb(yy[tr], s).fit(X_full, yy_full).predict_proba(d["X_tab"][te])[:, 1] for s in SEEDS], axis=0)

    y_te, keep, firms = y[te], ~seen[te], d["firm"][te]
    rows = []
    for lab in labels:
        for ev, msk in [("FULL", np.ones(len(y_te), bool)), ("UNSEEN", keep)]:
            yy = y_te[msk]
            r = {"Nhãn train": lab, "Đánh giá": ev, "n_test": int(msk.sum()), "n_fraud": int(yy.sum()),
                 "AP_ngẫu_nhiên": round(yy.mean(), 4)}
            for k in ("A", "B", "C", "A_full"):
                p = probs[(lab, k)][msk]
                r[f"AUC_{k}"] = round(roc_auc_score(yy, p), 4)
                r[f"AP_{k}"] = round(average_precision_score(yy, p), 4)
            for ref in ("A", "A_full"):
                r.update(delta_cols(f"B-{ref}", yy, probs[(lab, "B")][msk], probs[(lab, ref)][msk], firms[msk]))
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(MM_OUT_DIR / "serial_check.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
