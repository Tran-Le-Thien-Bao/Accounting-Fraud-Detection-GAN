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
# bình 5 seed, CI95 bootstrap ghép cặp (2000 lần) cho ΔAUC, ΔAP của B so với A.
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
    DATA_PATH, MM_OUT_DIR, fit_predict_xgb, paired_bootstrap_delta, prepare_data,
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


def main():
    d = prepare_data()
    tr, te, y = d["tr"], d["te"], d["y"]
    recode, seen = serial_labels(d)
    print(f"  Fraud train: {int((tr & (y == 1)).sum())}, gán lại nhãn 0: {int(recode.sum())}")
    print(f"  Fraud test : {int((te & (y == 1)).sum())}, thuộc vụ đã thấy ở train: {int(seen.sum())}")

    feats = {"A": d["X_tab"], "B": np.hstack([d["X_tab"], d["text_pca"]]), "C": d["text_pca"]}
    labels = {"gốc": y, "gán lại (serial)": np.where(recode, 0, y)}
    probs = {}
    for lab, yy in labels.items():
        for k, X in feats.items():
            probs[(lab, k)] = np.mean([fit_predict_xgb(X[tr], yy[tr], X[te], seed=s) for s in SEEDS], axis=0)

    y_te, keep = y[te], ~seen[te]
    rows = []
    for lab in labels:
        for ev, msk in [("FULL", np.ones(len(y_te), bool)), ("UNSEEN", keep)]:
            yy = y_te[msk]
            r = {"Nhãn train": lab, "Đánh giá": ev, "n_test": int(msk.sum()), "n_fraud": int(yy.sum()),
                 "AP_ngẫu_nhiên": round(yy.mean(), 4)}
            for k in "ABC":
                p = probs[(lab, k)][msk]
                r[f"AUC_{k}"] = round(roc_auc_score(yy, p), 4)
                r[f"AP_{k}"] = round(average_precision_score(yy, p), 4)
            ci = paired_bootstrap_delta(yy, probs[(lab, "B")][msk], probs[(lab, "A")][msk])
            r["ΔAUC_B-A"] = round(r["AUC_B"] - r["AUC_A"], 4)
            r["ΔAUC_CI95"] = f"[{ci['auc_ci'][0]:+.4f}, {ci['auc_ci'][1]:+.4f}]"
            r["ΔAP_B-A"] = round(r["AP_B"] - r["AP_A"], 4)
            r["ΔAP_CI95"] = f"[{ci['ap_ci'][0]:+.4f}, {ci['ap_ci'][1]:+.4f}]"
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(MM_OUT_DIR / "serial_check.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
