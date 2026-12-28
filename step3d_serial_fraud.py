# =============================================================================
# STEP 3d — PHÂN TÍCH ĐỘ NHẠY: GIAN LẬN KÉO DÀI (SERIAL FRAUD)
# Đề tài: Financial Transaction Fraud Detection | IE105
#
# Vấn đề: một vụ AAER (p_aaer) có thể kéo dài nhiều năm, trải qua cả giai đoạn
# train (1991–2001) và test (2003–2008). step1 KHÔNG xử lý điều này:
#   - 99/499 dòng fraud của train thuộc vụ AAER còn fraud ở giai đoạn test;
#   - 88/261 dòng fraud của test thuộc vụ AAER đã xuất hiện (là fraud) trong train.
# Mô hình có thể "nhận ra công ty" thay vì phát hiện gian lận mới → điểm test bị đội.
# README của Bao et al. ghi rõ biến p_aaer dùng để xử lý vấn đề serial fraud.
#
# Thiết kế (chỉ 28 biến thô, giống step3c):
#   (1) Gán lại nhãn = 0 cho 99 dòng fraud train thuộc vụ còn kéo dài sang test.
#   (2) Đánh giá trên 2 tập:
#       FULL   : toàn bộ test 2003–2008 (35.166 dòng, 261 fraud)
#       UNSEEN : bỏ 88 dòng fraud thuộc vụ đã thấy trong train → chỉ còn vụ mới
# Giới hạn: mẫu CTGAN synthetic (step2) được học từ cả 499 dòng fraud gốc, gồm 99
# dòng serial — không train lại CTGAN ở đây (không có torch trong môi trường chạy).
#
# Chạy: python step3d_serial_fraud.py   [--report]
# Output: outputs/robustness/serial_runs.csv, serial_summary.csv, serial_deltas.csv
# =============================================================================
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import step3b_robustness as s3b

N_RAW = 28
CONFIGS = ["Baseline", "SMOTE-30", "GAN-10", "GAN-30", "GAN-50"]
MODELS = ["XGBoost", "LightGBM", "RUSBoost"]
OUT = s3b.ROB_DIR


def serial_masks():
    d = pd.read_csv(s3b.OUTPUT_DIR.parent / "data_FraudDetection_JAR2020.csv",
                    usecols=["fyear", "p_aaer", "misstate"])
    d["misstate"] = d["misstate"].fillna(0).astype(int)
    tr = d[(d.fyear >= 1991) & (d.fyear <= 2001)].reset_index(drop=True)
    te = d[(d.fyear >= 2003) & (d.fyear <= 2008)].reset_index(drop=True)
    test_aaer = set(te.loc[te.misstate == 1, "p_aaer"].dropna())
    train_aaer = set(tr.loc[tr.misstate == 1, "p_aaer"].dropna())
    recode = ((tr.misstate == 1) & tr.p_aaer.isin(test_aaer)).values
    seen = ((te.misstate == 1) & te.p_aaer.isin(train_aaer)).values
    return recode, seen


def proba_path(cfg, m, seed):
    return OUT / f"serial_proba_{cfg}_{m}_s{seed}.npy"


def run():
    recode, seen = serial_masks()
    X_raw, y_raw, X_syn, X_test, y_test = s3b.load_base()
    assert len(recode) == len(y_raw) and len(seen) == len(y_test)
    y_raw = y_raw.copy()
    y_raw[recode] = 0
    print(f"  Gán lại nhãn 0 cho {recode.sum()} dòng fraud train (serial). Fraud train còn {y_raw.sum()}.")
    print(f"  Test UNSEEN: bỏ {seen.sum()} dòng fraud thuộc vụ đã thấy trong train.")
    X_raw, X_syn, X_te = X_raw[:, :N_RAW], X_syn[:, :N_RAW], X_test[:, :N_RAW]
    keep = ~seen
    rows = []
    for cfg in CONFIGS:
        for seed in s3b.SEEDS:
            X_tr, y_tr = s3b.build_train(cfg, seed, X_raw, y_raw, X_syn)
            spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
            for m in MODELS:
                if m == "RUSBoost" and cfg != "Baseline":
                    continue
                model = s3b.make_model(m, spw, seed)
                model.fit(X_tr, y_tr)
                p = model.predict_proba(X_te)[:, 1].astype(np.float32)
                np.save(proba_path(cfg, m, seed), p)
                for ev, msk in [("FULL", np.ones_like(keep)), ("UNSEEN", keep)]:
                    yy, pp = y_test[msk], p[msk]
                    rows.append({"Eval": ev, "Config": cfg, "Model": m, "Seed": seed,
                                 "AUC": roc_auc_score(yy, pp), "AP": average_precision_score(yy, pp),
                                 "P@1%": s3b.precision_at_top(yy, pp)})
                print(f"  {cfg:9s} {m:9s} seed={seed}  FULL AUC={rows[-2]['AUC']:.4f}  "
                      f"UNSEEN AUC={rows[-1]['AUC']:.4f} AP={rows[-1]['AP']:.4f}")
    pd.DataFrame(rows).to_csv(OUT / "serial_runs.csv", index=False)


def report():
    _, seen = serial_masks()
    runs = pd.read_csv(OUT / "serial_runs.csv")
    y_test = np.load(s3b.OUTPUT_DIR / "y_test.npy").astype(int)
    firms = s3b.test_firms()
    summ = runs.groupby(["Eval", "Model", "Config"])[["AUC", "AP", "P@1%"]].agg(["mean", "std"]).round(4)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(OUT / "serial_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summ.to_string(index=False))

    avg = lambda c, m: np.mean([np.load(proba_path(c, m, s)) for s in s3b.SEEDS], axis=0)
    pairs = [(m, c, m, "Baseline") for m in ["XGBoost", "LightGBM"] for c in ["GAN-10", "GAN-30", "GAN-50", "SMOTE-30"]]
    pairs += [(m, "GAN-30", m, "SMOTE-30") for m in ["XGBoost", "LightGBM"]]
    pairs += [(m, "GAN-30", "RUSBoost", "Baseline") for m in ["XGBoost", "LightGBM"]]
    drows = []
    for ev, msk in [("FULL", np.ones(len(y_test), bool)), ("UNSEEN", ~seen)]:
        for m1, c1, m2, c2 in pairs:
            r = runs[runs.Eval == ev]
            a = r[(r.Model == m1) & (r.Config == c1)].set_index("Seed")
            b = r[(r.Model == m2) & (r.Config == c2)].set_index("Seed")
            da, dp = a.AUC - b.AUC, a.AP - b.AP
            ci_auc, ci_ap = s3b.paired_boot(y_test[msk], avg(c1, m1)[msk], avg(c2, m2)[msk], firms[msk])
            drows.append({"Eval": ev, "Mới": f"{m1} {c1}", "Tham chiếu": f"{m2} {c2}",
                          "ΔAUC_mean": round(da.mean(), 4), "seed_ΔAUC>0": f"{(da > 0).sum()}/5",
                          "ΔAUC_CI_lo": round(ci_auc[0], 4), "ΔAUC_CI_hi": round(ci_auc[1], 4),
                          "ΔAP_mean": round(dp.mean(), 4), "seed_ΔAP>0": f"{(dp > 0).sum()}/5",
                          "ΔAP_CI_lo": round(ci_ap[0], 4), "ΔAP_CI_hi": round(ci_ap[1], 4)})
    d = pd.DataFrame(drows)
    d.to_csv(OUT / "serial_deltas.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 220):
        print(d.to_string(index=False))


if __name__ == "__main__":
    if "--report" not in sys.argv:
        run()
    report()
