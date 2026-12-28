# =============================================================================
# STEP 3c — THIẾT LẬP CHÍNH: CHỈ DÙNG 28 BIẾN KẾ TOÁN THÔ (đúng như Bao et al. 2020)
# Đề tài: Financial Transaction Fraud Detection | IE105
#
# Vì sao 28 biến thô là thiết lập chính:
#   (1) Bao et al. (2020) dùng đúng 28 biến thô cho RUSBoost và chứng minh chúng tốt
#       hơn mô hình dựa trên tỷ số → so sánh công bằng với paper gốc.
#   (2) step2 sinh 28 biến thô bằng CTGAN rồi TÍNH LẠI 14 tỷ số bằng công thức rút
#       gọn (không có số liệu năm trước, khác định nghĩa của Bao) và clip về
#       [1%, 99%] của fraud thật → một số tỷ số synthetic lệch rất nặng (EBIT:
#       KS = 0.91, 99.7% giá trị ở biên clip). Bỏ 14 tỷ số loại được "dấu vết" này.
#   (3) Thực nghiệm: 28 biến thô cho AUC/AP cao hơn 42 biến ở mọi cấu hình.
#
# Lưới: Baseline / SMOTE-30 / SMOTE-50 / GAN-10 / GAN-30 / GAN-50 × XGBoost, LightGBM
#       + RUSBoost (thật) trên Baseline; 5 seed; CI95 bootstrap ghép cặp, rút theo công ty.
# Output: outputs/robustness/raw28_runs.csv, raw28_summary.csv, raw28_deltas.csv,
#         raw28_proba_<config>_<model>_s<seed>.npy
# =============================================================================
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import step3b_robustness as s3b

N_RAW = len(s3b.FEATURES_28)   # 28 cột đầu của ALL_FEATURES là biến thô
CONFIGS = ["Baseline", "SMOTE-30", "SMOTE-50", "GAN-10", "GAN-30", "GAN-50"]
MODELS = ["XGBoost", "LightGBM", "RUSBoost"]
OUT = s3b.ROB_DIR


def proba_path(cfg: str, m: str, seed: int):
    return OUT / f"raw28_proba_{cfg}_{m}_s{seed}.npy"


def run():
    X_raw, y_raw, X_syn, X_test, y_test = s3b.load_base()
    X_raw, X_syn, X_te = X_raw[:, :N_RAW], X_syn[:, :N_RAW], X_test[:, :N_RAW]
    rows = []
    for cfg in CONFIGS:
        for seed in s3b.SEEDS:
            X_tr, y_tr = s3b.build_train(cfg, seed, X_raw, y_raw, X_syn)
            spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
            for m in MODELS:
                if m == "RUSBoost" and cfg != "Baseline":
                    continue  # RUSBoost tự undersample — ghép với oversampling là thừa
                model = s3b.make_model(m, spw, seed)
                model.fit(X_tr, y_tr)
                p = model.predict_proba(X_te)[:, 1].astype(np.float32)
                np.save(proba_path(cfg, m, seed), p)
                rows.append({"Config": cfg, "Model": m, "Seed": seed,
                             "AUC": roc_auc_score(y_test, p),
                             "AP": average_precision_score(y_test, p),
                             "P@1%": s3b.precision_at_top(y_test, p)})
                print(f"  {cfg:9s} {m:9s} seed={seed} AUC={rows[-1]['AUC']:.4f} AP={rows[-1]['AP']:.4f}")
    pd.DataFrame(rows).to_csv(OUT / "raw28_runs.csv", index=False)


def report():
    runs = pd.read_csv(OUT / "raw28_runs.csv")
    y_test = np.load(s3b.OUTPUT_DIR / "y_test.npy").astype(int)
    firms = s3b.test_firms()
    summ = runs.groupby(["Model", "Config"])[["AUC", "AP", "P@1%"]].agg(["mean", "std"]).round(4)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(OUT / "raw28_summary.csv", index=False)
    print("\n=== 28 biến thô — mean ± std qua 5 seed ===")
    print(summ.to_string(index=False))

    avg = lambda c, m: np.mean([np.load(proba_path(c, m, s)) for s in s3b.SEEDS], axis=0)
    pairs = [(m, c, m, "Baseline") for m in ["XGBoost", "LightGBM"] for c in CONFIGS[1:]]
    pairs += [(m, f"GAN-{k}", m, f"SMOTE-{k}") for m in ["XGBoost", "LightGBM"] for k in (30, 50)]
    pairs += [(m, c, "RUSBoost", "Baseline") for m in ["XGBoost", "LightGBM"] for c in ["Baseline", "GAN-30"]]
    drows = []
    for m1, c1, m2, c2 in pairs:
        a = runs[(runs.Model == m1) & (runs.Config == c1)].set_index("Seed")
        b = runs[(runs.Model == m2) & (runs.Config == c2)].set_index("Seed")
        da, dp = a.AUC - b.AUC, a.AP - b.AP
        ci_auc, ci_ap = s3b.paired_boot(y_test, avg(c1, m1), avg(c2, m2), firms)
        drows.append({"Mới": f"{m1} {c1}", "Tham chiếu": f"{m2} {c2}",
                      "ΔAUC_mean": round(da.mean(), 4), "seed_ΔAUC>0": f"{(da > 0).sum()}/5",
                      "ΔAUC_CI_lo": round(ci_auc[0], 4), "ΔAUC_CI_hi": round(ci_auc[1], 4),
                      "ΔAP_mean": round(dp.mean(), 4), "seed_ΔAP>0": f"{(dp > 0).sum()}/5",
                      "ΔAP_CI_lo": round(ci_ap[0], 4), "ΔAP_CI_hi": round(ci_ap[1], 4)})
    d = pd.DataFrame(drows)
    d.to_csv(OUT / "raw28_deltas.csv", index=False, encoding="utf-8-sig")
    print("\n=== Chênh lệch (CI95 bootstrap trên xác suất trung bình 5 seed) ===")
    with pd.option_context("display.width", 220):
        print(d.to_string(index=False))


if __name__ == "__main__":
    import sys
    if "--report" not in sys.argv:
        run()
    report()
