# =============================================================================
# STEP 3e — ĐỐI CHỨNG TRỌNG SỐ LỚP: MẪU CTGAN HAY scale_pos_weight?
# Đề tài: Financial Transaction Fraud Detection | IE105
#
# Vấn đề: step3/3b/3c/3d tính lại scale_pos_weight = N-/N+ SAU khi thêm mẫu CTGAN.
# Vì vậy khi so "GAN-x" với "Baseline" có HAI thứ đổi cùng lúc:
#   - dữ liệu: thêm mẫu gian lận tổng hợp;
#   - trọng số của mỗi dòng gian lận: 167 → 9 (GAN-10) / 2,33 (GAN-30) / 1 (GAN-50).
# Chênh lệch AUC/AP ở step3d gộp cả hai, không quy riêng cho mẫu tổng hợp được.
#
# Thiết kế (28 biến thô, xử lý serial fraud như step3d, 5 seed, test 2003–2008):
#   Baseline : dữ liệu gốc, trọng số 167
#   W-10/30/50 : dữ liệu gốc, KHÔNG thêm mẫu nào, chỉ đổi trọng số bằng đúng
#                trọng số mà GAN-10/30/50 đang dùng
#   GAN-10/30/50, SMOTE-30 : như step3d
#   RUSBoost : như step3d (tự cân bằng lớp, không dùng scale_pos_weight)
#   W-x  so với Baseline → tác dụng của RIÊNG trọng số
#   GAN-x so với W-x     → tác dụng của RIÊNG mẫu CTGAN (cùng trọng số mỗi dòng)
#
# Trọng số được lấy từ cấu hình GAN tương ứng, KHÔNG chọn theo kết quả trên test.
#
# Ngoài AUC/AP, script so bảng xếp hạng SHAP của XGBoost (seed 0) giữa Baseline, W-30 và
# GAN-30, để biết mẫu CTGAN hay trọng số làm mô hình đổi bộ biến mà nó dựa vào.
#
# Mọi cấu hình chạy trong cùng một lượt, cùng máy, cùng số luồng: XGBoost cho kết quả
# hơi khác khi số luồng khác nhau, nên số ở đây có thể lệch nhẹ so với step3d.
#
# Chạy: python step3e_weight_control.py            (khoảng 5–15 phút, 3 tiến trình × 4 luồng)
#       python step3e_weight_control.py --report   (chỉ tổng hợp lại bảng + CI)
# Output (outputs/robustness/): weight_control_runs.csv, weight_control_summary.csv,
#         weight_control_deltas.csv, weight_control_shap.csv,
#         weight_control_proba.npz (xác suất trung bình 5 seed)
# =============================================================================
from __future__ import annotations

import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import step3b_robustness as s3b
import step3d_serial_fraud as s3d

warnings.filterwarnings("ignore")

OUT = s3b.ROB_DIR
RUNS_CSV = OUT / "weight_control_runs.csv"
PROBA_NPZ = OUT / "weight_control_proba.npz"
N_THREADS = 4
BOOSTERS = ["XGBoost", "LightGBM"]
RATIOS = ["10", "30", "50"]

# (tên cấu hình, dữ liệu huấn luyện, cấu hình dùng để tính trọng số)
BASE = [("Baseline", "Baseline", "Baseline")]
WEIGHT = [(f"W-{r}", "Baseline", f"GAN-{r}") for r in RATIOS]
GAN = [(f"GAN-{r}", f"GAN-{r}", f"GAN-{r}") for r in RATIOS]
SMOTE = [("SMOTE-30", "SMOTE-30", "SMOTE-30")]
# Các phần chạy song song. XGBoost chậm nhất nên chia đôi.
TASKS = [("XGBoost", BASE + WEIGHT + SMOTE), ("XGBoost", GAN), ("LightGBM", BASE + WEIGHT + GAN + SMOTE),
         ("RUSBoost", BASE)]
SHAP_CONFIGS = ["Baseline", "W-30", "GAN-30"]


def eval_masks(y_test, seen):
    return {"FULL": np.ones(len(y_test), bool), "UNSEEN": ~seen}


def class_weight(y) -> float:
    return float((y == 0).sum() / max((y == 1).sum(), 1))


# ---------------------------------------------------------------------------
# HUẤN LUYỆN
# ---------------------------------------------------------------------------
def mean_abs_shap(model, X):
    """Trung bình |SHAP| từng biến, TreeSHAP có sẵn của XGBoost (như generate_charts_v2.fig7_shap)."""
    import xgboost as xgb
    return np.abs(model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]).mean(0)


def fit_task(task):
    """Chạy các cấu hình của một mô hình. Trả về (dòng chỉ số, xác suất trung bình, mean|SHAP|)."""
    name, arms = task
    warnings.filterwarnings("ignore")
    recode, seen = s3d.serial_masks()
    X_raw, y_raw, X_syn, X_test, y_test = s3b.load_base()
    assert len(recode) == len(y_raw) and len(seen) == len(y_test)
    y_raw = y_raw.copy()
    y_raw[recode] = 0
    X_raw, X_syn, X_te = (a[:, :s3d.N_RAW] for a in (X_raw, X_syn, X_test))
    masks = eval_masks(y_test, seen)

    rows, mean_p, shap = [], {}, {}
    for cfg, data, weight_from in arms:
        probs = []
        for seed in s3b.SEEDS:
            X_tr, y_tr = s3b.build_train(data, seed, X_raw, y_raw, X_syn)
            y_w = y_tr if weight_from == data else s3b.build_train(weight_from, seed, X_raw, y_raw, X_syn)[1]
            w = class_weight(y_w)
            model = s3b.make_model(name, w, seed)
            if name in BOOSTERS:
                model.set_params(n_jobs=N_THREADS)
            p = model.fit(X_tr, y_tr).predict_proba(X_te)[:, 1].astype(np.float32)
            probs.append(p)
            if name == "XGBoost" and seed == 0 and cfg in SHAP_CONFIGS:
                shap[cfg] = mean_abs_shap(model, X_te)
            for ev, m in masks.items():
                rows.append({"Eval": ev, "Model": name, "Config": cfg,
                             "Weight": round(w, 4) if name in BOOSTERS else np.nan,
                             "n_train": len(y_tr), "n_fraud": int(y_tr.sum()), "Seed": seed,
                             "n_trees": len(model.estimators_) if name == "RUSBoost" else model.n_estimators,
                             "AUC": roc_auc_score(y_test[m], p[m]),
                             "AP": average_precision_score(y_test[m], p[m]),
                             "P@1%": s3b.precision_at_top(y_test[m], p[m])})
        mean_p[f"{name}|{cfg}"] = np.mean(probs, axis=0)
    return rows, mean_p, shap


def run():
    t0 = time.time()
    rows, mean_p, shap = [], {}, {}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for (name, arms), (r, p, s) in zip(TASKS, ex.map(fit_task, TASKS)):
            rows += r
            mean_p.update(p)
            shap.update(s)
            # Ghi ngay sau mỗi phần để không mất kết quả nếu phần sau lỗi
            pd.DataFrame(rows).to_csv(RUNS_CSV, index=False)
            np.savez_compressed(PROBA_NPZ, **mean_p)
            print(f"  {name:9s} {', '.join(a[0] for a in arms)}: xong ({time.time() - t0:.0f} giây)", flush=True)
    pd.DataFrame(shap, index=s3b.FEATURES_28)[SHAP_CONFIGS].to_csv(OUT / "weight_control_shap.csv", index_label="feature")
    print(f"Huấn luyện xong {len(rows) // 2} lượt trong {time.time() - t0:.0f} giây.")


# ---------------------------------------------------------------------------
# BOOTSTRAP GHÉP CẶP CHO NHIỀU CẤU HÌNH CÙNG LÚC
# ---------------------------------------------------------------------------
def boot_scores(y, probs, firms, seed=42, n_boot=s3b.N_BOOT):
    """AUC và AP của mọi cấu hình trên cùng các mẫu bootstrap, rút theo công ty.

    Dùng cùng chuỗi ngẫu nhiên với s3b.paired_boot nên hiệu giữa hai cấu hình cho đúng CI
    ghép cặp của paired_boot, nhưng chỉ phải sắp xếp mỗi cấu hình một lần (đếm số lần mỗi
    dòng được rút thay vì sắp xếp lại từng mẫu bootstrap).
    """
    draw = s3b.firm_resampler(firms, seed)
    prep = {k: (np.unique(p, return_inverse=True)[1], np.argsort(-p, kind="mergesort"))
            for k, p in probs.items()}
    out = {k: np.empty((n_boot, 2)) for k in probs}
    for b in range(n_boot):
        w = draw()
        wp = w * y
        for k, (inv, order) in prep.items():
            pos, neg = np.bincount(inv, wp), np.bincount(inv, w - wp)
            auc = (pos * (np.cumsum(neg) - neg / 2)).sum() / (pos.sum() * neg.sum())
            ys = np.repeat(y[order], w[order])
            out[k][b] = auc, (np.cumsum(ys) / np.arange(1, len(ys) + 1))[ys == 1].mean()
    return out


def check_boot(y, probs, firms, n_boot=40):
    """Đối chiếu boot_scores với s3b.paired_boot trên một cặp cấu hình."""
    a, b = "LightGBM|GAN-10", "LightGBM|Baseline"
    fast = boot_scores(y, {a: probs[a], b: probs[b]}, firms, n_boot=n_boot)
    q = np.percentile(fast[a] - fast[b], [2.5, 97.5], axis=0).T
    ref = np.array(s3b.paired_boot(y, probs[a], probs[b], firms, n_boot=n_boot))
    assert np.abs(q - ref).max() < 1e-6, (q, ref)


def pairs():
    """(loại so sánh, mô hình mới, cấu hình mới, mô hình tham chiếu, cấu hình tham chiếu)"""
    out = []
    for m in BOOSTERS:
        out += [("trong_so", m, f"W-{r}", m, "Baseline") for r in RATIOS]
        out += [("mau_ctgan", m, f"GAN-{r}", m, f"W-{r}") for r in RATIOS]
        out += [("gop", m, f"GAN-{r}", m, "Baseline") for r in RATIOS]
        out += [("smote", m, "SMOTE-30", m, "Baseline"), ("smote", m, "SMOTE-30", m, "W-30"),
                ("smote", m, "GAN-30", m, "SMOTE-30")]
        out += [("rusboost", m, f"{k}-{r}", "RUSBoost", "Baseline") for k in ("W", "GAN") for r in RATIOS]
    return out


def deltas_for(ev: str):
    _, seen = s3d.serial_masks()
    y_test = np.load(s3b.OUTPUT_DIR / "y_test.npy").astype(int)
    m = eval_masks(y_test, seen)[ev]
    y = y_test[m]
    with np.load(PROBA_NPZ) as z:
        probs = {k: z[k][m] for k in z.files}
    firms = s3b.test_firms()[m]
    check_boot(y, probs, firms)
    boot = boot_scores(y, probs, firms)
    runs = pd.read_csv(RUNS_CSV)
    runs = runs[runs.Eval == ev]
    get = lambda mo, c: runs[(runs.Model == mo) & (runs.Config == c)].set_index("Seed")
    point = {k: (roc_auc_score(y, p), average_precision_score(y, p)) for k, p in probs.items()}
    rows = []
    for kind, m1, c1, m2, c2 in pairs():
        a, b, ka, kb = get(m1, c1), get(m2, c2), f"{m1}|{c1}", f"{m2}|{c2}"
        q = np.percentile(boot[ka] - boot[kb], [2.5, 97.5], axis=0)
        row = {"Eval": ev, "Loại": kind, "Mới": f"{m1} {c1}", "Tham chiếu": f"{m2} {c2}"}
        for j, col in enumerate(["AUC", "AP"]):
            d = a[col] - b[col]
            row.update({f"Δ{col}_mean": round(d.mean(), 4), f"seed_Δ{col}>0": f"{(d > 0).sum()}/{len(d)}",
                        f"Δ{col}_ens": round(point[ka][j] - point[kb][j], 4),
                        f"Δ{col}_CI_lo": round(q[0, j], 4), f"Δ{col}_CI_hi": round(q[1, j], 4)})
        rows.append(row)
    return rows


def report():
    runs = pd.read_csv(RUNS_CSV)
    summ = (runs.groupby(["Eval", "Model", "Config"], sort=False)
                .agg(Weight=("Weight", "mean"), AUC_mean=("AUC", "mean"), AUC_std=("AUC", "std"),
                     AP_mean=("AP", "mean"), AP_std=("AP", "std"),
                     **{"P@1%_mean": ("P@1%", "mean"), "P@1%_std": ("P@1%", "std")})
                .round(4).reset_index())
    summ.to_csv(OUT / "weight_control_summary.csv", index=False)
    with ProcessPoolExecutor(max_workers=2) as ex:
        rows = [r for part in ex.map(deltas_for, ["FULL", "UNSEEN"]) for r in part]
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "weight_control_deltas.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.max_columns", 30):
        print(summ.to_string(index=False))
        print()
        print(d.to_string(index=False))
    shap = pd.read_csv(OUT / "weight_control_shap.csv", index_col="feature")
    print("\nTương quan hạng Spearman của mean|SHAP| (XGBoost, seed 0):")
    print(shap.corr(method="spearman").round(3).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import lightgbm
    import sklearn
    import xgboost
    print(f"{platform.system()} | Python {platform.python_version()} | xgboost {xgboost.__version__} | "
          f"lightgbm {lightgbm.__version__} | scikit-learn {sklearn.__version__} | {N_THREADS} luồng/mô hình")
    if "--report" not in sys.argv:
        run()
    report()
