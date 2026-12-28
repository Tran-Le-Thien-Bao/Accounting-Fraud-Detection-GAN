# =============================================================================
# STEP 3b — KIỂM TRA ĐỘ VỮNG CỦA NHÁNH CTGAN
# Đề tài: Financial Transaction Fraud Detection | IE105
#
# Bổ sung cho step3_model_comparison.py (KHÔNG sửa step3):
#   1. RUSBoost THẬT (imblearn.ensemble.RUSBoostClassifier) — step3 cũ dùng nhãn
#      "RUSBoost" nhưng thực chất là BalancedRandomForestClassifier. RUSBoost chỉ
#      chạy trên Baseline (mốc tham chiếu theo Bao et al.): nó tự cân bằng bằng
#      random undersampling nên ghép với GAN/SMOTE là thừa và rất chậm.
#   2. So sánh với SMOTE (baseline oversampling cổ điển) ở cùng tỷ lệ fraud với GAN.
#   3. Độ nhạy theo tỷ lệ fraud của GAN: 10% / 30% / 50%.
#   4. 5 seed cho mọi cấu hình + khoảng tin cậy 95% bootstrap ghép cặp trên test,
#      rút theo CÔNG TY (xem firm_resampler).
#   5. Thêm chỉ số Precision@top1% (trong 1% công ty bị xếp nghi ngờ nhất, bao
#      nhiêu % là gian lận thật) — gần với cách kiểm toán viên dùng mô hình.
#
# Dữ liệu GAN: dùng lại outputs/synthetic_fraud_samples.csv (66.168 mẫu CTGAN đã
# sinh ở step2). Tỷ lệ 50% = train_raw + toàn bộ synthetic (đúng bằng
# train_augmented.csv). Tỷ lệ 30%/10% = train_raw + một phần synthetic chọn ngẫu
# nhiên. Lưu ý: CTGAN KHÔNG train lại theo seed — seed chỉ thay đổi mô hình
# phân loại, cách chọn mẫu synthetic và SMOTE.
#
# Chạy:
#   python step3b_robustness.py            # chạy các lượt còn thiếu (resume được)
#   python step3b_robustness.py --budget 500   # dừng sau ~500 giây, chạy lại để tiếp
#   python step3b_robustness.py --report   # chỉ tổng hợp bảng + CI từ kết quả đã có
#
# Output: outputs/robustness/runs.csv, proba_*.npy, summary.csv, deltas.csv
# =============================================================================
from __future__ import annotations

import argparse
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path(__file__).parent / "outputs"
ROB_DIR = OUTPUT_DIR / "robustness"
ROB_DIR.mkdir(parents=True, exist_ok=True)
RUNS_CSV = ROB_DIR / "runs.csv"

FEATURES_28 = [
    "act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt",
    "dp", "ib", "invt", "ivao", "ivst", "lct", "lt", "ni", "ppegt", "pstk",
    "re", "rect", "sale", "sstk", "txp", "txt", "xint", "prcc_f",
]
FEATURES_14 = [
    "dch_wc", "ch_rsst", "dch_rec", "dch_inv", "soft_assets", "ch_cs",
    "ch_cm", "ch_roa", "issue", "bm", "dpi", "reoa", "EBIT", "ch_fcf",
]
ALL_FEATURES = FEATURES_28 + FEATURES_14

SEEDS = [0, 1, 2, 3, 4]
CONFIGS = ["Baseline", "SMOTE-30", "SMOTE-50", "GAN-10", "GAN-30", "GAN-50"]
MODELS = ["XGBoost", "LightGBM", "RUSBoost"]
N_BOOT = 2000


# ---------------------------------------------------------------------------
# DỮ LIỆU
# ---------------------------------------------------------------------------
def load_base():
    with open(OUTPUT_DIR / "scaler.pkl", "rb") as f:
        saved = pickle.load(f)
    scaler, medians = saved["scaler"], saved["medians"]

    def prep(df: pd.DataFrame) -> np.ndarray:
        df = df.copy()
        df[FEATURES_14] = df[FEATURES_14].fillna(medians)
        return scaler.transform(df[ALL_FEATURES]).astype(np.float32)

    raw = pd.read_csv(OUTPUT_DIR / "train_raw.csv")
    syn = pd.read_csv(OUTPUT_DIR / "synthetic_fraud_samples.csv")
    X_raw, y_raw = prep(raw), raw["misstate"].values.astype(int)
    X_syn = prep(syn)
    X_test = np.load(OUTPUT_DIR / "X_test.npy").astype(np.float32)
    y_test = np.load(OUTPUT_DIR / "y_test.npy").astype(int)
    return X_raw, y_raw, X_syn, X_test, y_test


def n_extra_for_ratio(y_raw: np.ndarray, ratio: float) -> int:
    """Số mẫu fraud cần thêm để fraud chiếm `ratio` của tập train."""
    n_neg, n_pos = int((y_raw == 0).sum()), int((y_raw == 1).sum())
    target_pos = int(round(ratio / (1 - ratio) * n_neg))
    return max(target_pos - n_pos, 0)


def build_train(config: str, seed: int, X_raw, y_raw, X_syn):
    if config == "Baseline":
        return X_raw, y_raw
    kind, pct = config.split("-")
    ratio = int(pct) / 100
    if kind == "GAN":
        n_add = n_extra_for_ratio(y_raw, ratio)
        rng = np.random.default_rng(seed)
        if n_add >= len(X_syn):
            idx = np.arange(len(X_syn))
        else:
            idx = rng.choice(len(X_syn), size=n_add, replace=False)
        X = np.vstack([X_raw, X_syn[idx]])
        y = np.concatenate([y_raw, np.ones(len(idx), dtype=int)])
        return X, y
    if kind == "SMOTE":
        from imblearn.over_sampling import SMOTE
        strategy = ratio / (1 - ratio)  # tỷ lệ minority/majority sau resample
        X, y = SMOTE(sampling_strategy=strategy, random_state=seed).fit_resample(X_raw, y_raw)
        return X.astype(np.float32), y.astype(int)
    raise ValueError(config)


# ---------------------------------------------------------------------------
# MÔ HÌNH (tham số giống step3; RUSBoost theo tinh thần Bao et al. 2020)
# ---------------------------------------------------------------------------
def rusboost_class():
    """RUSBoostClassifier với bước giảm mẫu (RUS) chắc chắn được chạy.

    scikit-learn >= 1.6 gọi thẳng AdaBoostClassifier._boost(), nên với imbalanced-learn < 0.13 hàm giảm mẫu
    _boost_discrete() bị bỏ qua: mô hình thành AdaBoost thường mà KHÔNG báo lỗi gì. Khi gặp cặp phiên bản
    đó thì nối lại _boost_discrete(). Ở mọi phiên bản, fit() dừng nếu cây đầu không học trên tập cân bằng 1:1.
    """
    from imblearn.ensemble import RUSBoostClassifier
    from sklearn.ensemble import AdaBoostClassifier
    skipped = not hasattr(AdaBoostClassifier, "_boost_discrete") and "_boost" not in vars(RUSBoostClassifier)

    class RUSBoost(RUSBoostClassifier):
        if skipped:
            def _boost(self, *args, **kwargs):
                return self._boost_discrete(*args, **kwargs)

        def fit(self, X, y, sample_weight=None):
            super().fit(X, y, sample_weight)
            n_first, n_pos = int(self.estimators_[0].tree_.n_node_samples[0]), int((np.asarray(y) == 1).sum())
            if n_first != 2 * n_pos:
                raise RuntimeError(f"RUSBoost không giảm mẫu (cây đầu học trên {n_first} dòng thay vì {2 * n_pos}): "
                                   "imbalanced-learn và scikit-learn không tương thích")
            return self

    return RUSBoost


def make_model(name: str, spw: float, seed: int):
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
                             scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8,
                             eval_metric="auc", random_state=seed, n_jobs=-1, verbosity=0)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
                              scale_pos_weight=spw, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=seed, n_jobs=-1, verbose=-1)
    if name == "RUSBoost":
        from sklearn.tree import DecisionTreeClassifier
        model = rusboost_class()(estimator=DecisionTreeClassifier(min_samples_leaf=5),
                                 n_estimators=300, learning_rate=0.1,
                                 sampling_strategy="auto", random_state=seed)
        # scikit-learn >= 1.6 chỉ còn thuật toán SAMME, nhưng imbalanced-learn < 0.13 vẫn để
        # mặc định SAMME.R nên fit() báo lỗi. Bản mới hơn luôn dùng SAMME.
        if model.get_params().get("algorithm") == "SAMME.R":
            model.set_params(algorithm="SAMME")
        return model
    raise ValueError(name)


def precision_at_top(y: np.ndarray, p: np.ndarray, frac: float = 0.01) -> float:
    k = max(int(round(len(p) * frac)), 1)
    top = np.argsort(-p)[:k]
    return float(y[top].mean())


def proba_path(config: str, model: str, seed: int) -> Path:
    return ROB_DIR / f"proba_{config}_{model}_s{seed}.npy"


# ---------------------------------------------------------------------------
# CHẠY (resume được)
# ---------------------------------------------------------------------------
def run(budget: float):
    t0 = time.time()
    done = set()
    if RUNS_CSV.exists():
        prev = pd.read_csv(RUNS_CSV)
        done = set(zip(prev.Config, prev.Model, prev.Seed))
    # RUSBoost chỉ chạy trên Baseline: nó tự cân bằng bằng random undersampling,
    # ghép với oversampling (GAN/SMOTE) là thừa và rất chậm (RUS phải xử lý ~57–133k mẫu).
    todo = [(c, m, s) for c in CONFIGS for m in MODELS for s in SEEDS
            if (c, m, s) not in done and (m != "RUSBoost" or c == "Baseline")]
    print(f"Đã xong {len(done)} lượt, còn {len(todo)} lượt.")
    if not todo:
        return True

    X_raw, y_raw, X_syn, X_test, y_test = load_base()
    cache: dict = {}
    for config, model_name, seed in todo:
        if time.time() - t0 > budget:
            print(f"Hết ngân sách thời gian ({budget:.0f}s) — chạy lại để tiếp tục.")
            return False
        key = (config, seed)
        if key not in cache:
            cache.clear()
            cache[key] = build_train(config, seed, X_raw, y_raw, X_syn)
        X_tr, y_tr = cache[key]
        spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
        t1 = time.time()
        model = make_model(model_name, spw, seed)
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_test)[:, 1].astype(np.float32)
        np.save(proba_path(config, model_name, seed), p)
        row = {
            "Config": config, "Model": model_name, "Seed": seed,
            "n_train": len(y_tr), "fraud_pct_train": round(y_tr.mean() * 100, 2),
            "AUC": roc_auc_score(y_test, p), "AP": average_precision_score(y_test, p),
            "P@1%": precision_at_top(y_test, p), "fit_sec": round(time.time() - t1, 1),
        }
        pd.DataFrame([row]).to_csv(RUNS_CSV, mode="a", header=not RUNS_CSV.exists(), index=False)
        print(f"  {config:9s} {model_name:9s} seed={seed}  AUC={row['AUC']:.4f}  "
              f"AP={row['AP']:.4f}  P@1%={row['P@1%']:.3f}  ({row['fit_sec']}s)")
    return True


# ---------------------------------------------------------------------------
# TỔNG HỢP
# ---------------------------------------------------------------------------
def _fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """AUC qua thống kê Mann–Whitney (xử lý điểm bằng nhau bằng hạng trung bình)."""
    from scipy.stats import rankdata
    r = rankdata(p)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _fast_ap(y: np.ndarray, p: np.ndarray) -> float:
    """Average Precision = trung bình precision tại vị trí mỗi mẫu dương (sắp giảm dần)."""
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float(prec[ys == 1].sum() / max(ys.sum(), 1))


def test_firms() -> np.ndarray:
    """gvkey của từng dòng test, đúng thứ tự X_test.npy / y_test.npy."""
    d = pd.read_csv(OUTPUT_DIR.parent / "data_FraudDetection_JAR2020.csv", usecols=["gvkey", "fyear"])
    return d.loc[d["fyear"].between(2003, 2008), "gvkey"].values


def firm_resampler(firms: np.ndarray, seed: int):
    """Hàm rút mẫu bootstrap theo CÔNG TY: mỗi lần gọi trả về số lần từng dòng được rút.

    Các năm của một công ty (thường là cùng một vụ gian lận) không độc lập với nhau, nên phải vào
    hoặc ra khỏi mẫu cùng lúc. Rút từng dòng riêng lẻ cho khoảng tin cậy hẹp hơn thực tế.
    """
    rng = np.random.default_rng(seed)
    firm = np.unique(firms, return_inverse=True)[1]
    n_firm = firm.max() + 1
    return lambda: np.bincount(rng.integers(0, n_firm, n_firm), minlength=n_firm)[firm]


def paired_boot(y, p_new, p_ref, firms, seed=42, n_boot=N_BOOT):
    """CI95 cho ΔAUC, ΔAP bằng bootstrap ghép cặp, rút theo công ty. Dùng hàm numpy nhanh thay sklearn
    (35k dòng × 2000 lần với sklearn quá chậm); điểm ước lượng chính vẫn dùng sklearn."""
    draw = firm_resampler(firms, seed)
    rows = np.arange(len(y))
    d_auc, d_ap = [], []
    for _ in range(n_boot):
        i = np.repeat(rows, draw())
        yi = y[i]
        if yi.sum() == 0:
            continue
        d_auc.append(_fast_auc(yi, p_new[i]) - _fast_auc(yi, p_ref[i]))
        d_ap.append(_fast_ap(yi, p_new[i]) - _fast_ap(yi, p_ref[i]))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return q(d_auc), q(d_ap)


def report():
    runs = pd.read_csv(RUNS_CSV)
    y_test = np.load(OUTPUT_DIR / "y_test.npy").astype(int)
    firms = test_firms()

    summ = (runs.groupby(["Model", "Config"])[["AUC", "AP", "P@1%"]]
                .agg(["mean", "std", "count"]).round(4))
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(ROB_DIR / "summary.csv", index=False)

    print("\n=== Trung bình ± độ lệch chuẩn qua các seed (test 2003–2008) ===")
    for model in MODELS:
        print(f"\n[{model}]")
        for config in CONFIGS:
            r = summ[(summ.Model == model) & (summ.Config == config)]
            if r.empty:
                continue
            r = r.iloc[0]
            print(f"  {config:9s} AUC {r['AUC_mean']:.4f}±{r['AUC_std']:.4f}  "
                  f"AP {r['AP_mean']:.4f}±{r['AP_std']:.4f}  "
                  f"P@1% {r['P@1%_mean']:.3f}±{r['P@1%_std']:.3f}  (n={int(r['AUC_count'])})")

    # So sánh cặp: mỗi cấu hình vs Baseline, và GAN vs SMOTE cùng tỷ lệ
    pairs = [(c, "Baseline") for c in CONFIGS if c != "Baseline"]
    pairs += [("GAN-30", "SMOTE-30"), ("GAN-50", "SMOTE-50")]
    rows = []
    for model in MODELS:
        for new, ref in pairs:
            a = runs[(runs.Model == model) & (runs.Config == new)].set_index("Seed")
            b = runs[(runs.Model == model) & (runs.Config == ref)].set_index("Seed")
            seeds = sorted(set(a.index) & set(b.index))
            if not seeds:
                continue
            d_auc = a.loc[seeds, "AUC"] - b.loc[seeds, "AUC"]
            d_ap = a.loc[seeds, "AP"] - b.loc[seeds, "AP"]
            # CI bootstrap trên xác suất trung bình qua seed (ensemble)
            pn = np.mean([np.load(proba_path(new, model, s)) for s in seeds], axis=0)
            pr = np.mean([np.load(proba_path(ref, model, s)) for s in seeds], axis=0)
            ci_auc, ci_ap = paired_boot(y_test, pn, pr, firms)
            rows.append({
                "Model": model, "So sánh": f"{new} vs {ref}", "n_seed": len(seeds),
                "ΔAUC_mean": round(d_auc.mean(), 4), "ΔAUC_std": round(d_auc.std(ddof=0), 4),
                "seed_ΔAUC>0": f"{int((d_auc > 0).sum())}/{len(seeds)}",
                "ΔAUC_CI95": f"[{ci_auc[0]:+.4f}, {ci_auc[1]:+.4f}]",
                "ΔAP_mean": round(d_ap.mean(), 4), "ΔAP_std": round(d_ap.std(ddof=0), 4),
                "seed_ΔAP>0": f"{int((d_ap > 0).sum())}/{len(seeds)}",
                "ΔAP_CI95": f"[{ci_ap[0]:+.4f}, {ci_ap[1]:+.4f}]",
            })
    deltas = pd.DataFrame(rows)
    deltas.to_csv(ROB_DIR / "deltas.csv", index=False, encoding="utf-8-sig")
    print("\n=== Chênh lệch (mean qua seed; CI95 bootstrap trên xác suất trung bình) ===")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(deltas.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=1e9, help="giây tối đa cho lần chạy này")
    ap.add_argument("--report", action="store_true", help="chỉ tổng hợp kết quả")
    args = ap.parse_args()
    if args.report:
        report()
    else:
        finished = run(args.budget)
        if finished:
            report()
