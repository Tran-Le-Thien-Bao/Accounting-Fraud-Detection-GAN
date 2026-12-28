# =============================================================================
# STEP 7b (MULTIMODAL) — FUSION TRÊN MẪU GHÉP CẶP, CHỈ CÁC DÒNG CÓ TEXT
# Đề tài: Financial Transaction Fraud Detection | IE105 — nhánh Multimodal
#
# Khác step 7 cũ (đã bỏ: chạy trên toàn dataset, đa số dòng không có
# text), step 7b chạy trên MẪU GHÉP CẶP (case-control) và CHỈ giữ dòng có text
# (fetch_index_v2.status == "ok"). Lý do: fraud có text 94,6% > non-fraud 77,1%,
# nên nếu đưa dòng không-text vào thì "có/không có text" thành tín hiệu giả của
# nhãn (rò rỉ). Vì mọi dòng đều có text -> KHÔNG thêm cờ has_text.
# Cũng bỏ 10-K nộp trễ hơn 180 ngày (xem MAX_FILING_LAG_DAYS): còn 2.020 dòng.
# Nhánh này KHÔNG dùng CTGAN.
#
# So sánh trên TEST (2003-2008), cùng XGBoost (scale_pos_weight, seed 42):
#   A. Tabular-only    (42 đặc trưng số)
#   B. Multimodal      (42 số + PCA text)
#   C. Text-only       (PCA text)
#
# Input:
#   data_FraudDetection_JAR2020.csv                 (42 đặc trưng số)
#   outputs/scaler.pkl                              ({'scaler', 'medians'} từ step1)
#   multimodal/outputs/matched_sample.csv           (gvkey, fyear, misstate, split)
#   multimodal/outputs/fetch_index_v2.csv           (status, ngày nộp — step5)
#   multimodal/outputs/v2/text_embeddings.npy + text_embed_index.csv (step6)
#
# Output (thư mục v2/; kết quả chạy trên văn bản lỗi trước đây vẫn ở outputs/):
#   multimodal/outputs/v2/comparison_results_matched.csv
#   multimodal/outputs/v2/chart_matched_fusion.png
# =============================================================================

import pickle
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 0. CONFIG
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
TAB_OUT_DIR = PROJECT_ROOT / "outputs"
MM_IN_DIR = Path(__file__).parent / "outputs"     # matched_sample.csv, fetch_index_v2.csv
MM_OUT_DIR = MM_IN_DIR / "v2"
DATA_PATH = PROJECT_ROOT / "data_FraudDetection_JAR2020.csv"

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

# 10-K nộp quá muộn thường đã nói thẳng về việc điều chỉnh số liệu / điều tra nội bộ
# (UCI Medical 2008 nộp sau 490 ngày) -> văn bản làm lộ nhãn, phải bỏ.
MAX_FILING_LAG_DAYS = 180

TEXT_PCA_MAX = 50
SEED = 42
N_BOOT = 2000   # bootstrap ghép cặp trên test cho khoảng tin cậy của ΔAUC/ΔAP


# ---------------------------------------------------------------------------
# 1. DỰNG TẬP DỮ LIỆU: matched_sample ∩ status==ok ∩ nộp đúng hạn, join số + embedding
# ---------------------------------------------------------------------------
def rows_with_text(index="fetch_index_v2.csv", max_filing_lag=MAX_FILING_LAG_DAYS):
    """Các dòng (gvkey, fyear, misstate) trích được MD&A và nộp đúng hạn trong một index của step5."""
    fetch = pd.read_csv(MM_IN_DIR / index)
    lag = (pd.to_datetime(fetch["filing_date"]) - pd.to_datetime(fetch["report_date"])).dt.days
    return fetch.loc[(fetch["status"] == "ok") & (lag <= max_filing_lag), ["gvkey", "fyear", "misstate"]]


def build_dataset(max_filing_lag=MAX_FILING_LAG_DAYS):
    matched = pd.read_csv(MM_IN_DIR / "matched_sample.csv")
    ok_keys = rows_with_text(max_filing_lag=max_filing_lag)[["gvkey", "fyear"]]
    df = matched.merge(ok_keys, on=["gvkey", "fyear"], how="inner")

    # Embedding (thứ tự dòng text_embeddings.npy khớp text_embed_index.csv)
    emb = np.load(MM_OUT_DIR / "text_embeddings.npy")
    eidx = pd.read_csv(MM_OUT_DIR / "text_embed_index.csv")
    eidx["_row"] = np.arange(len(eidx))
    eidx = eidx[eidx["text_available"] == 1]
    df = df.merge(eidx[["gvkey", "fyear", "_row"]], on=["gvkey", "fyear"], how="inner")

    # 42 đặc trưng số từ dataset gốc
    full = pd.read_csv(DATA_PATH, usecols=["gvkey", "fyear"] + ALL_FEATURES)
    full = full.drop_duplicates(["gvkey", "fyear"])
    df = df.merge(full, on=["gvkey", "fyear"], how="left", validate="one_to_one")

    if df[FEATURES_28].isna().any().any():
        raise ValueError("Có dòng thiếu đặc trưng số sau khi join — kiểm tra khoá (gvkey, fyear).")

    text = emb[df["_row"].values]
    if np.any(np.abs(text).sum(axis=1) == 0):
        raise ValueError("Có embedding toàn 0 trong các dòng status==ok — kiểm tra step6.")
    return df.reset_index(drop=True), text


def scale_tabular(df: pd.DataFrame) -> np.ndarray:
    with open(TAB_OUT_DIR / "scaler.pkl", "rb") as f:
        saved = pickle.load(f)
    scaler, medians = saved["scaler"], saved["medians"]
    X = df[ALL_FEATURES].copy()
    X[FEATURES_14] = X[FEATURES_14].fillna(medians)
    return scaler.transform(X[ALL_FEATURES]).astype(np.float32)


def prepare_data(max_filing_lag=MAX_FILING_LAG_DAYS):
    """
    Dựng toàn bộ dữ liệu cho thí nghiệm (dùng chung cho step7b và step7c):
    df, X_tab (42 số đã scale), text_pca (PCA fit trên train), y, firm (gvkey), mask tr/te, pca.
    """
    df, text_raw = build_dataset(max_filing_lag)
    X_tab = scale_tabular(df)
    y = df["misstate"].values.astype(int)
    tr = (df["split"] == "train").values
    te = (df["split"] == "test").values

    n_comp = min(TEXT_PCA_MAX, int(tr.sum()))
    pca = PCA(n_components=n_comp, random_state=SEED).fit(text_raw[tr])
    text_pca = pca.transform(text_raw).astype(np.float32)
    return {"df": df, "X_tab": X_tab, "text_pca": text_pca, "y": y, "firm": df["gvkey"].values,
            "tr": tr, "te": te, "pca": pca}


# ---------------------------------------------------------------------------
# 2. MÔ HÌNH
# ---------------------------------------------------------------------------
def make_xgb(y_tr, seed=SEED):
    spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    return XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8,
        eval_metric="auc", random_state=seed, n_jobs=-1, verbosity=0,
    )


def fit_predict_xgb(X_tr, y_tr, X_te, seed=SEED):
    model = make_xgb(y_tr, seed)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_te)[:, 1]


def firm_draws(firms, n_boot=N_BOOT, seed=SEED):
    """times[b, i]: số lần mẫu bootstrap b rút dòng i. Rút theo CÔNG TY chứ không theo dòng.

    Các năm của một công ty (thường là cùng một vụ gian lận) không độc lập với nhau, nên phải vào
    hoặc ra khỏi mẫu cùng lúc. Rút từng dòng riêng lẻ cho khoảng tin cậy hẹp hơn thực tế.
    """
    rng = np.random.default_rng(seed)
    firm = np.unique(firms, return_inverse=True)[1]
    n_firm = firm.max() + 1
    return np.stack([np.bincount(rng.integers(0, n_firm, n_firm), minlength=n_firm)[firm].astype(np.int16)
                     for _ in range(n_boot)])


def bootstrap_scores(y, p, times):
    """AUC và AP của bộ điểm p trên mọi mẫu bootstrap cùng lúc; times[b, i] là số lần mẫu b rút dòng i.

    Trùng với kết quả sklearn trên từng mẫu đã lặp dòng, kể cả khi có dòng cùng điểm, nhưng nhanh hơn nhiều.
    """
    order = np.argsort(-p, kind="stable")
    ends = np.flatnonzero(np.append(np.diff(p[order]) != 0, True))   # dòng cuối của mỗi nhóm cùng điểm
    w = times[:, order]
    n, tp = np.cumsum(w, axis=1)[:, ends], np.cumsum(w * y[order], axis=1)[:, ends]
    d_tp, d_fp = np.diff(tp, axis=1, prepend=0), np.diff(n - tp, axis=1, prepend=0)
    pos, neg = tp[:, -1], (n - tp)[:, -1]
    with np.errstate(invalid="ignore"):                              # mẫu thiếu một loại nhãn -> nan
        return ((d_fp * (tp - d_tp / 2)).sum(axis=1) / (pos * neg),
                (d_tp * tp / np.maximum(n, 1)).sum(axis=1) / pos)


def paired_bootstrap_delta(y, p_new, p_ref, firms, n_boot=N_BOOT, seed=SEED):
    """CI 95% cho ΔAUC và ΔAP (p_new - p_ref), bootstrap ghép cặp trên test, rút theo công ty."""
    times = firm_draws(firms, n_boot, seed)
    frauds = times @ y
    times = times[(frauds > 0) & (frauds < times.sum(axis=1))]       # bỏ mẫu chỉ có một loại nhãn
    d_auc, d_ap = np.subtract(bootstrap_scores(y, p_new, times), bootstrap_scores(y, p_ref, times))
    return {
        "auc_ci": np.percentile(d_auc, [2.5, 97.5]), "auc_p_le0": (d_auc <= 0).mean(),
        "ap_ci": np.percentile(d_ap, [2.5, 97.5]), "ap_p_le0": (d_ap <= 0).mean(),
    }


# ---------------------------------------------------------------------------
# 3. MAIN
# ---------------------------------------------------------------------------
def main():
    print("=" * 65)
    print("STEP 7b (MULTIMODAL): FUSION TRÊN MẪU GHÉP CẶP — CHỈ DÒNG CÓ TEXT")
    print("=" * 65)

    d = prepare_data()
    df, X_tab, text_pca, y, tr, te, pca = (
        d["df"], d["X_tab"], d["text_pca"], d["y"], d["tr"], d["te"], d["pca"])
    n_comp = pca.n_components_

    print(f"  Tổng dòng có text : {len(df):,}")
    print(f"  Train (1996-2001) : {tr.sum()} dòng, {y[tr].sum()} fraud "
          f"(năm {df.loc[tr, 'fyear'].min()}-{df.loc[tr, 'fyear'].max()})")
    print(f"  Test  (2003-2008) : {te.sum()} dòng, {y[te].sum()} fraud "
          f"(năm {df.loc[te, 'fyear'].min()}-{df.loc[te, 'fyear'].max()})")

    print(f"  PCA text 768 -> {n_comp} (fit trên train), "
          f"phương sai giải thích = {pca.explained_variance_ratio_.sum()*100:.1f}%")

    feats = {
        "A. Tabular-only": X_tab,
        "B. Multimodal": np.hstack([X_tab, text_pca]),
        "C. Text-only": text_pca,
    }

    y_te = y[te]
    probas, rows = {}, []
    print()
    for name, X in feats.items():
        p = fit_predict_xgb(X[tr], y[tr], X[te])
        probas[name] = p
        auc, ap = roc_auc_score(y_te, p), average_precision_score(y_te, p)
        print(f"  {name:<18} ({X.shape[1]:>3} đặc trưng)  AUC-ROC={auc:.4f}  AP={ap:.4f}")
        rows.append({"Setting": name, "Model": "XGBoost", "N_features": X.shape[1],
                     "AUC-ROC": round(auc, 4), "Avg Precision": round(ap, 4)})

    base_rate = y_te.mean()
    res = pd.DataFrame(rows)
    a = res.iloc[0]
    res["ΔAUC vs Tabular"] = (res["AUC-ROC"] - a["AUC-ROC"]).round(4)
    res["ΔAP vs Tabular"] = (res["Avg Precision"] - a["Avg Precision"]).round(4)

    boot = paired_bootstrap_delta(y_te, probas["B. Multimodal"], probas["A. Tabular-only"], d["firm"][te])
    res["ΔAUC 95% CI"] = ""
    res["ΔAP 95% CI"] = ""
    res.loc[1, "ΔAUC 95% CI"] = f"[{boot['auc_ci'][0]:+.4f}, {boot['auc_ci'][1]:+.4f}]"
    res.loc[1, "ΔAP 95% CI"] = f"[{boot['ap_ci'][0]:+.4f}, {boot['ap_ci'][1]:+.4f}]"
    res["Test fraud rate"] = round(base_rate, 4)
    res.to_csv(MM_OUT_DIR / "comparison_results_matched.csv", index=False, encoding="utf-8-sig")

    b = res.iloc[1]
    print()
    print("=" * 65)
    print("  CÂU TRẢ LỜI CỐT LÕI: Multimodal (B) so với Tabular (A)")
    print("=" * 65)
    print(f"  ΔAUC = {b['ΔAUC vs Tabular']:+.4f}   95% CI {b['ΔAUC 95% CI']}   "
          f"P(Δ<=0)={boot['auc_p_le0']:.3f}")
    print(f"  ΔAP  = {b['ΔAP vs Tabular']:+.4f}   95% CI {b['ΔAP 95% CI']}   "
          f"P(Δ<=0)={boot['ap_p_le0']:.3f}")
    print(f"  (AP ngẫu nhiên = tỷ lệ fraud trên test = {base_rate:.4f})")

    # ---------------------------- CHART ----------------------------------
    colors = {"A. Tabular-only": "#4C72B0", "B. Multimodal": "#C44E52", "C. Text-only": "#55A868"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    ax = axes[0]
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        auc = roc_auc_score(y_te, p)
        ax.plot(fpr, tpr, color=colors[name], lw=2, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC trên test 2003–2008 (mẫu ghép cặp, có text)")
    ax.legend(loc="lower right", frameon=False)

    ax = axes[1]
    x = np.arange(2)
    w = 0.26
    for k, (name, _) in enumerate(probas.items()):
        r = res.iloc[k]
        vals = [r["AUC-ROC"], r["Avg Precision"]]
        bars = ax.bar(x + (k - 1) * w, vals, w, color=colors[name], label=name)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}",
                    ha="center", fontsize=8)
    ax.axhline(base_rate, color="grey", ls=":", lw=1)
    ax.text(-0.42, base_rate + 0.012, f"AP ngẫu nhiên = {base_rate:.2f}", fontsize=8,
            color="grey", ha="left",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xticks(x)
    ax.set_xticklabels(["AUC-ROC", "Average Precision"])
    ax.set_ylim(0, 1)
    ax.set_title(f"ΔAUC(B−A)={b['ΔAUC vs Tabular']:+.3f} · ΔAP(B−A)={b['ΔAP vs Tabular']:+.3f}")
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(MM_OUT_DIR / "chart_matched_fusion.png", dpi=200)
    plt.close()

    print()
    print("  Saved: multimodal/outputs/v2/comparison_results_matched.csv")
    print("  Saved: multimodal/outputs/v2/chart_matched_fusion.png")
    print("=" * 65)


if __name__ == "__main__":
    main()
