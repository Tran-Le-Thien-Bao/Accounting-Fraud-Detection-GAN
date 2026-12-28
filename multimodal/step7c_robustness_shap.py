# =============================================================================
# STEP 7c (MULTIMODAL) — ĐỘ ỔN ĐỊNH THEO SEED + SHAP MÔ HÌNH MULTIMODAL
# Đề tài: Financial Transaction Fraud Detection | IE105 — nhánh Multimodal
#
# 1. Robustness: chạy lại A/B/C của step7b với seed XGBoost 0..4 (dữ liệu và
#    PCA giữ cố định, chỉ random_state đổi -> ảnh hưởng subsample/colsample).
# 2. SHAP (TreeExplainer) cho mô hình B (Multimodal, seed 42) trên tập test:
#    đóng góp nhóm số (42) vs nhóm text (50 PCA), top 15, beeswarm.
#
# Dữ liệu dựng bằng step7b_matched_fusion.prepare_data() (không copy logic).
#
# Output (multimodal/outputs/v2/):
#   robustness_seeds.csv, shap_multimodal_top.csv,
#   shap_multimodal_beeswarm.png, shap_group_share.png
# =============================================================================

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from step7b_matched_fusion import (  # noqa: E402
    ALL_FEATURES, MM_OUT_DIR, SEED, fit_predict_xgb, make_xgb, prepare_data,
)

warnings.filterwarnings("ignore")

SEEDS = [0, 1, 2, 3, 4]
TOP_K = 15
CONFIGS = ["A", "B", "C"]
CONFIG_NAMES = {"A": "Tabular", "B": "Multimodal", "C": "Text-only"}


def build_feature_sets(d):
    X_tab, text_pca = d["X_tab"], d["text_pca"]
    return {"A": X_tab, "B": np.hstack([X_tab, text_pca]), "C": text_pca}


# ---------------------------------------------------------------------------
# 1. ROBUSTNESS THEO SEED
# ---------------------------------------------------------------------------
def run_robustness(d, feats):
    y, tr, te = d["y"], d["tr"], d["te"]
    y_te = y[te]
    rows = []
    for seed in SEEDS:
        row = {"seed": seed}
        for c in CONFIGS:
            X = feats[c]
            p = fit_predict_xgb(X[tr], y[tr], X[te], seed=seed)
            row[f"AUC_{c}"] = roc_auc_score(y_te, p)
            row[f"AP_{c}"] = average_precision_score(y_te, p)
        row["dAUC_B-A"] = row["AUC_B"] - row["AUC_A"]
        row["dAP_B-A"] = row["AP_B"] - row["AP_A"]
        rows.append(row)
        print(f"  seed {seed}: AUC A/B/C = {row['AUC_A']:.4f}/{row['AUC_B']:.4f}/{row['AUC_C']:.4f}"
              f" | AP A/B/C = {row['AP_A']:.4f}/{row['AP_B']:.4f}/{row['AP_C']:.4f}"
              f" | ΔAUC={row['dAUC_B-A']:+.4f} ΔAP={row['dAP_B-A']:+.4f}")

    per_seed = pd.DataFrame(rows)
    metrics = per_seed.drop(columns="seed")
    mean = metrics.mean().to_dict()
    std = metrics.std(ddof=1).to_dict()
    mean["seed"], std["seed"] = "mean", "std"
    out = pd.concat([per_seed, pd.DataFrame([mean, std])], ignore_index=True)
    num_cols = [c for c in out.columns if c != "seed"]
    out[num_cols] = out[num_cols].astype(float).round(4)
    out.to_csv(MM_OUT_DIR / "robustness_seeds.csv", index=False)

    n_pos_ap = int((per_seed["dAP_B-A"] > 0).sum())
    n_pos_auc = int((per_seed["dAUC_B-A"] > 0).sum())
    return per_seed, n_pos_ap, n_pos_auc


# ---------------------------------------------------------------------------
# 2. SHAP CHO MÔ HÌNH B (SEED 42)
# ---------------------------------------------------------------------------
def run_shap(d, feats):
    y, tr, te = d["y"], d["tr"], d["te"]
    n_text = d["text_pca"].shape[1]
    names = ALL_FEATURES + [f"text_pc{i+1}" for i in range(n_text)]

    X_tr, X_te = feats["B"][tr], feats["B"][te]
    model = make_xgb(y[tr], SEED)
    model.fit(X_tr, y[tr])

    # Sanity: đúng mô hình B của step7b
    auc = roc_auc_score(y[te], model.predict_proba(X_te)[:, 1])
    print(f"  Mô hình B seed {SEED}: AUC test = {auc:.4f} (phải trùng dòng B của step7b)")

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_te)          # (n_test, 92), đơn vị log-odds
    mean_abs = np.abs(sv).mean(axis=0)

    group = np.array(["số"] * len(ALL_FEATURES) + ["text"] * n_text)
    top = pd.DataFrame({"feature": names, "group": group, "mean_abs_shap": mean_abs})
    top = top.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    top.insert(0, "rank", np.arange(1, len(top) + 1))
    total = top["mean_abs_shap"].sum()
    top["share_pct"] = (top["mean_abs_shap"] / total * 100).round(2)
    top.to_csv(MM_OUT_DIR / "shap_multimodal_top.csv", index=False, encoding="utf-8-sig")

    share = top.groupby("group")["mean_abs_shap"].sum()
    share_pct = (share / total * 100).reindex(["số", "text"])
    n_text_top = int((top.head(TOP_K)["group"] == "text").sum())

    # --- Beeswarm top 15 ---
    expl = shap.Explanation(values=sv, base_values=explainer.expected_value,
                            data=X_te, feature_names=names)
    plt.figure()
    # max_display tính cả dòng "Sum of N other features" -> +1 để hiện đủ TOP_K
    shap.plots.beeswarm(expl, max_display=TOP_K + 1, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 6.5)
    plt.title(f"SHAP — Multimodal XGBoost (seed {SEED}), test 2003–2008, top {TOP_K}",
              fontsize=11)
    plt.tight_layout()
    plt.savefig(MM_OUT_DIR / "shap_multimodal_beeswarm.png", dpi=200, bbox_inches="tight")
    plt.close("all")

    # --- Tỷ lệ đóng góp nhóm ---
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6, 4.2))
    labels = [f"Số ({len(ALL_FEATURES)} đặc trưng)", f"Text ({n_text} PCA)"]
    bars = ax.bar(labels, share_pct.values, color=["#4C72B0", "#55A868"], width=0.55)
    for bar, v, raw in zip(bars, share_pct.values, share.reindex(["số", "text"]).values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2,
                f"{v:.1f}%\n(Σ|SHAP|={raw:.3f})", ha="center", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% tổng mean |SHAP|")
    ax.set_title("Đóng góp theo nhóm đặc trưng — mô hình Multimodal", fontsize=11)
    plt.tight_layout()
    plt.savefig(MM_OUT_DIR / "shap_group_share.png", dpi=200)
    plt.close("all")

    return top, share, share_pct, n_text_top


# ---------------------------------------------------------------------------
# 3. MAIN
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("STEP 7c (MULTIMODAL): ROBUSTNESS 5 SEED + SHAP MÔ HÌNH MULTIMODAL")
    print("=" * 70)

    d = prepare_data()
    feats = build_feature_sets(d)
    print(f"  Train {d['tr'].sum()} dòng | Test {d['te'].sum()} dòng "
          f"({d['y'][d['te']].sum()} fraud) | PCA {d['text_pca'].shape[1]} chiều\n")

    print("[1] Robustness theo seed XGBoost (0..4)")
    per_seed, n_pos_ap, n_pos_auc = run_robustness(d, feats)

    print("\n  Mean ± std trên 5 seed:")
    print(f"  {'Cấu hình':<14}{'AUC-ROC':>20}{'AP':>20}")
    for c in CONFIGS:
        a, p = per_seed[f"AUC_{c}"], per_seed[f"AP_{c}"]
        print(f"  {c}. {CONFIG_NAMES[c]:<11}{a.mean():>11.4f} ± {a.std(ddof=1):.4f}"
              f"{p.mean():>11.4f} ± {p.std(ddof=1):.4f}")
    da, dp = per_seed["dAUC_B-A"], per_seed["dAP_B-A"]
    print(f"\n  ΔAUC (B−A) = {da.mean():+.4f} ± {da.std(ddof=1):.4f}   "
          f"dương ở {n_pos_auc}/{len(SEEDS)} seed")
    print(f"  ΔAP  (B−A) = {dp.mean():+.4f} ± {dp.std(ddof=1):.4f}   "
          f"dương ở {n_pos_ap}/{len(SEEDS)} seed")

    print(f"\n[2] SHAP — mô hình B (Multimodal), seed {SEED}, tập test")
    top, share, share_pct, n_text_top = run_shap(d, feats)
    print(f"  Nhóm số : Σ mean|SHAP| = {share['số']:.4f}  -> {share_pct['số']:.1f}%")
    print(f"  Nhóm text: Σ mean|SHAP| = {share['text']:.4f}  -> {share_pct['text']:.1f}%")
    print(f"  Số đặc trưng text trong top {TOP_K}: {n_text_top}/{TOP_K}")
    print(f"\n  Top {TOP_K}:")
    print(top.head(TOP_K)[["rank", "feature", "group", "mean_abs_shap", "share_pct"]]
          .to_string(index=False))

    print()
    for f in ["robustness_seeds.csv", "shap_multimodal_top.csv",
              "shap_multimodal_beeswarm.png", "shap_group_share.png"]:
        print(f"  Saved: multimodal/outputs/v2/{f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
