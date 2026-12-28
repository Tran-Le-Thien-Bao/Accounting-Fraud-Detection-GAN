# =============================================================================
# GENERATE CHARTS v2 — Biểu đồ cho báo cáo NCKH (số liệu 5 seed, đã kiểm chứng)
# Đề tài: Financial Transaction Fraud Detection | IE105
#
# Thay thế generate_charts.py (vẽ từ số step3 cũ, 1 seed). Đọc kết quả từ:
#   outputs/robustness/serial_*.csv, serial_proba_*.npy (step3d — THIẾT LẬP CHÍNH)
#   outputs/robustness/weight_control_deltas.csv        (step3e — đối chứng trọng số lớp)
#   outputs/robustness/raw28_*.csv                      (step3c — chưa xử lý serial, minh họa rò rỉ)
#   outputs/robustness/summary.csv                       (step3b — 42 biến)
#   outputs/robustness/ctgan_quality_ks.csv              (chất lượng CTGAN)
#   multimodal/outputs/v2/serial_check.csv              (step7d — nhánh văn bản, dữ liệu MD&A tải lại)
#   multimodal/outputs/v2/rolling_text.csv              (step7e — chấm từng năm, đối chứng quy mô)
# Xuất PNG 300 dpi + PDF vào outputs/charts_v2/. Hình được vẽ đúng khổ in (rộng 16 cm), nên cỡ chữ đặt ở
# đây là cỡ chữ thật trên giấy; tên hình và điều kiện thí nghiệm nằm ở chú thích trong báo cáo.
#
# Chạy: python generate_charts_v2.py              (cần: matplotlib, xgboost)
#       python generate_charts_v2.py fig8 fig10   (chỉ vẽ lại vài hình)
# Lưu ý: fig7 vẽ từ shap_raw28_xgb.csv có sẵn và chỉ huấn luyện lại XGBoost khi thiếu file này
# (phiên bản XGBoost khác cho giá trị SHAP hơi khác).
# =============================================================================
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

import step3b_robustness as s3b

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
ROB = OUT / "robustness"
MM = ROOT / "multimodal" / "outputs" / "v2"
FIG = OUT / "charts_v2"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    # Times New Roman (Windows) có đủ dấu tiếng Việt; DejaVu Serif dự phòng (cũng đủ dấu).
    # KHÔNG dùng Liberation Serif — thiếu nhiều ký tự như ậ, ể, ế.
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "-",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "savefig.dpi": 300, "pdf.fonttype": 42,
})
C = {"Baseline": "#7f8c8d", "SMOTE-30": "#f5b041", "SMOTE-50": "#d68910",
     "GAN-10": "#f1948a", "GAN-30": "#e74c3c", "GAN-50": "#922b21",
     "RUSBoost": "#1f3a5f", "fraud": "#e74c3c", "nonfraud": "#3498db"}
UP, DOWN, GREY = "#c0392b", "#2471a3", "#95a5a6"
CONFIGS = ["Baseline", "SMOTE-30", "SMOTE-50", "GAN-10", "GAN-30", "GAN-50"]


WIDTH = 6.3                                 # inch = 16 cm, bề rộng phần chữ của báo cáo


class Comma(ScalarFormatter):
    """Dấu phẩy thập phân trên trục, giống phần chữ của báo cáo."""
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def num(x, fmt):
    return format(x, fmt).replace(".", ",").replace("-", "−")


def save(fig, name):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(Comma())
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print(f"  ✓ {name}")


def p28(cfg, model):
    """Xác suất trung bình 5 seed — thiết lập chính (28 biến thô, đã xử lý serial fraud)."""
    return np.mean([np.load(ROB / f"serial_proba_{cfg}_{model}_s{s}.npy") for s in s3b.SEEDS], axis=0)


# ---------------------------------------------------------------------------
def fig1_fraud_by_year():
    df = pd.read_csv(ROOT / "data_FraudDetection_JAR2020.csv", usecols=["fyear", "misstate"])
    g = df.groupby("fyear")["misstate"].agg(["sum", "count"])
    g["rate"] = g["sum"] / g["count"] * 100
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    ax.axvspan(1990.5, 2001.5, color="#3498db", alpha=0.08)
    ax.axvspan(2001.5, 2002.5, color="#bdc3c7", alpha=0.35)
    ax.axvspan(2002.5, 2008.5, color="#e74c3c", alpha=0.08)
    ax.bar(g.index, g["rate"], color="#34495e", width=0.7)
    ymax = g["rate"].max()
    for x, t in [(1996, "Huấn luyện\n1991–2001"), (2002, "Bỏ\nqua"), (2005.5, "Kiểm tra\n2003–2008")]:
        ax.text(x, ymax * 1.03, t, ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, ymax * 1.3)
    ax.set_xlabel("Năm tài chính")
    ax.set_ylabel("Tỷ lệ gian lận (%)")
    fig.tight_layout()
    save(fig, "fig1_fraud_by_year")


def fig2_ctgan_quality():
    q = pd.read_csv(ROB / "ctgan_quality_ks.csv").sort_values("KS")
    raw = pd.read_csv(OUT / "train_raw.csv", usecols=["EBIT", "misstate"])
    syn = pd.read_csv(OUT / "synthetic_fraud_samples.csv", usecols=["EBIT"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 5.0), gridspec_kw={"width_ratios": [1.15, 1]}, layout="constrained")
    col = ["#e74c3c" if t == "tỷ số" else "#34495e" for t in q["loai"]]
    a.barh(q["feature"], q["KS"], color=col)
    a.set_xlabel("Thống kê KS (0 = hai phân phối trùng nhau)")
    a.set_title("(a) Khác biệt phân phối từng biến")
    a.tick_params(axis="y", labelsize=6.8, length=2, pad=1.5)
    a.margins(y=0.01)
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#34495e"),
                      plt.Rectangle((0, 0), 1, 1, color="#e74c3c")],
             labels=["28 biến thô (CTGAN sinh)", "14 tỷ số (tính lại, cắt biên)"], loc="lower right")
    real = raw.loc[raw.misstate == 1, "EBIT"].dropna()
    lo, hi = real.quantile([0.01, 0.99])
    bins = np.linspace(lo, hi, 40)
    b.hist(real.clip(lo, hi), bins=bins, density=True, alpha=0.6, color="#3498db", label="Gian lận thật")
    b.hist(syn["EBIT"], bins=bins, density=True, alpha=0.6, color="#e74c3c", label="Mẫu CTGAN")
    edge = float(q.set_index("feature").loc["EBIT", "%_tai_bien_clip"]) * 100
    b.set_title(f"(b) EBIT: {num(edge, '.1f')}% mẫu CTGAN ở biên cắt")
    b.set_xlabel("EBIT (từ phân vị 1% đến 99% của gian lận thật)")
    b.set_ylabel("Mật độ")
    b.legend()
    save(fig, "fig2_ctgan_quality")


SER_CONFIGS = ["Baseline", "SMOTE-30", "GAN-10", "GAN-30", "GAN-50"]


def fig3_main_results():
    """Kết quả chính: 28 biến thô, ĐÃ xử lý serial fraud (step3d)."""
    s = pd.read_csv(ROB / "serial_summary.csv")
    y = np.load(OUT / "y_test.npy")
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.0))
    panels = [("FULL", "AUC", "(a) AUC, toàn bộ tập kiểm tra"), ("UNSEEN", "AUC", "(b) AUC, chỉ vụ gian lận mới"),
              ("FULL", "AP", "(c) AP, toàn bộ tập kiểm tra"), ("UNSEEN", "AP", "(d) AP, chỉ vụ gian lận mới")]
    rand = {"FULL": y.mean(), "UNSEEN": 173 / (len(y) - 88)}
    for ax, (ev, metric, title) in zip(axes.flat, panels):
        se = s[s.Eval == ev]
        rus = se[se.Model == "RUSBoost"].iloc[0]
        x = np.arange(2)
        w = 0.15
        for i, cfg in enumerate(SER_CONFIGS):
            vals, errs = [], []
            for m in ["XGBoost", "LightGBM"]:
                r = se[(se.Model == m) & (se.Config == cfg)].iloc[0]
                vals.append(r[f"{metric}_mean"]); errs.append(r[f"{metric}_std"])
            ax.bar(x + (i - 2) * w, vals, w, yerr=errs, capsize=1.5, error_kw={"lw": 0.8}, color=C[cfg], label=cfg)
        ax.axhline(rus[f"{metric}_mean"], color=C["RUSBoost"], ls="--", lw=1.1, label="RUSBoost")
        ax.set_xticks(x, ["XGBoost", "LightGBM"])
        ax.set_title(title)
        if metric == "AUC":
            ax.set_ylim(0.60, 0.74); ax.set_ylabel("AUC")
        else:
            ax.axhline(rand[ev], color="#333", ls=":", lw=1.1, label="Xếp ngẫu nhiên")
            ax.set_ylabel("AP")
    h, l = axes[1, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0), frameon=False)
    save(fig, "fig3_main_results")


def fig9_leakage():
    """Mức đội AUC do không xử lý serial fraud."""
    s28 = pd.read_csv(ROB / "raw28_summary.csv")
    ss = pd.read_csv(ROB / "serial_summary.csv")
    combos = [("RUSBoost", "Baseline"), ("XGBoost", "Baseline"), ("XGBoost", "GAN-30"),
              ("LightGBM", "Baseline"), ("LightGBM", "GAN-30")]
    v0 = [s28[(s28.Model == m) & (s28.Config == c)].iloc[0]["AUC_mean"] for m, c in combos]
    v1 = [ss[(ss.Eval == "FULL") & (ss.Model == m) & (ss.Config == c)].iloc[0]["AUC_mean"] for m, c in combos]
    v2 = [ss[(ss.Eval == "UNSEEN") & (ss.Model == m) & (ss.Config == c)].iloc[0]["AUC_mean"] for m, c in combos]
    x = np.arange(len(combos))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.bar(x - 0.27, v0, 0.27, color="#bdc3c7", label="Không xử lý (có rò rỉ)")
    ax.bar(x, v1, 0.27, color="#5d6d7e", label="Đã xử lý, toàn bộ tập kiểm tra")
    ax.bar(x + 0.27, v2, 0.27, color="#1c2833", label="Đã xử lý, chỉ vụ gian lận mới")
    for xi, a, b in zip(x, v0, v1):
        ax.annotate(num(b - a, ".3f"), (xi - 0.13, max(a, b) + 0.004), ha="center", fontsize=8, color="#c0392b")
    ax.set_xticks(x, [f"{m}\n{c}" for m, c in combos])
    ax.set_ylim(0.60, 0.78); ax.set_ylabel("AUC")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(loc="upper center", ncol=3, frameon=False)
    save(fig, "fig9_serial_leakage")


def fig4_roc_pr():
    y = np.load(OUT / "y_test.npy").astype(int)
    curves = [("RUSBoost", "Baseline", "RUSBoost", C["RUSBoost"], "--"),
              ("XGBoost", "Baseline", "XGBoost Baseline", C["Baseline"], "-"),
              ("XGBoost", "SMOTE-30", "XGBoost SMOTE-30", C["SMOTE-50"], "-"),
              ("XGBoost", "GAN-30", "XGBoost GAN-30", C["GAN-30"], "-"),
              ("LightGBM", "GAN-30", "LightGBM GAN-30", C["GAN-50"], "-.")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 3.2))
    for m, cfg, lab, col, ls in curves:
        p = p28(cfg, m)
        fpr, tpr, _ = roc_curve(y, p)
        a.plot(fpr, tpr, color=col, ls=ls, lw=1.2, label=f"{lab} ({num(s3b._fast_auc(y, p), '.3f')})")
        pr, rc, _ = precision_recall_curve(y, p)
        b.plot(rc, pr, color=col, ls=ls, lw=1.2, label=f"{lab} ({num(average_precision_score(y, p), '.4f')})")
    a.plot([0, 1], [0, 1], color="#bbb", ls=":")
    a.set_xlabel("Tỷ lệ dương tính giả (FPR)"); a.set_ylabel("Tỷ lệ dương tính thật (TPR)")
    a.set_title("(a) Đường ROC"); a.legend(loc="lower right", fontsize=7, title="Mô hình (AUC)", title_fontsize=7)
    b.axhline(y.mean(), color="#bbb", ls=":")
    b.set_xlabel("Recall"); b.set_ylabel("Precision")
    b.set_title("(b) Đường Precision–Recall"); b.set_ylim(0, 0.1)
    b.legend(loc="upper right", fontsize=7, title="Mô hình (AP)", title_fontsize=7)
    fig.tight_layout()
    save(fig, "fig4_roc_pr")


def fig5_forest():
    """ΔAUC có CI95 — thiết lập chính (đã xử lý serial fraud), FULL và UNSEEN."""
    d = pd.read_csv(ROB / "serial_deltas.csv")
    keep = [("XGBoost GAN-30", "XGBoost Baseline"), ("LightGBM GAN-30", "LightGBM Baseline"),
            ("XGBoost GAN-10", "XGBoost Baseline"), ("LightGBM GAN-10", "LightGBM Baseline"),
            ("XGBoost SMOTE-30", "XGBoost Baseline"), ("LightGBM SMOTE-30", "LightGBM Baseline"),
            ("XGBoost GAN-30", "XGBoost SMOTE-30"), ("LightGBM GAN-30", "LightGBM SMOTE-30"),
            ("XGBoost GAN-30", "RUSBoost Baseline"), ("LightGBM GAN-30", "RUSBoost Baseline")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.4), sharey=True)
    for ax, ev, t in [(axes[0], "FULL", "(a) Toàn bộ tập kiểm tra"), (axes[1], "UNSEEN", "(b) Chỉ vụ gian lận mới")]:
        de = d[d.Eval == ev]
        rows = [de[(de["Mới"] == a) & (de["Tham chiếu"] == b)].iloc[0] for a, b in keep]
        labels = [f"{a.replace(' ', ', ')} so với {b.split()[0] if b.startswith('RUS') else b.split()[1]}" for a, b in keep]
        k = "AUC"
        yy = np.arange(len(rows))[::-1]
        for yi, r in zip(yy, rows):
            lo, hi, mu = r[f"Δ{k}_CI_lo"], r[f"Δ{k}_CI_hi"], r[f"Δ{k}_mean"]
            sig = lo > 0 or hi < 0
            col = (UP if mu > 0 else DOWN) if sig else GREY
            ax.plot([lo, hi], [yi, yi], color=col, lw=1.6)
            ax.plot(mu, yi, "o", color=col, ms=4.5)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(t)
        ax.set_xlabel("ΔAUC")
        ax.set_yticks(yy, labels)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    handles = [plt.Line2D([], [], color=c, marker="o", ms=4.5, lw=1.6, label=t) for c, t in
               [(UP, "Tăng, CI95 không chứa 0"), (DOWN, "Giảm, CI95 không chứa 0"), (GREY, "CI95 chứa 0")]]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0))
    save(fig, "fig5_forest_deltas")


def fig6_raw_vs_ratio():
    s28 = pd.read_csv(ROB / "raw28_summary.csv")
    s42 = pd.read_csv(ROB / "summary.csv")
    combos = [("XGBoost", "Baseline"), ("XGBoost", "GAN-30"), ("LightGBM", "Baseline"), ("LightGBM", "GAN-30")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    for ax, k, lab in [(axes[0], "AUC", "AUC"), (axes[1], "AP", "AP")]:
        x = np.arange(len(combos))
        v42 = [s42[(s42.Model == m) & (s42.Config == c)].iloc[0][f"{k}_mean"] for m, c in combos]
        v28 = [s28[(s28.Model == m) & (s28.Config == c)].iloc[0][f"{k}_mean"] for m, c in combos]
        ax.bar(x - 0.18, v42, 0.36, color="#bdc3c7", label="42 biến (28 biến thô và 14 tỷ số)")
        ax.bar(x + 0.18, v28, 0.36, color="#34495e", label="28 biến thô")
        ax.set_xticks(x, [f"{m}\n{c}" for m, c in combos])
        ax.set_ylabel(lab)
        if k == "AUC":
            ax.set_ylim(0.66, 0.79)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    save(fig, "fig6_raw28_vs_42")


def compute_shap():
    """Mean|SHAP| của XGBoost Baseline và GAN-30 (seed 0). Kết quả đổi theo phiên bản XGBoost."""
    # TreeSHAP tích hợp sẵn của XGBoost (pred_contribs) — tránh lỗi tương thích
    # giữa gói `shap` và XGBoost 3.x; cùng thuật toán TreeSHAP chính xác.
    import xgboost as xgb
    from step3d_serial_fraud import serial_masks
    X_raw, y_raw, X_syn, X_test, _ = s3b.load_base()
    recode, _ = serial_masks()
    y_raw = np.where(recode, 0, y_raw)          # cùng thiết lập chính: đã xử lý serial fraud
    X_raw, X_syn, X_te = X_raw[:, :28], X_syn[:, :28], X_test[:, :28]
    names = s3b.FEATURES_28
    res = {}
    for cfg in ["Baseline", "GAN-30"]:
        X, y = s3b.build_train(cfg, 0, X_raw, y_raw, X_syn)
        spw = (y == 0).sum() / max((y == 1).sum(), 1)
        m = s3b.make_model("XGBoost", spw, 0).fit(X, y)
        sv = m.get_booster().predict(xgb.DMatrix(X_te), pred_contribs=True)[:, :-1]  # bỏ cột bias
        res[cfg] = pd.Series(np.abs(sv).mean(0), index=names)
    imp = pd.DataFrame(res)
    imp["rank_base"] = imp["Baseline"].rank(ascending=False)
    imp["rank_gan"] = imp["GAN-30"].rank(ascending=False)
    return imp.sort_values("Baseline", ascending=False)


def fig7_shap():
    """Vẽ từ shap_raw28_xgb.csv. Muốn huấn luyện và tính lại thì xóa file đó trước khi chạy."""
    csv = ROB / "shap_raw28_xgb.csv"
    if not csv.exists():
        compute_shap().to_csv(csv)
    imp = pd.read_csv(csv, index_col=0)
    rho = imp[["Baseline", "GAN-30"]].corr(method="spearman").iloc[0, 1]
    top = imp.sort_values("Baseline", ascending=False).head(12).index[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)
    for ax, cfg, col in [(axes[0], "Baseline", C["Baseline"]), (axes[1], "GAN-30", C["GAN-30"])]:
        v = imp.loc[top, cfg] / imp[cfg].sum() * 100
        ax.barh(range(len(top)), v, color=col)
        ax.set_yticks(range(len(top)), top)
        ax.set_xlabel("Tỷ trọng trong tổng |SHAP| trung bình (%)")
        ax.set_title(f"({'a' if cfg == 'Baseline' else 'b'}) XGBoost {cfg}")
    fig.tight_layout()
    save(fig, "fig7_shap_raw28")
    return rho


def fig8_multimodal():
    """Nhánh multimodal: A/B/C và mốc A_full trong 4 tình huống (multimodal/step7d_serial_check.py)."""
    s = pd.read_csv(MM / "serial_check.csv")
    s["lab"] = s["Nhãn train"].map({"gốc": "Nhãn gốc", "gán lại (serial)": "Gán lại nhãn"}) + "\n" + \
        s["Đánh giá"].map({"FULL": "toàn bộ", "UNSEEN": "vụ mới"})
    cfg = [("A", "A: 42 biến số", "#7f8c8d"), ("B", "B: số + FinBERT", "#e74c3c"), ("C", "C: chỉ FinBERT", "#5dade2"),
           ("A_full", "A_full: như A, học toàn bộ train", "#1f3a5f")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    x = np.arange(len(s))
    for ax, k, lab in [(axes[0], "AUC", "AUC"), (axes[1], "AP", "AP")]:
        for i, (c, name, col) in enumerate(cfg):
            ax.bar(x + (i - 1.5) * 0.21, s[f"{k}_{c}"], 0.21, color=col, label=name)
        if k == "AUC":
            ax.axhline(0.5, color="#555", ls=":", lw=1.1, label="Xếp ngẫu nhiên"); ax.set_ylim(0.45, 0.80)
        else:
            for xi, r in zip(x, s["AP_ngẫu_nhiên"]):
                ax.plot([xi - 0.42, xi + 0.42], [r, r], color="#555", ls=":", lw=1.1)
            ax.set_ylim(0, 0.65)
        ax.set_xticks(x, s["lab"], fontsize=7.5)
        ax.set_ylabel(lab)
        ax.set_title(f"({'a' if k == 'AUC' else 'b'}) {lab}")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[1:] + h[:1], l[1:] + l[:1], loc="lower center", ncol=5, frameon=False, fontsize=7.5,
               columnspacing=1.2, handlelength=1.4, bbox_to_anchor=(0.5, 0))
    save(fig, "fig8_multimodal")


def fig10_weight_control():
    """Đối chứng trọng số lớp (step3e): tách ΔAUC thành phần do trọng số và phần do mẫu CTGAN."""
    d = pd.read_csv(ROB / "weight_control_deltas.csv")
    w = pd.read_csv(ROB / "weight_control_summary.csv").set_index(["Eval", "Model", "Config"]).Weight
    groups = [(m, r) for m in ("LightGBM", "XGBoost") for r in ("10", "30", "50")]
    parts = [("W-{}", "Baseline", "Riêng trọng số lớp (W-x so với Baseline)", DOWN, "s", 0.17),
             ("GAN-{}", "W-{}", "Riêng mẫu CTGAN (GAN-x so với W-x)", C["GAN-30"], "o", -0.17)]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.4), sharex=True, sharey=True)
    pos = {g: 5 - i + (0.5 if g[0] == "LightGBM" else 0) for i, g in enumerate(groups)}
    for ax, ev, title in [(axes[0], "FULL", "(a) Toàn bộ tập kiểm tra"), (axes[1], "UNSEEN", "(b) Chỉ vụ gian lận mới")]:
        for (m, r), y0 in pos.items():
            for new, ref, lab, col, mk, off in parts:
                q = d[(d.Eval == ev) & (d["Mới"] == f"{m} {new.format(r)}") & (d["Tham chiếu"] == f"{m} {ref.format(r)}")].iloc[0]
                lo, hi = q["ΔAUC_CI_lo"], q["ΔAUC_CI_hi"]
                ax.plot([lo, hi], [y0 + off] * 2, color=col, lw=1.6, solid_capstyle="round")
                ax.plot(q["ΔAUC_mean"], y0 + off, mk, ms=5, mew=1.2, markeredgecolor=col,
                        color=col if lo > 0 or hi < 0 else "white")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("ΔAUC")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(list(pos.values()), [f"{m}, x = {r} (trọng số {num(w['FULL', m, f'GAN-{r}'], '.2f')})" for m, r in pos])
    handles = [plt.Line2D([], [], color=col, marker=mk, ms=5, lw=1.6, label=lab) for _, _, lab, col, mk, _ in parts]
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0))
    save(fig, "fig10_weight_control")


def fig11_text_vs_size():
    """Chấm từng năm (step7e), chỉ vụ mới: văn bản có hơn đúng một con số là tổng tài sản không?"""
    d = pd.read_csv(MM / "rolling_text.csv")
    d = d[d["Đánh giá"] == "vụ mới"]
    pos, ticks = {}, []
    for base, g in d.groupby("Nền", sort=False):
        ticks.append((-len(ticks), f"Nền: {base}"))
        for name in g["Ghép thêm"].unique():
            pos[base, name] = -len(ticks)
            ticks.append((-len(ticks), f"+ {name}"))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.9), sharex=True, sharey=True)
    for ax, (period, g) in zip(axes, d.groupby("Năm chấm", sort=False)):
        for _, r in g.iterrows():
            y0, lo, hi = pos[r["Nền"], r["Ghép thêm"]], r["ΔAUC_CI_lo"], r["ΔAUC_CI_hi"]
            size = "đối chứng" in r["Ghép thêm"]
            col, mk = (C["GAN-30"], "s") if size else (DOWN, "o")
            ax.plot([lo, hi], [y0, y0], color=col, lw=1.6, solid_capstyle="round")
            ax.plot(r["ΔAUC"], y0, mk, ms=5, mew=1.2, markeredgecolor=col, color=col if lo > 0 or hi < 0 else "white")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{period[0].upper()}{period[1:]} ({g['n_fraud'].iloc[0]} ca)")
        ax.set_xlabel("ΔAUC")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(*zip(*ticks))
    for label in axes[0].get_yticklabels():
        label.set_fontweight("bold" if label.get_text().startswith("Nền") else "normal")
    handles = [plt.Line2D([], [], color=c, marker=mk, ms=5, lw=1.6, label=t) for c, mk, t in
               [(DOWN, "o", "Ghép thêm văn bản"), (C["GAN-30"], "s", "Ghép thêm tổng tài sản")]]
    handles.append(plt.Line2D([], [], color="#555", marker="o", ms=5, mew=1.2, lw=0, markerfacecolor="white", label="Ruột trắng: khoảng tin cậy 95% chứa 0"))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0))
    save(fig, "fig11_text_vs_size")


FIGURES = {"fig1": fig1_fraud_by_year, "fig2": fig2_ctgan_quality, "fig3": fig3_main_results, "fig4": fig4_roc_pr,
           "fig5": fig5_forest, "fig6": fig6_raw_vs_ratio, "fig7": fig7_shap, "fig8": fig8_multimodal,
           "fig9": fig9_leakage, "fig10": fig10_weight_control, "fig11": fig11_text_vs_size}

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):       # terminal Windows cp1252 không in được tiếng Việt
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("Vẽ biểu đồ vào", FIG)
    for name in sys.argv[1:] or FIGURES:
        res = FIGURES[name]()
        if name == "fig7":
            print(f"    Spearman rho SHAP Baseline vs GAN-30 = {res:.3f}")
