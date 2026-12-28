# =============================================================================
# STEP 8 (MULTIMODAL) — ĐẶC TRƯNG VĂN BẢN DIỄN GIẢI ĐƯỢC (LOUGHRAN–McDONALD)
# Đề tài: Financial Transaction Fraud Detection | IE105 — nhánh Multimodal
#
# Vấn đề: đặc trưng FinBERT (text_pc1..50) không nói được "văn bản gian lận khác ở
# chỗ nào". Bước này tính các đặc trưng có ý nghĩa từ ngữ trên CÙNG mẫu với step7b
# (matched_sample ∩ status==ok; train 1996–2001, test 2003–2008):
#   - Tỷ lệ từ theo từ điển Loughran–McDonald: negative, positive, uncertainty,
#     litigious, constraining, modal mạnh, modal yếu; net tone.
#   - Độ dài & độ khó đọc: log số từ, độ dài câu trung bình, % từ phức (≥3 âm tiết),
#     chỉ số Gunning Fog.
#
# Đầu ra:
#   1. So sánh đơn biến fraud vs non-fraud (Mann–Whitney) → trả lời "khác ở đâu", kèm
#      kiểm định lại sau khi loại ảnh hưởng của quy mô công ty và năm, mỗi công ty tính
#      một lần (công ty gian lận trong mẫu lớn hơn hẳn, và MD&A của công ty lớn dài hơn).
#   2. Thêm LM vào mô hình: A (số) vs A+LM, B (số+FinBERT) vs B+LM, và LM-only;
#      5 seed XGBoost + CI95 bootstrap ghép cặp theo công ty (seed-averaged), trong 4 tình huống như
#      step7d: nhãn gốc | gán lại (serial fraud) × test FULL | UNSEEN.
#
# Từ điển: file LM.csv đi kèm gói `pysentiment2` (pip install pysentiment2).
# Chạy:  python multimodal\step8_lm_features.py
# =============================================================================
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from step7b_matched_fusion import (  # noqa: E402
    DATA_PATH, MM_OUT_DIR, fit_predict_xgb, paired_bootstrap_delta, prepare_data,
)
from step7d_serial_check import serial_labels  # noqa: E402

CACHE_DIR = Path(__file__).parent / "text_cache_v2"
SEEDS = [0, 1, 2, 3, 4]

LM_CATS = {
    "lm_negative": "Negative", "lm_positive": "Positive", "lm_uncertainty": "Uncertainty",
    "lm_litigious": "Litigious", "lm_constraining": "Constraining",
}
LM_FEATURES = list(LM_CATS) + ["lm_modal_strong", "lm_modal_weak", "lm_net_tone",
                               "log_words", "avg_sentence_len", "pct_complex", "fog_index"]

LABELS_VI = {
    "lm_negative": "% từ tiêu cực", "lm_positive": "% từ tích cực",
    "lm_uncertainty": "% từ không chắc chắn", "lm_litigious": "% từ pháp lý/kiện tụng",
    "lm_constraining": "% từ ràng buộc", "lm_modal_strong": "% modal mạnh (will, must…)",
    "lm_modal_weak": "% modal yếu (may, could…)", "lm_net_tone": "Net tone (pos−neg)/(pos+neg)",
    "log_words": "log(số từ MD&A)", "avg_sentence_len": "Độ dài câu TB (từ)",
    "pct_complex": "% từ phức (≥3 âm tiết)", "fog_index": "Gunning Fog",
}


# ---------------------------------------------------------------------------
# 1. TỪ ĐIỂN
# ---------------------------------------------------------------------------
def load_lm() -> pd.DataFrame:
    try:
        import pysentiment2
    except ImportError as e:
        raise SystemExit("Cần cài: pip install pysentiment2") from e
    path = Path(pysentiment2.__file__).parent / "static" / "LM.csv"
    lm = pd.read_csv(path, usecols=["Word", "Syllables", "Modal"] + list(LM_CATS.values()))
    lm["Word"] = lm["Word"].astype(str).str.upper()
    return lm.set_index("Word")


# ---------------------------------------------------------------------------
# 2. ĐẶC TRƯNG CHO MỘT VĂN BẢN
# ---------------------------------------------------------------------------
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENT_RE = re.compile(r"[.!?]+(?:\s|$)")


def doc_features(text: str, sets: dict, syll: dict) -> dict:
    words = [w.upper() for w in WORD_RE.findall(text) if len(w) > 1]
    n = max(len(words), 1)
    out = {k: sum(w in sets[k] for w in words) / n * 100 for k in LM_CATS}
    out["lm_modal_strong"] = sum(w in sets["modal_strong"] for w in words) / n * 100
    out["lm_modal_weak"] = sum(w in sets["modal_weak"] for w in words) / n * 100
    pos, neg = out["lm_positive"], out["lm_negative"]
    out["lm_net_tone"] = (pos - neg) / (pos + neg) if (pos + neg) > 0 else 0.0
    n_sent = max(len(SENT_RE.findall(text)), 1)
    out["log_words"] = float(np.log1p(len(words)))
    out["avg_sentence_len"] = len(words) / n_sent
    out["pct_complex"] = sum(syll.get(w, 1) >= 3 for w in words) / n * 100
    out["fog_index"] = 0.4 * (out["avg_sentence_len"] + out["pct_complex"])
    return out


def build_lm_table(df: pd.DataFrame) -> pd.DataFrame:
    lm = load_lm()
    sets = {k: set(lm.index[lm[c] != 0]) for k, c in LM_CATS.items()}
    sets["modal_strong"] = set(lm.index[lm["Modal"] == 1])
    sets["modal_weak"] = set(lm.index[lm["Modal"] == 3])
    syll = lm["Syllables"].to_dict()

    rows = []
    for g, y in zip(df["gvkey"].astype(int), df["fyear"].astype(int)):
        f = CACHE_DIR / f"{g}_{y}.txt"
        if not f.exists():
            raise FileNotFoundError(f"Thiếu {f.name} trong {CACHE_DIR.name} (status=ok nhưng không có file).")
        rows.append(doc_features(f.read_text(encoding="utf-8", errors="ignore"), sets, syll))
    out = pd.DataFrame(rows)
    out.insert(0, "fyear", df["fyear"].values)
    out.insert(0, "gvkey", df["gvkey"].values)
    out["misstate"] = df["misstate"].values
    out["split"] = df["split"].values
    return out


# ---------------------------------------------------------------------------
# 3. SO SÁNH ĐƠN BIẾN
# ---------------------------------------------------------------------------
def holm(p: np.ndarray) -> np.ndarray:
    """Giá trị p hiệu chỉnh Holm, trả về theo đúng thứ tự đầu vào."""
    order = np.argsort(p, kind="stable")
    adj = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    out = np.empty(len(p))
    out[order] = adj
    return out


def p_size_year_firm(lmdf: pd.DataFrame, col: str) -> float:
    """p Mann–Whitney của phần còn lại sau khi trừ ảnh hưởng của log tổng tài sản (bậc 2) và
    năm; mỗi công ty (theo từng nhãn) chỉ góp một giá trị trung bình, vì các năm của cùng
    một công ty không độc lập với nhau."""
    size = np.log1p(lmdf["at"].clip(lower=0).values)
    Z = np.column_stack([np.ones(len(lmdf)), size, size ** 2,
                         pd.get_dummies(lmdf["fyear"], drop_first=True).values.astype(float)])
    x = lmdf[col].values.astype(float)
    resid = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    firm = lmdf.assign(resid=resid).groupby(["gvkey", "misstate"]).resid.mean().reset_index()
    return mannwhitneyu(firm.resid[firm.misstate == 1], firm.resid[firm.misstate == 0],
                        alternative="two-sided").pvalue


def univariate(lmdf: pd.DataFrame) -> pd.DataFrame:
    at = pd.read_csv(DATA_PATH, usecols=["gvkey", "fyear", "at"]).drop_duplicates(["gvkey", "fyear"])
    lmdf = lmdf.merge(at, on=["gvkey", "fyear"], how="left", validate="one_to_one")
    rows = []
    fr, nf = lmdf[lmdf.misstate == 1], lmdf[lmdf.misstate == 0]
    for c in LM_FEATURES:
        _, p = mannwhitneyu(fr[c], nf[c], alternative="two-sided")
        rows.append({
            "feature": c, "mô tả": LABELS_VI[c],
            "median_fraud": round(fr[c].median(), 4), "median_nonfraud": round(nf[c].median(), 4),
            "mean_fraud": round(fr[c].mean(), 4), "mean_nonfraud": round(nf[c].mean(), 4),
            "hướng": "fraud cao hơn" if fr[c].median() > nf[c].median() else "fraud thấp hơn",
            "p_value": p, "p_adj": p_size_year_firm(lmdf, c),
            "spearman_at": round(lmdf[c].corr(lmdf["at"], method="spearman"), 2),
        })
    res = pd.DataFrame(rows).sort_values("p_value")
    # Hiệu chỉnh Holm cho 12 kiểm định; p_adj = đã loại quy mô + năm, mỗi công ty tính một lần
    res["p_holm"] = holm(res["p_value"].values)
    res["p_adj_holm"] = holm(res["p_adj"].values)
    for c in ("p_value", "p_holm", "p_adj", "p_adj_holm"):
        res[c] = res[c].map(lambda v: float(f"{v:.3g}"))
    res["median_at_fraud"], res["median_at_nonfraud"] = round(fr["at"].median(), 1), round(nf["at"].median(), 1)
    return res


# ---------------------------------------------------------------------------
# 4. MÔ HÌNH
# ---------------------------------------------------------------------------
def run_models(d: dict, X_lm: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chạy 5 cấu hình trong 4 tình huống (nhãn gốc | gán lại × test FULL | UNSEEN)."""
    tr, te, y = d["tr"], d["te"], d["y"]
    recode, seen = serial_labels(d)
    feats = {
        "A. Tabular": d["X_tab"],
        "A+LM": np.hstack([d["X_tab"], X_lm]),
        "B. Tabular+FinBERT": np.hstack([d["X_tab"], d["text_pca"]]),
        "B+LM": np.hstack([d["X_tab"], d["text_pca"], X_lm]),
        "LM-only": X_lm,
    }
    evals = {"FULL": np.ones(int(te.sum()), bool), "UNSEEN": ~seen[te]}
    summ_all, drows = [], []
    for lab, yy in {"gốc": y, "gán lại (serial)": np.where(recode, 0, y)}.items():
        probs = {k: [fit_predict_xgb(X[tr], yy[tr], X[te], seed=s) for s in SEEDS] for k, X in feats.items()}
        for ev, m in evals.items():
            yte, where = y[te][m], {"Nhãn train": lab, "Đánh giá": ev}
            runs = pd.DataFrame([{"seed": s, "config": k, "AUC": roc_auc_score(yte, p[m]),
                                  "AP": average_precision_score(yte, p[m])}
                                 for k, ps in probs.items() for s, p in zip(SEEDS, ps)])
            summ = runs.groupby("config")[["AUC", "AP"]].agg(["mean", "std"]).round(4)
            summ.columns = [f"{a}_{b}" for a, b in summ.columns]
            summ_all.append(summ.reindex(list(feats)).reset_index().assign(**where))

            # So sánh cặp: chênh lệch theo seed + CI bootstrap trên xác suất trung bình
            avg = {k: np.mean(ps, axis=0)[m] for k, ps in probs.items()}
            piv = runs.pivot(index="seed", columns="config")
            for new, ref in [("A+LM", "A. Tabular"), ("B+LM", "B. Tabular+FinBERT"),
                             ("B. Tabular+FinBERT", "A. Tabular")]:
                da = piv["AUC"][new] - piv["AUC"][ref]
                dp = piv["AP"][new] - piv["AP"][ref]
                ci = paired_bootstrap_delta(yte, avg[new], avg[ref], d["firm"][te][m])
                drows.append({
                    **where, "so sánh": f"{new} vs {ref}",
                    "ΔAUC_mean": round(da.mean(), 4), "seed_ΔAUC>0": f"{int((da > 0).sum())}/{len(da)}",
                    "ΔAUC_CI95": f"[{ci['auc_ci'][0]:+.4f}, {ci['auc_ci'][1]:+.4f}]",
                    "ΔAP_mean": round(dp.mean(), 4), "seed_ΔAP>0": f"{int((dp > 0).sum())}/{len(dp)}",
                    "ΔAP_CI95": f"[{ci['ap_ci'][0]:+.4f}, {ci['ap_ci'][1]:+.4f}]",
                })
    summ = pd.concat(summ_all, ignore_index=True)
    return summ[["Nhãn train", "Đánh giá"] + [c for c in summ.columns if c not in ("Nhãn train", "Đánh giá")]], \
        pd.DataFrame(drows)


# ---------------------------------------------------------------------------
# 5. MAIN
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("STEP 8: ĐẶC TRƯNG LOUGHRAN–McDONALD + ĐỘ KHÓ ĐỌC")
    print("=" * 70)
    d = prepare_data()
    df = d["df"]
    print(f"  Mẫu: {len(df)} dòng | train {d['tr'].sum()} ({d['y'][d['tr']].sum()} fraud) | "
          f"test {d['te'].sum()} ({d['y'][d['te']].sum()} fraud)")

    lmdf = build_lm_table(df)
    lmdf.to_csv(MM_OUT_DIR / "lm_features.csv", index=False)

    uni = univariate(lmdf)
    uni.to_csv(MM_OUT_DIR / "lm_univariate.csv", index=False, encoding="utf-8-sig")
    print("\n=== Fraud vs non-fraud (Mann–Whitney, toàn bộ mẫu có text) ===")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(uni[["mô tả", "median_fraud", "median_nonfraud", "hướng", "p_value", "p_holm", "p_adj",
                   "p_adj_holm", "spearman_at"]].to_string(index=False))

    X_lm = lmdf[LM_FEATURES].values.astype(np.float32)
    summ, deltas = run_models(d, X_lm)
    summ.to_csv(MM_OUT_DIR / "lm_model_summary.csv", index=False)
    deltas.to_csv(MM_OUT_DIR / "lm_model_deltas.csv", index=False, encoding="utf-8-sig")
    print("\n=== Mô hình (5 seed, test 2003–2008) ===")
    print(summ.to_string(index=False))
    print("\n=== Chênh lệch ===")
    with pd.option_context("display.width", 200):
        print(deltas.to_string(index=False))


if __name__ == "__main__":
    main()
