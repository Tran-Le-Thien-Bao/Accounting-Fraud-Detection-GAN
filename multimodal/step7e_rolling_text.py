# =============================================================================
# STEP 7e (MULTIMODAL) — CHẤM CUỐN THEO NĂM, THÊM TF-IDF, THUYẾT MINH VÀ ĐỐI CHỨNG QUY MÔ
# Đề tài: Financial Transaction Fraud Detection | IE105 — nhánh Multimodal
#
# step7b–7d học một lần trên 1996–2001 rồi chấm 2003–2008, và chỉ đọc 8 đoạn đầu của MD&A bằng
# FinBERT. Bước này kiểm tra ba điều:
#   1. Kết luận có phụ thuộc cách chia thời gian không? Chấm từng năm t (2000, 2001, 2003–2008),
#      mọi mô hình chỉ học các năm <= t−2 như Bao et al. (2020).
#   2. FinBERT không giúp vì nội dung, hay vì đọc thiếu? Thêm TF-IDF đọc trọn MD&A, và trọn MD&A +
#      báo cáo tài chính, thuyết minh, báo cáo kiểm toán.
#   3. Văn bản có ích thật, hay chỉ cho biết công ty lớn hay nhỏ? Công ty gian lận trong mẫu lớn hơn
#      hẳn (trung vị tổng tài sản gấp khoảng 6 lần), nên ghép thử tổng tài sản thay cho văn bản, rồi
#      ghép văn bản vào nền đã có tổng tài sản.
#
# Số liệu : XGBoost, 28 biến thô, học MỌI dòng của dataset tới năm t−2, không chỉ dòng có văn bản
# Văn bản : hồi quy logistic trên TF-IDF hoặc vector FinBERT, học các dòng có văn bản tới năm t−2
# Ghép    : 0,6 × thứ hạng của nền + 0,4 × thứ hạng của phần ghép thêm, xếp hạng trong năm t
# ΔAUC = AUC(ghép) − AUC(nền), trung bình các năm theo số ca gian lận; CI95 rút theo công ty.
# "Vụ mới": p_aaer chưa là gian lận ở năm nào <= t−2.
#
# --holdout: lặp lại phép kiểm trên 2002 và 2009–2014 (mẫu holdout_sample.csv, không có FinBERT). Nhiều vụ
# của 2002 kéo dài sang các năm chính, nên có thêm nhóm "vụ chưa chấm": vụ mới không nằm trong 8 năm chính.
#
# Dữ liệu: cùng các dòng với step7b (có văn bản, nộp trễ không quá 180 ngày).
# Chạy: python multimodal\step7e_rolling_text.py [--holdout]      (không cần GPU)
# Output: multimodal/outputs/v2/rolling_text.csv, rolling_text_holdout.csv
# =============================================================================
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, normalize
from scipy import sparse
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from step7b_matched_fusion import (  # noqa: E402
    DATA_PATH, FEATURES_28, MM_OUT_DIR, SEED, build_dataset, firm_draws, rows_with_text,
)

TEXT_DIR = Path(__file__).parent / "text_cache_v2"
NOTES_DIR = Path(__file__).parent / "notes_cache_v2"

MAIN = {"2000–2001": (2000, 2001), "2003–2008": tuple(range(2003, 2009)), "cả 8 năm": (2000, 2001, *range(2003, 2009))}
HOLDOUT = {"2002": (2002,), "2009–2014": tuple(range(2009, 2015)), "cả 7 năm": (2002, *range(2009, 2015))}
SEEDS = [0, 1, 2, 3, 4]
POS_WEIGHT = 2.33     # trọng số lớp của W-30 ở step3e
TEXT_SHARE = 0.4      # tỷ trọng phần ghép thêm; đặt trước, KHÔNG dò trên các năm được chấm
SIZE = "Tổng tài sản (đối chứng)"
N_FOLDS = 5


# ---------------------------------------------------------------------------
# 1. ĐIỂM TỪ SỐ LIỆU
# ---------------------------------------------------------------------------
def tabular_scores(df: pd.DataFrame, full: pd.DataFrame, years) -> np.ndarray:
    """Xác suất gian lận của các dòng df trong những năm cần chấm, từ mô hình học toàn bộ dataset tới năm t−2.
    XGBoost chọn mẫu con theo từng luồng, nên phải giữ nguyên n_jobs thì chạy lại mới ra đúng số cũ."""
    out = np.full(len(df), np.nan)
    for t in years:
        past = full[full["fyear"].between(1991, t - 2)]
        now = (df["fyear"] == t).values
        out[now] = np.mean([
            XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, scale_pos_weight=POS_WEIGHT,
                          subsample=0.8, colsample_bytree=0.8, random_state=s, n_jobs=8, verbosity=0)
            .fit(past[FEATURES_28], past["misstate"]).predict_proba(df.loc[now, FEATURES_28])[:, 1]
            for s in SEEDS], axis=0)
    return out


# ---------------------------------------------------------------------------
# 2. ĐIỂM TỪ VĂN BẢN
# ---------------------------------------------------------------------------
def count_words(texts: list[str]) -> sparse.csr_matrix:
    """Đếm từ một lần cho mọi hồ sơ. Từ vựng và idf vẫn chỉ lấy từ các dòng được học, xem tfidf()."""
    return CountVectorizer(token_pattern=r"[a-z]{3,}", stop_words="english", min_df=5,
                           dtype=np.int32).fit_transform(texts).tocsr()


def tfidf(counts: sparse.csr_matrix, fit: np.ndarray) -> sparse.csr_matrix:
    """TF-IDF của mọi dòng, với từ vựng và idf tính riêng trên các dòng `fit`."""
    n_docs = np.asarray((counts[fit] > 0).sum(axis=0)).ravel()
    cols = np.flatnonzero((n_docs >= 5) & (n_docs <= 0.8 * len(fit)))
    Z = counts[:, cols].astype(float)
    Z.data = 1 + np.log(Z.data)
    return normalize(Z.multiply(np.log((1 + len(fit)) / (1 + n_docs[cols])) + 1).tocsr())


def text_scores(features, solver, grid, y, firm, year, years) -> np.ndarray:
    """Điểm gian lận từ văn bản. features(fit) trả về ma trận đặc trưng của mọi dòng, học từ dòng `fit`.

    C chọn bằng kiểm định chéo trong các năm <= t−2, chia theo công ty vì văn bản các năm của
    cùng một công ty gần như giống nhau.
    """
    def model(c):
        return LogisticRegression(C=c, class_weight="balanced", solver=solver, max_iter=2000)

    out = np.full(len(y), np.nan)
    for t in years:
        fit, now = np.flatnonzero(year <= t - 2), np.flatnonzero(year == t)
        Z, yf = features(fit), y[fit]
        folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(fit, yf, firm[fit]))

        def cv_auc(c):
            oof = np.empty(len(fit))
            for a, b in folds:
                oof[b] = model(c).fit(Z[fit[a]], yf[a]).decision_function(Z[fit[b]])
            return roc_auc_score(yf, oof)

        out[now] = model(max(grid, key=cv_auc)).fit(Z[fit], yf).decision_function(Z[now])
    return out


# ---------------------------------------------------------------------------
# 3. CHẤM
# ---------------------------------------------------------------------------
def rank_in_year(score: np.ndarray, year: np.ndarray) -> np.ndarray:
    return pd.Series(score).groupby(year).rank(pct=True).values


def is_new_case(df: pd.DataFrame, full: pd.DataFrame) -> np.ndarray:
    """False cho dòng fraud có p_aaer đã là fraud ở một năm <= t−2 trong toàn dataset, còn lại True."""
    first = full[full["misstate"] == 1].groupby("p_aaer")["fyear"].min()
    return ~((df["misstate"] == 1) & (df["p_aaer"].map(first) <= df["fyear"] - 2)).values


def is_unscored_case(df: pd.DataFrame, years) -> np.ndarray:
    """False cho dòng fraud thuộc một vụ cũng có mặt trong những năm đã chấm trước, còn lại True."""
    scored = df.loc[(df["misstate"] == 1) & df["fyear"].isin(years), "p_aaer"].dropna()
    return ~((df["misstate"] == 1) & df["p_aaer"].isin(scored)).values


def mean_yearly_auc(y, score, year, years, times) -> np.ndarray:
    """AUC tính riêng từng năm rồi lấy trung bình theo số ca gian lận của năm đó, trên mỗi mẫu của times."""
    total, frauds = 0.0, 0.0
    for t in years:
        a, b = np.flatnonzero((year == t) & (y == 1)), np.flatnonzero((year == t) & (y == 0))
        w_a, w_b = times[:, a].astype(np.float32), times[:, b].astype(np.float32)
        wins = (score[b, None] < score[a]) + (score[b, None] == score[a]) / 2        # mỗi cặp (sạch, gian lận)
        total += (w_b @ wins.astype(np.float32) * w_a).sum(axis=1, dtype=float) / w_b.sum(axis=1)
        frauds += w_a.sum(axis=1)
    return total / frauds


def evaluate(y, year, cases: dict[str, np.ndarray], tab, size, texts: dict[str, np.ndarray], times, periods) -> pd.DataFrame:
    """ΔAUC khi ghép thêm từng loại điểm vào mô hình nền, theo nhóm vụ (cases: tên -> dòng được giữ) và giai đoạn."""
    def fuse(base, extra):
        return (1 - TEXT_SHARE) * rank_in_year(base, year) + TEXT_SHARE * rank_in_year(extra, year)

    added = [("số liệu", tab, name, score) for name, score in {**texts, SIZE: size}.items()]
    added += [("số liệu + tổng tài sản", fuse(tab, size), name, score) for name, score in texts.items()]
    rows = []
    for base_name, base, name, score in added:
        for group, keep in cases.items():
            for period, years in periods.items():
                a, b = (mean_yearly_auc(y[keep], s[keep], year[keep], years, times[:, keep])
                        for s in (base, fuse(base, score)))
                lo, hi = np.nanpercentile((b - a)[1:], [2.5, 97.5])
                rows.append({"Nền": base_name, "Ghép thêm": name, "Đánh giá": group, "Năm chấm": period,
                             "n_fraud": int(y[keep & np.isin(year, years)].sum()),
                             "AUC_nền": round(a[0], 4), "AUC_ghép": round(b[0], 4),
                             "ΔAUC": round(b[0] - a[0], 4), "ΔAUC_CI_lo": round(lo, 4), "ΔAUC_CI_hi": round(hi, 4)})
    return pd.DataFrame(rows)


def main():
    if hasattr(sys.stdout, "reconfigure"):       # terminal Windows cp1252 không in được tiếng Việt
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    holdout = "--holdout" in sys.argv[1:]
    periods, out = (HOLDOUT, "rolling_text_holdout.csv") if holdout else (MAIN, "rolling_text.csv")
    years = max(periods.values(), key=len)
    full = pd.read_csv(DATA_PATH, usecols=["gvkey", "fyear", "misstate", "p_aaer"] + FEATURES_28)
    full["misstate"] = full["misstate"].fillna(0).astype(int)
    rows, finbert = build_dataset()
    if holdout:
        rows = pd.concat([rows, rows_with_text("fetch_index_holdout.csv")])
    df = rows[["gvkey", "fyear"]].merge(full, on=["gvkey", "fyear"], how="left", validate="one_to_one")
    y, firm, year = (df[c].values.astype(int) for c in ("misstate", "gvkey", "fyear"))
    print(f"  {len(df):,} dòng có văn bản, {y.sum()} fraud; chấm {np.isin(year, years).sum():,} dòng")

    print("  Đếm từ ...", flush=True)
    names = [f"{g}_{t}.txt" for g, t in zip(firm, year)]
    if not all((NOTES_DIR / n).exists() for n in names):
        raise SystemExit("Thiếu notes_cache_v2: chạy lại step5_fetch_10k_text.py (chỉ trích lại từ raw_cache, không tải).")
    mda, notes = (count_words([(d / n).read_text(encoding="utf-8") for n in names]) for d in (TEXT_DIR, NOTES_DIR))

    print("  Mô hình văn bản ...", flush=True)
    grid, labels = 10.0 ** np.arange(-1, 3), (y, firm, year, years)
    texts = {} if holdout else {"FinBERT, MD&A": text_scores(
        lambda f: StandardScaler().fit(finbert[f]).transform(finbert), "lbfgs", 10.0 ** np.arange(-5, 0), *labels)}
    texts["TF-IDF, MD&A"] = text_scores(lambda f: tfidf(mda, f), "liblinear", grid, *labels)
    texts["TF-IDF, MD&A + thuyết minh"] = text_scores(
        lambda f: sparse.hstack([tfidf(mda, f), tfidf(notes, f)]).tocsr(), "liblinear", grid, *labels)
    print("  Mô hình số liệu ...", flush=True)
    new = is_new_case(df, full)
    cases = {"mọi vụ": np.ones(len(df), bool), "vụ mới": new}
    if holdout:
        cases["vụ chưa chấm"] = new & is_unscored_case(df, MAIN["cả 8 năm"])
    times = np.vstack([np.ones((1, len(df)), np.int16), firm_draws(firm)])      # dòng 0 là mẫu gốc
    res = evaluate(y, year, cases, tabular_scores(df, full, years), df["at"].values, texts, times, periods)
    res.to_csv(MM_OUT_DIR / out, index=False, encoding="utf-8-sig")
    print(res.to_string(index=False))
    print(f"  Saved: multimodal/outputs/v2/{out}")


if __name__ == "__main__":
    main()
