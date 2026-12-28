# =============================================================================
# STEP 7f — HỌC POSITIVE-UNLABELED (PU) TRÊN SỐ LIỆU, CHẤM CUỐN THEO NĂM
# Đề tài: Financial Transaction Fraud Detection | IE105
#
# Một dòng "không gian lận" của JAR2020 có thể chỉ là chưa bị SEC phát hiện. Coi các dòng đó là CHƯA BIẾT
# thay vì sạch thì mô hình số liệu có bắt vụ mới tốt hơn không? Không dùng văn bản, chấm trên mọi dòng.
#
# Chấm từng năm 2000–2014, mô hình chấm năm t chỉ học các năm <= t−2, theo hai chế độ nhãn:
#   standard    giữ nhãn gốc
#   delayed     vụ còn kéo dài sau năm t−2 thì coi như chưa bị phát hiện, nhãn đổi thành 0
# Ba mô hình PU; hai mô hình đầu dựa trên g(x) = P(có nhãn gian lận | x) ước lượng ngoài mẫu:
#   PU-EN       học nhãn mềm của Elkan & Noto (2008)
#   PU-RN       bỏ các dòng chưa biết có g cao hơn phân vị 15% của nhóm gian lận
#   PU-Bagging  15 mô hình, mỗi mô hình học mọi ca gian lận và số dòng chưa biết gấp 10 (Mordelet & Vert 2014)
# Bốn đối chứng có giám sát: XGBoost của step7e và ba cấu hình khác. Sup-Shallow (cây nông) cho biết phần
# tăng nào chỉ do mô hình bớt khớp quá mức chứ không phải do PU.
# So cả bảy mô hình trên tám năm chính, rồi xác nhận Supervised, Sup-Shallow, PU-EN trên 2002 và 2009–2014.
#
# Chạy: python multimodal\step7f_pu_learning.py     (2–3 giờ; điểm từng năm lưu ở outputs/v2/pu_scores.npz)
# Output: multimodal/outputs/v2/pu_learning.csv
# =============================================================================
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).parent))
from step7b_matched_fusion import DATA_PATH, FEATURES_28, MM_OUT_DIR, firm_draws  # noqa: E402
from step7e_rolling_text import HOLDOUT, MAIN, POS_WEIGHT, is_new_case, mean_yearly_auc  # noqa: E402

SEEDS = [42, 0, 1]
SUPERVISED = {                                    # số cây, độ sâu, trọng số mỗi ca gian lận
    "Supervised": (500, 6, POS_WEIGHT),
    "Sup-Stage1": (200, 6, 1.0),
    "Sup-Shallow": (300, 3, POS_WEIGHT),
    "Sup-Balanced": (500, 6, 10.0),
}
MODELS = (*SUPERVISED, "PU-EN", "PU-RN", "PU-Bagging")
CONFIRM = ("Supervised", "Sup-Shallow", "PU-EN")
CACHE = MM_OUT_DIR / "pu_scores.npz"


# ---------------------------------------------------------------------------
# 1. MÔ HÌNH
# ---------------------------------------------------------------------------
def xgb_scores(X, label, X_now, trees=500, depth=6, weight=1.0, seeds=SEEDS) -> np.ndarray:
    """Xác suất dự báo, trung bình các seed. label có thể là nhãn mềm trong [0, 1].
    XGBoost chọn mẫu con theo từng luồng, nên phải giữ nguyên n_jobs thì chạy lại mới ra đúng số cũ."""
    return np.mean([
        XGBRegressor(objective="binary:logistic", n_estimators=trees, max_depth=depth, learning_rate=0.05,
                     scale_pos_weight=weight, subsample=0.8, colsample_bytree=0.8, random_state=s, n_jobs=3)
        .fit(X, label).predict(X_now) for s in seeds], axis=0)


def known_labels(full: pd.DataFrame, t: int, regime: str) -> np.ndarray:
    """Nhãn dùng để chấm năm t. delayed: vụ còn kéo dài sau năm t−2 thì chưa ai biết là gian lận."""
    y = full["misstate"].values
    if regime == "standard":
        return y
    last = full[full["misstate"] == 1].groupby("p_aaer")["fyear"].max()
    return np.where(full["p_aaer"].map(last) > t - 2, 0, y)


def soft_labels(s: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Elkan & Noto: P(gian lận | x, chưa có nhãn) = (1−c)/c · g/(1−g), với c = trung bình g của các ca có nhãn."""
    g = np.clip(g, 1e-6, 1 - 1e-6)
    c = np.clip(g[s == 1].mean(), 0.05, 0.99)
    return np.where(s == 1, 1, np.clip((1 - c) / c * g / (1 - g), 0, 1))


def score_year(X, s, firm, X_now, models=MODELS) -> dict[str, np.ndarray]:
    """Điểm của các mô hình cho một năm chấm; s là nhãn đã biết của các dòng được học."""
    out = {name: xgb_scores(X, s, X_now, *config) for name, config in SUPERVISED.items() if name in models}
    g = np.empty(len(s))
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(s, s, firm):
        g[b] = xgb_scores(X[a], s[a], X[b], trees=200, seeds=[42])
    out["PU-EN"] = xgb_scores(X, soft_labels(s, g), X_now)
    if models == CONFIRM:
        return out
    fraud, unknown = np.flatnonzero(s == 1), np.flatnonzero(s == 0)
    keep = np.sort(np.r_[fraud, unknown[g[unknown] <= np.quantile(g[fraud], 0.15)]])
    bags = {seed: np.r_[fraud, np.random.default_rng(seed).choice(unknown, 10 * len(fraud), replace=False)]
            for seed in (100 * s0 + b for s0 in SEEDS for b in range(5))}
    out["PU-RN"] = xgb_scores(X[keep], s[keep], X_now, weight=POS_WEIGHT)
    out["PU-Bagging"] = np.mean([xgb_scores(X[b], s[b], X_now, seeds=[seed]) for seed, b in bags.items()], axis=0)
    return out


def rolling_scores(full: pd.DataFrame, years, regimes=("delayed", "standard")) -> dict[str, np.ndarray]:
    """{'chế độ_năm_mô hình': điểm các dòng của năm đó}. Năm đã có trong pu_scores.npz thì không chạy lại."""
    raw = full[FEATURES_28]
    X = raw.clip(raw.quantile(0.01), raw.quantile(0.99), axis=1).values.astype(np.float32)     # như step1
    year, firm = full["fyear"].values, full["gvkey"].values
    done = dict(np.load(CACHE)) if CACHE.exists() else {}
    todo = [(r, t) for r in regimes for t in years if f"{r}_{t}_PU-EN" not in done]
    past = {t: (year >= 1991) & (year <= t - 2) for t in years}
    jobs = (delayed(score_year)(X[past[t]], known_labels(full, t, r)[past[t]], firm[past[t]], X[year == t],
                                MODELS if t in MAIN["cả 8 năm"] else CONFIRM) for r, t in todo)
    for (r, t), scores in zip(todo, Parallel(2, return_as="generator")(jobs)):
        done |= {f"{r}_{t}_{name}": v for name, v in scores.items()}
        np.savez(CACHE, **done)
        print(f"  {r} {t} xong", flush=True)
    return done


# ---------------------------------------------------------------------------
# 2. CHẤM
# ---------------------------------------------------------------------------
def top_share(y, score, year, years, share=0.01) -> tuple[float, float]:
    """NDCG@1% và Sens@1%: tính trong từng năm rồi lấy trung bình theo số ca gian lận của năm đó."""
    ndcg, sens, frauds = [], [], []
    for t in years:
        now = year == t
        n = int(y[now].sum())
        if n:
            top = y[now][np.argsort(-score[now], kind="stable")][:max(1, int(share * now.sum()))]
            gain = 1 / np.log2(np.arange(2, len(top) + 2))
            ndcg.append(top @ gain / gain[:n].sum())
            sens.append(top.sum() / n)
            frauds.append(n)
    return np.average(ndcg, weights=frauds), np.average(sens, weights=frauds)


def evaluate(y, year, scores: dict[str, np.ndarray], times, periods) -> pd.DataFrame:
    """AUC từng mô hình và mức chênh so với hai đối chứng. times: dòng 0 là mẫu gốc, còn lại là mẫu bootstrap."""
    rows = []
    for period, years in periods.items():
        auc = {name: mean_yearly_auc(y, v, year, years, times) for name, v in scores.items()}
        for name, v in scores.items():
            ndcg, sens = top_share(y, v, year, years)
            row = {"Mô hình": name, "Năm chấm": period, "n_fraud": int(y[np.isin(year, years)].sum()),
                   "AUC": auc[name][0], "NDCG@1%": ndcg, "Sens@1%": sens}
            for ref in ("Supervised", "Sup-Shallow"):
                d = auc[name] - auc[ref]
                lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
                row |= {f"ΔAUC_{ref}": d[0], f"ΔAUC_{ref}_CI_lo": lo, f"ΔAUC_{ref}_CI_hi": hi}
            rows.append(row)
    return pd.DataFrame(rows).round(4)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    full = pd.read_csv(DATA_PATH, usecols=["gvkey", "fyear", "misstate", "p_aaer"] + FEATURES_28)
    full["misstate"] = full["misstate"].fillna(0).astype(int)
    years = sorted(MAIN["cả 8 năm"] + HOLDOUT["cả 7 năm"])
    done = rolling_scores(full, years)

    kept = full["fyear"].isin(years) & is_new_case(full, full)         # chỉ chấm trên vụ mới
    y, year, firm = (full.loc[kept, c].values for c in ("misstate", "fyear", "gvkey"))
    times = np.vstack([np.ones((1, len(y)), np.int16), firm_draws(firm)])
    tables = []
    for regime in ("delayed", "standard"):
        scores = {name: np.full(len(full), np.nan) for name in MODELS}
        for key, v in done.items():
            r, t, name = key.split("_")
            if r == regime:
                scores[name][full["fyear"] == int(t)] = v
        for models, periods in ((MODELS, MAIN), (CONFIRM, {**HOLDOUT, "cả 15 năm": years})):
            table = evaluate(y, year, {name: scores[name][kept] for name in models}, times, periods)
            table.insert(0, "Chế độ", regime)
            tables.append(table)
    res = pd.concat(tables)
    res.to_csv(MM_OUT_DIR / "pu_learning.csv", index=False, encoding="utf-8-sig")
    print(res.to_string(index=False))
    print("  Saved: multimodal/outputs/v2/pu_learning.csv")


if __name__ == "__main__":
    main()
