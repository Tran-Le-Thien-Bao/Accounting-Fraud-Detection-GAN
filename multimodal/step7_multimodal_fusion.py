# =============================================================================
# STEP 7 (MULTIMODAL) — FUSION: TEXT EMBEDDING + TABULAR FEATURES
# Đề tài: Financial Transaction Fraud Detection | IE105 — nhánh Multimodal
#
# So sánh các kịch bản trên CÙNG một test set (2003–2008, từ step1):
#   A. Baseline tabular-only            (step3, nếu có kết quả)
#   B. GAN-augmented tabular-only       (step3, nếu có kết quả)
#   C. Multimodal early-fusion          (XGBoost trên tabular gốc + text PCA)
#   C2. Multimodal + GAN (Late Fusion)  (kết hợp logit Tabular-GAN & Multimodal)
#   D. Multimodal attention-fusion      (PyTorch GatedFusionNet, mask khi thiếu text)
#
# Input:
#   - outputs/X_test.npy, outputs/y_test.npy, outputs/scaler.pkl  (từ step1)
#   - outputs/train_raw.csv, outputs/train_augmented.csv          (step1, step2)
#   - multimodal/outputs/v2/text_embeddings.npy + text_embed_index.csv (step6)
#   - data_FraudDetection_JAR2020.csv (để lấy gvkey/fyear join với text)
#
# Output:
#   multimodal/outputs/v2/comparison_results_multimodal.csv
#   multimodal/outputs/v2/comparison_text_subset.csv (nếu test có đủ mẫu text)
#   multimodal/outputs/v2/chart9_multimodal_comparison.png
# =============================================================================
from __future__ import annotations   # để 'X | None' chạy được trên Python 3.9

import copy
import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 0. CONFIG
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
TAB_OUT_DIR  = PROJECT_ROOT / "outputs"          # output của step1-4 (repo gốc)
MM_OUT_DIR   = Path(__file__).parent / "outputs" / "v2"  # output của nhánh multimodal
MM_OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = PROJECT_ROOT / "data_FraudDetection_JAR2020.csv"

TRAIN_START, TRAIN_END = 1991, 2001
TEST_START, TEST_END   = 2003, 2008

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

TEXT_PCA_DIM = 50   # giảm chiều embedding 768 -> tối đa 50 chiều
RANDOM_SEED  = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATASET_COLORS = {
    "Baseline (gốc)": "#95a5a6",
    "GAN-augmented": "#e74c3c",
    "Multimodal early-fusion": "#3498db",
    "Multimodal + GAN (Late Fusion)": "#9b59b6",
    "Multimodal attention-fusion": "#2ecc71",
}


def set_seed(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. METRICS (JAR 2020 STANDARD: AUC-ROC, AP, NDCG@1%, SENSITIVITY@1%)
# ---------------------------------------------------------------------------
def ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k_frac: float = 0.01) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        return 0.0
    k = max(1, int(n * k_frac))
    order = np.argsort(-y_score, kind="mergesort")[:k]
    rel_top = y_true[order]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((rel_top * discounts).sum())
    ideal_rel = np.sort(y_true)[::-1][:k]
    idcg = float((ideal_rel * discounts).sum())
    return dcg / idcg if idcg > 0.0 else 0.0


def sensitivity_at_k(y_true: np.ndarray, y_score: np.ndarray, k_frac: float = 0.01) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = float(y_true.sum())
    if n_pos <= 0.0 or len(y_true) == 0:
        return 0.0
    k = max(1, int(len(y_true) * k_frac))
    order = np.argsort(-y_score, kind="mergesort")[:k]
    return float(y_true[order].sum() / n_pos)


def evaluate_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    return {
        "AUC-ROC": round(float(roc_auc_score(y_true, y_score)), 4),
        "Avg Precision": round(float(average_precision_score(y_true, y_score)), 4),
        "NDCG@1%": round(ndcg_at_k(y_true, y_score, 0.01), 4),
        "Sens@1%": round(sensitivity_at_k(y_true, y_score, 0.01), 4),
    }


# ---------------------------------------------------------------------------
# 2. LOAD TABULAR ARTIFACTS TỪ NHÁNH STEP1-4
# ---------------------------------------------------------------------------
def load_tabular_artifacts():
    required = ["X_test.npy", "y_test.npy", "scaler.pkl", "train_raw.csv", "train_augmented.csv"]
    missing = [f for f in required if not (TAB_OUT_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Thiếu {missing} trong outputs/. Hãy chạy "
            "step1_data_processing.py + step2_ctgan.py trước."
        )

    X_test = np.load(TAB_OUT_DIR / "X_test.npy")
    y_test = np.load(TAB_OUT_DIR / "y_test.npy")
    with open(TAB_OUT_DIR / "scaler.pkl", "rb") as f:
        saved = pickle.load(f)
    scaler, medians = saved["scaler"], saved["medians"]

    train_raw = pd.read_csv(TAB_OUT_DIR / "train_raw.csv")
    train_gan = pd.read_csv(TAB_OUT_DIR / "train_augmented.csv")
    return X_test, y_test, scaler, medians, train_raw, train_gan


def scale_df(df: pd.DataFrame, scaler, medians) -> np.ndarray:
    df = df.copy()
    df[FEATURES_14] = df[FEATURES_14].fillna(medians)
    return scaler.transform(df[ALL_FEATURES]).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. GẮN gvkey/fyear VÀO train_raw & JOIN TEXT EMBEDDINGS
# ---------------------------------------------------------------------------
def attach_keys_to_train_raw(train_raw: pd.DataFrame) -> pd.DataFrame:
    full = pd.read_csv(DATA_PATH)
    mask = (full["fyear"] >= TRAIN_START) & (full["fyear"] <= TRAIN_END)
    keyed = full[mask].reset_index(drop=True)[["gvkey", "fyear"]]

    if len(keyed) != len(train_raw):
        raise ValueError(
            f"Số dòng lệch nhau: dataset gốc lọc theo năm train = {len(keyed)}, "
            f"train_raw.csv = {len(train_raw)}. Kiểm tra lại TRAIN_START/TRAIN_END."
        )
    train_raw = train_raw.reset_index(drop=True).copy()
    train_raw["gvkey"] = keyed["gvkey"].values
    train_raw["fyear"] = keyed["fyear"].values
    return train_raw


def load_text_embeddings():
    emb_path = MM_OUT_DIR / "text_embeddings.npy"
    idx_path = MM_OUT_DIR / "text_embed_index.csv"
    if not emb_path.exists() or not idx_path.exists():
        raise FileNotFoundError(
            "Thiếu text_embeddings.npy / text_embed_index.csv. "
            "Chạy step5_fetch_10k_text.py rồi step6_text_embeddings.py trước."
        )
    emb = np.load(emb_path)
    idx = pd.read_csv(idx_path).reset_index(drop=True)
    idx["_row"] = np.arange(len(idx))
    return emb, idx


def join_text_to_tabular(tab_df: pd.DataFrame, emb: np.ndarray, text_idx: pd.DataFrame):
    """
    Join theo (gvkey, fyear) có khử trùng lặp khóa trước khi merge để đảm bảo
    1-1 với tab_df. Dòng thiếu text -> zero vector + text_available=0.
    """
    dedup_idx = text_idx.drop_duplicates(subset=["gvkey", "fyear"], keep="first")
    merged = tab_df[["gvkey", "fyear"]].merge(
        dedup_idx[["gvkey", "fyear", "_row", "text_available"]],
        on=["gvkey", "fyear"],
        how="left",
    )
    assert len(merged) == len(tab_df), "Lỗi kích thước sau khi merge text_idx!"

    out_emb = np.zeros((len(merged), emb.shape[1]), dtype=np.float32)
    has_row = merged["_row"].notna()
    rows = merged.loc[has_row, "_row"].astype(int).values
    out_emb[has_row.values] = emb[rows]

    text_available = merged["text_available"].fillna(0).astype(int).values
    return out_emb, text_available


def fit_transform_text_pca(
    text_tr_raw: np.ndarray,
    avail_tr: np.ndarray,
    text_te_raw: np.ndarray,
    avail_te: np.ndarray,
    n_components: int = TEXT_PCA_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit PCA chỉ trên các dòng train có text thật, sau đó biến đổi cả train/test
    và reset các dòng avail == 0 về 0.0 (tránh lệch hằng số -pca.mean_).
    """
    n_avail_tr = int(avail_tr.sum())
    if n_avail_tr >= 2:
        n_comp = min(n_components, n_avail_tr, text_tr_raw.shape[1])
        pca = PCA(n_components=n_comp, random_state=RANDOM_SEED)
        pca.fit(text_tr_raw[avail_tr == 1])
    elif len(text_tr_raw) >= 2:
        n_comp = min(n_components, len(text_tr_raw), text_tr_raw.shape[1])
        pca = PCA(n_components=n_comp, random_state=RANDOM_SEED)
        pca.fit(text_tr_raw)
    else:
        return (
            np.zeros((len(text_tr_raw), 1), dtype=np.float32),
            np.zeros((len(text_te_raw), 1), dtype=np.float32),
        )

    text_tr_pca = pca.transform(text_tr_raw).astype(np.float32)
    text_te_pca = pca.transform(text_te_raw).astype(np.float32)
    text_tr_pca[avail_tr == 0] = 0.0
    text_te_pca[avail_te == 0] = 0.0
    return text_tr_pca, text_te_pca


# ---------------------------------------------------------------------------
# 4. MÔ HÌNH A/C/C2: EARLY FUSION & LATE FUSION (XGBOOST)
# ---------------------------------------------------------------------------
def train_xgb_classifier(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray):
    from xgboost import XGBClassifier

    spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=spw,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X_tr, y_tr)
    return model, model.predict_proba(X_te)[:, 1]


def get_tabular_gan_proba(
    train_gan: pd.DataFrame,
    scaler,
    medians,
    X_test: np.ndarray,
) -> np.ndarray:
    """
    Lấy xác suất từ nhánh Tabular GAN (XGBoost) ở Step 3 nếu đã có sẵn;
    nếu chưa có file .npy/.pkl thì train lại từ train_augmented.csv.
    """
    proba_path = TAB_OUT_DIR / "proba_xgboost_gan.npy"
    if proba_path.exists():
        arr = np.load(proba_path)
        if len(arr) == len(X_test):
            return arr.astype(np.float64)

    model_path = TAB_OUT_DIR / "model_xgboost_gan.pkl"
    if model_path.exists():
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        return model.predict_proba(X_test)[:, 1].astype(np.float64)

    X_gan_tab = scale_df(train_gan, scaler, medians)
    y_gan = train_gan["misstate"].values.astype(int)
    _, proba = train_xgb_classifier(X_gan_tab, y_gan, X_test)
    return proba.astype(np.float64)


def logit_late_fusion(
    p_tab: np.ndarray,
    p_mm: np.ndarray,
    avail_mask: np.ndarray,
    weight_mm: float = 0.5,
) -> np.ndarray:
    """
    Kết hợp xác suất trong không gian logit cho các mẫu có text (avail == 1);
    giữ nguyên dự đoán tabular thuần cho các mẫu thiếu văn bản (avail == 0).
    """
    eps = 1e-6
    pt = np.clip(np.asarray(p_tab, dtype=np.float64), eps, 1.0 - eps)
    pm = np.clip(np.asarray(p_mm, dtype=np.float64), eps, 1.0 - eps)
    logit_t = np.log(pt / (1.0 - pt))
    logit_m = np.log(pm / (1.0 - pm))
    fused_logit = (1.0 - weight_mm) * logit_t + weight_mm * logit_m
    p_fused = 1.0 / (1.0 + np.exp(-fused_logit))
    return np.where(np.asarray(avail_mask) == 1, p_fused, pt)


# ---------------------------------------------------------------------------
# 5. MÔ HÌNH D: ATTENTION / GATED FUSION (PYTORCH, MINI-BATCH + EARLY STOP)
# ---------------------------------------------------------------------------
class GatedFusionNet(nn.Module):
    """
    Hai nhánh MLP + LayerNorm cho tabular và text, kèm gate 2 chiều có mask:
    khi text_avail == 0, trọng số nhánh text bị ép về 0 để dùng 100% tabular.
    """

    def __init__(self, tab_dim: int, text_dim: int, hidden: int = 64):
        super().__init__()
        self.tab_branch = nn.Sequential(
            nn.Linear(tab_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.text_branch = nn.Sequential(
            nn.Linear(text_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.gate = nn.Sequential(nn.Linear(hidden * 2, 2))
        self.classifier = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x_tab, x_text, text_avail):
        h_tab = self.tab_branch(x_tab)
        h_text = self.text_branch(x_text)
        gate_logits = self.gate(torch.cat([h_tab, h_text], dim=-1))

        missing_mask = text_avail < 0.5
        if missing_mask.any():
            gate_logits = gate_logits.clone()
            gate_logits[missing_mask, 1] = -1e9

        gate_w = torch.softmax(gate_logits, dim=-1)
        fused = gate_w[:, 0:1] * h_tab + gate_w[:, 1:2] * h_text
        logit = self.classifier(fused).squeeze(-1)
        return logit, gate_w


def _resolve_val_split(y_tr: np.ndarray, train_fyears: np.ndarray | None) -> np.ndarray:
    """Ưu tiên tách theo thời gian (fyear >= 2000), fallback sang 20% cuối."""
    n = len(y_tr)
    if train_fyears is not None and len(train_fyears) == n:
        val_mask = np.asarray(train_fyears) >= 2000
        tr_mask = ~val_mask
        if (
            tr_mask.any()
            and val_mask.any()
            and len(np.unique(y_tr[val_mask])) == 2
            and len(np.unique(y_tr[tr_mask])) == 2
        ):
            return val_mask

    val_mask = np.zeros(n, dtype=bool)
    split_idx = max(1, int(n * 0.8))
    if split_idx < n:
        val_mask[split_idx:] = True
        tr_mask = ~val_mask
        if len(np.unique(y_tr[val_mask])) == 2 and len(np.unique(y_tr[tr_mask])) == 2:
            return val_mask
    return np.zeros(n, dtype=bool)


def train_gated_fusion(
    X_tab_tr: np.ndarray,
    X_text_tr: np.ndarray,
    avail_tr: np.ndarray,
    y_tr: np.ndarray,
    X_tab_te: np.ndarray,
    X_text_te: np.ndarray,
    avail_te: np.ndarray,
    train_fyears: np.ndarray | None = None,
    epochs: int = 60,
    batch_size: int = 512,
    lr: float = 1e-3,
    patience: int = 10,
):
    set_seed(RANDOM_SEED)

    val_mask = _resolve_val_split(y_tr, train_fyears)
    has_val = bool(val_mask.any())
    tr_mask = ~val_mask

    model = GatedFusionNet(X_tab_tr.shape[1], X_text_tr.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    y_sub = y_tr[tr_mask]
    pos_weight = torch.tensor(
        [(y_sub == 0).sum() / max((y_sub == 1).sum(), 1)], dtype=torch.float32
    ).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    train_ds = TensorDataset(
        torch.tensor(X_tab_tr[tr_mask], dtype=torch.float32),
        torch.tensor(X_text_tr[tr_mask], dtype=torch.float32),
        torch.tensor(avail_tr[tr_mask], dtype=torch.float32),
        torch.tensor(y_sub, dtype=torch.float32),
    )
    loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)

    if has_val:
        Xv_tab = torch.tensor(X_tab_tr[val_mask], dtype=torch.float32, device=DEVICE)
        Xv_text = torch.tensor(X_text_tr[val_mask], dtype=torch.float32, device=DEVICE)
        Xv_avail = torch.tensor(avail_tr[val_mask], dtype=torch.float32, device=DEVICE)
        yv = y_tr[val_mask]

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_n = 0
        for b_tab, b_text, b_avail, b_y in loader:
            b_tab = b_tab.to(DEVICE)
            b_text = b_text.to(DEVICE)
            b_avail = b_avail.to(DEVICE)
            b_y = b_y.to(DEVICE)

            opt.zero_grad()
            logits, _ = model(b_tab, b_text, b_avail)
            loss = loss_fn(logits, b_y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(b_y)
            total_n += len(b_y)

        avg_loss = total_loss / max(total_n, 1)

        if has_val:
            model.eval()
            with torch.no_grad():
                v_logits, _ = model(Xv_tab, Xv_text, Xv_avail)
                v_probs = torch.sigmoid(v_logits).cpu().numpy()
            val_auc = float(roc_auc_score(yv, v_probs))
            if val_auc > best_auc + 1e-4:
                best_auc = val_auc
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"      epoch {epoch + 1}/{epochs}  loss={avg_loss:.4f}  val_auc={val_auc:.4f}")
            if no_improve >= patience:
                print(f"      Early stopping tại epoch {epoch + 1} (best val_auc={best_auc:.4f})")
                break
        elif (epoch + 1) % 20 == 0:
            print(f"      epoch {epoch + 1}/{epochs}  loss={avg_loss:.4f}")

    if has_val:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        Xe_tab = torch.tensor(X_tab_te, dtype=torch.float32, device=DEVICE)
        Xe_text = torch.tensor(X_text_te, dtype=torch.float32, device=DEVICE)
        Xe_avail = torch.tensor(avail_te, dtype=torch.float32, device=DEVICE)
        logits, gate_w = model(Xe_tab, Xe_text, Xe_avail)
        probs = torch.sigmoid(logits).cpu().numpy()

    gate_np = gate_w.cpu().numpy()
    avg_gate = gate_np.mean(axis=0)
    print(f"      Gate TB (toàn test) — tabular={avg_gate[0]:.3f}, text={avg_gate[1]:.3f}")
    if (avail_te == 1).any():
        avail_gate = gate_np[avail_te == 1].mean(axis=0)
        print(f"      Gate TB (mẫu có 10-K) — tabular={avail_gate[0]:.3f}, text={avail_gate[1]:.3f}")
    return model, probs


# ---------------------------------------------------------------------------
# 6. BIỂU ĐỒ SO SÁNH
# ---------------------------------------------------------------------------
def plot_multimodal_comparison(results_df: pd.DataFrame, out_path: Path) -> None:
    fig_w = max(10, len(results_df) * 1.15)
    fig, ax = plt.subplots(figsize=(fig_w, 5.2))
    labels = results_df["Dataset"] + "\n(" + results_df["Model"] + ")"
    colors = [DATASET_COLORS.get(ds, "#34495e") for ds in results_df["Dataset"]]

    bars = ax.bar(range(len(results_df)), results_df["AUC-ROC"], color=colors, alpha=0.9)
    ax.set_xticks(range(len(results_df)))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("AUC-ROC")
    ax.set_title("So sánh AUC-ROC: Tabular vs GAN-augmented vs Multimodal")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, val in zip(bars, results_df["AUC-ROC"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.006,
            f"{val:.4f}",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. MAIN
# ---------------------------------------------------------------------------
def _load_step3_probas(n_test: int) -> dict[tuple[str, str], np.ndarray]:
    mapping = {
        ("Baseline (gốc)", "RUSBoost"): TAB_OUT_DIR / "proba_rusboost_baseline.npy",
        ("Baseline (gốc)", "XGBoost"): TAB_OUT_DIR / "proba_xgboost_baseline.npy",
        ("Baseline (gốc)", "LightGBM"): TAB_OUT_DIR / "proba_lightgbm_baseline.npy",
        ("GAN-augmented", "RUSBoost"): TAB_OUT_DIR / "proba_rusboost_gan.npy",
        ("GAN-augmented", "XGBoost"): TAB_OUT_DIR / "proba_xgboost_gan.npy",
        ("GAN-augmented", "LightGBM"): TAB_OUT_DIR / "proba_lightgbm_gan.npy",
    }
    loaded = {}
    for key, path in mapping.items():
        if path.exists():
            arr = np.load(path)
            if len(arr) == n_test:
                loaded[key] = arr
    return loaded


def main():
    print("=" * 65)
    print("STEP 7 (MULTIMODAL): FUSION TEXT + TABULAR & SO SÁNH")
    print("=" * 65)
    set_seed(RANDOM_SEED)

    X_test, y_test, scaler, medians, train_raw, train_gan = load_tabular_artifacts()
    train_raw_keyed = attach_keys_to_train_raw(train_raw)

    emb, text_idx = load_text_embeddings()
    text_tr_raw, avail_tr = join_text_to_tabular(train_raw_keyed, emb, text_idx)

    full = pd.read_csv(DATA_PATH)
    test_mask = (full["fyear"] >= TEST_START) & (full["fyear"] <= TEST_END)
    test_keyed = full[test_mask].reset_index(drop=True)
    if len(test_keyed) != len(X_test):
        raise ValueError(
            "Số dòng test lệch giữa dataset gốc và X_test.npy — kiểm tra lại "
            "TEST_START/TEST_END có khớp với step1_data_processing.py không."
        )
    text_te_raw, avail_te = join_text_to_tabular(
        test_keyed[["gvkey", "fyear"]], emb, text_idx
    )

    print(
        f"\n  Text coverage — train: {avail_tr.mean() * 100:.1f}%  "
        f"| test: {avail_te.mean() * 100:.1f}%"
    )

    print(f"\n  PCA nén embedding {emb.shape[1]} -> tối đa {TEXT_PCA_DIM} chiều ...")
    text_tr_pca, text_te_pca = fit_transform_text_pca(
        text_tr_raw, avail_tr, text_te_raw, avail_te, TEXT_PCA_DIM
    )

    # Vector cho XGBoost Early Fusion (PCA + cờ text_available)
    text_tr_xgb = np.hstack([text_tr_pca, avail_tr.reshape(-1, 1).astype(np.float32)])
    text_te_xgb = np.hstack([text_te_pca, avail_te.reshape(-1, 1).astype(np.float32)])

    # Chuẩn hóa nhánh text cho PyTorch GatedFusionNet (chỉ fit trên avail_tr == 1)
    text_tr_nn = text_tr_pca.copy()
    text_te_nn = text_te_pca.copy()
    if avail_tr.sum() >= 2:
        text_scaler = StandardScaler()
        text_scaler.fit(text_tr_pca[avail_tr == 1])
        text_tr_nn = text_scaler.transform(text_tr_pca).astype(np.float32)
        text_te_nn = text_scaler.transform(text_te_pca).astype(np.float32)
        text_tr_nn[avail_tr == 0] = 0.0
        text_te_nn[avail_te == 0] = 0.0

    X_tab_tr = scale_df(train_raw_keyed, scaler, medians)
    y_tr = train_raw_keyed["misstate"].values.astype(int)
    train_fyears = train_raw_keyed["fyear"].values.astype(int)

    results = []
    proba_store: dict[tuple[str, str], np.ndarray] = {}

    # ---- A/B từ step3 (kèm bổ sung NDCG@1% và Sens@1% nếu có proba .npy) ----
    step3_probas = _load_step3_probas(len(y_test))
    ab_path = TAB_OUT_DIR / "comparison_results.csv"
    if ab_path.exists():
        ab_df = pd.read_csv(ab_path)
        print("\n  Đã đọc kết quả Baseline / GAN-augmented từ nhánh step3.")
        for rec in ab_df.to_dict("records"):
            key = (rec["Dataset"], rec["Model"])
            if key in step3_probas:
                p = step3_probas[key]
                rec.update(evaluate_metrics(y_test, p))
                proba_store[key] = p
            results.append(rec)
    elif step3_probas:
        for key, p in step3_probas.items():
            metrics = evaluate_metrics(y_test, p)
            results.append({"Dataset": key[0], "Model": key[1], **metrics})
            proba_store[key] = p

    # ---- C. Multimodal early-fusion: tabular gốc + text (concat) ----
    print("\n  [C] Multimodal early-fusion (XGBoost, tabular gốc + text) ...")
    X_mm_tr = np.hstack([X_tab_tr, text_tr_xgb])
    X_mm_te = np.hstack([X_test, text_te_xgb])
    _, proba_c = train_xgb_classifier(X_mm_tr, y_tr, X_mm_te)
    metrics_c = evaluate_metrics(y_test, proba_c)
    print(
        f"      AUC-ROC={metrics_c['AUC-ROC']:.4f}  AP={metrics_c['Avg Precision']:.4f}  "
        f"NDCG@1%={metrics_c['NDCG@1%']:.4f}  Sens@1%={metrics_c['Sens@1%']:.4f}"
    )
    results.append({"Dataset": "Multimodal early-fusion", "Model": "XGBoost", **metrics_c})
    proba_store[("Multimodal early-fusion", "XGBoost")] = proba_c

    # ---- C2. Multimodal + GAN (Logit Late Fusion — tránh lệch shuffle & shortcut) ----
    if len(train_gan) > 0:
        print("\n  [C2] Multimodal + GAN (Logit Late Fusion: Tabular-GAN + Multimodal) ...")
        print(
            "      [Note] Dùng Late Fusion trong không gian logit để kết hợp nhánh GAN\n"
            "             và nhánh text, tránh sai lệch thứ tự shuffle của step2 và\n"
            "             tránh bẫy shortcut text_available=0 cho dữ liệu tổng hợp."
        )
        proba_tab_gan = get_tabular_gan_proba(train_gan, scaler, medians, X_test)
        proba_c2 = logit_late_fusion(proba_tab_gan, proba_c, avail_te, weight_mm=0.5)
        metrics_c2 = evaluate_metrics(y_test, proba_c2)
        print(
            f"      AUC-ROC={metrics_c2['AUC-ROC']:.4f}  AP={metrics_c2['Avg Precision']:.4f}  "
            f"NDCG@1%={metrics_c2['NDCG@1%']:.4f}  Sens@1%={metrics_c2['Sens@1%']:.4f}"
        )
        results.append({
            "Dataset": "Multimodal + GAN (Late Fusion)",
            "Model": "XGBoost",
            **metrics_c2,
        })
        proba_store[("Multimodal + GAN (Late Fusion)", "XGBoost")] = proba_c2

    # ---- D. Attention/gated fusion (PyTorch) ----
    print("\n  [D] Multimodal attention-fusion (GatedFusionNet, PyTorch) ...")
    _, proba_d = train_gated_fusion(
        X_tab_tr,
        text_tr_nn,
        avail_tr,
        y_tr,
        X_test,
        text_te_nn,
        avail_te,
        train_fyears=train_fyears,
    )
    metrics_d = evaluate_metrics(y_test, proba_d)
    print(
        f"      AUC-ROC={metrics_d['AUC-ROC']:.4f}  AP={metrics_d['Avg Precision']:.4f}  "
        f"NDCG@1%={metrics_d['NDCG@1%']:.4f}  Sens@1%={metrics_d['Sens@1%']:.4f}"
    )
    results.append({"Dataset": "Multimodal attention-fusion", "Model": "GatedFusionNet", **metrics_d})
    proba_store[("Multimodal attention-fusion", "GatedFusionNet")] = proba_d

    # ---------------------------------------------------------------------
    # 8. BẢNG KẾT QUẢ (TOÀN TEST & TẬP CON CÓ 10-K) + BIỂU ĐỒ
    # ---------------------------------------------------------------------
    results_df = pd.DataFrame(results)
    results_df.to_csv(MM_OUT_DIR / "comparison_results_multimodal.csv", index=False)

    print()
    print("=" * 65)
    print("  KẾT QUẢ SO SÁNH TOÀN BỘ TEST SET")
    print("=" * 65)
    print(results_df.to_string(index=False))

    has_text_te = avail_te == 1
    if has_text_te.any() and len(np.unique(y_test[has_text_te])) == 2:
        sub_rows = []
        y_sub = y_test[has_text_te]
        for (ds, mdl), p in proba_store.items():
            sub_rows.append({"Dataset": ds, "Model": mdl, **evaluate_metrics(y_sub, p[has_text_te])})
        sub_df = pd.DataFrame(sub_rows)
        sub_df.to_csv(MM_OUT_DIR / "comparison_text_subset.csv", index=False)
        print()
        print("=" * 65)
        print(f"  ĐÁNH GIÁ TRÊN TẬP CON CÓ 10-K MD&A ({has_text_te.sum():,} mẫu)")
        print("=" * 65)
        print(sub_df.to_string(index=False))

    plot_multimodal_comparison(results_df, MM_OUT_DIR / "chart9_multimodal_comparison.png")

    print()
    print("  Saved: multimodal/outputs/comparison_results_multimodal.csv")
    print("  Saved: multimodal/outputs/chart9_multimodal_comparison.png")
    print()
    print("=" * 65)
    print("STEP 7 HOÀN THÀNH ✓")
    print("=" * 65)


if __name__ == "__main__":
    main()
