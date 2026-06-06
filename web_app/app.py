# -*- coding: utf-8 -*-
"""
Fraud Detection Web Application — Backend API (v2)
Based on: Bao et al. (2020) JAR
Model: XGBoost GAN-augmented (AUC=0.7455) + SHAP explainability
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR  = Path(__file__).parent.parent
OUTPUTS_DIR  = PROJECT_DIR / "outputs"
STATIC_DIR   = Path(__file__).parent / "static"

# Model GAN-augmented (ưu tiên XGBoost, fallback LightGBM, rồi mới RUSBoost)
MODEL_FILES = [
    OUTPUTS_DIR / "model_xgboost_gan.pkl",
    OUTPUTS_DIR / "model_lightgbm_gan.pkl",
    OUTPUTS_DIR / "model_rusboost_gan.pkl",
    Path(__file__).parent / "model.pkl",          # legacy fallback
]
SCALER_PATH   = OUTPUTS_DIR / "scaler.pkl"
EXPLAINER_PATH = OUTPUTS_DIR / "shap_explainer.pkl"

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------
FEATURES_28 = [
    "act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt",
    "dp", "ib", "invt", "ivao", "ivst", "lct", "lt", "ni", "ppegt", "pstk",
    "re", "rect", "sale", "sstk", "txp", "txt", "xint", "prcc_f",
]
FEATURES_14 = [
    "dch_wc", "ch_rsst", "dch_rec", "dch_inv", "soft_assets", "ch_cs",
    "ch_cm", "ch_roa", "issue", "bm", "dpi", "reoa", "EBIT", "ch_fcf",
]
ALL_FEATURES = FEATURES_28 + FEATURES_14   # 42 features total

FEATURE_LABELS = {
    # 28 raw
    "act":    "Tài sản lưu động (Current Assets)",
    "ap":     "Phải trả người bán (Accounts Payable)",
    "at":     "Tổng tài sản (Total Assets)",
    "ceq":    "Vốn chủ sở hữu phổ thông (Common Equity)",
    "che":    "Tiền & đầu tư ngắn hạn (Cash & ST Investments)",
    "cogs":   "Giá vốn hàng bán (Cost of Goods Sold)",
    "csho":   "Số cổ phiếu lưu hành / nghìn (Shares Outstanding)",
    "dlc":    "Vay ngắn hạn (Debt in Current Liabilities)",
    "dltis":  "Phát hành nợ dài hạn (LT Debt Issuance)",
    "dltt":   "Nợ vay dài hạn (Long-Term Debt)",
    "dp":     "Khấu hao & phân bổ (Depreciation & Amortization)",
    "ib":     "LN trước khoản bất thường (Income Before Extraord.)",
    "invt":   "Hàng tồn kho (Inventories)",
    "ivao":   "Đầu tư dài hạn khác (Other LT Investments)",
    "ivst":   "Đầu tư ngắn hạn (Short-Term Investments)",
    "lct":    "Tổng nợ ngắn hạn (Current Liabilities)",
    "lt":     "Tổng nợ phải trả (Total Liabilities)",
    "ni":     "Lợi nhuận ròng (Net Income)",
    "ppegt":  "Tài sản cố định gộp (Gross PP&E)",
    "pstk":   "Cổ phiếu ưu đãi (Preferred Stock)",
    "re":     "Lợi nhuận giữ lại (Retained Earnings)",
    "rect":   "Phải thu khách hàng (Receivables)",
    "sale":   "Doanh thu thuần (Net Sales)",
    "sstk":   "Phát hành cổ phiếu (Stock Issuance)",
    "txp":    "Thuế TNDN phải trả (Income Taxes Payable)",
    "txt":    "Tổng thuế thu nhập (Income Taxes Total)",
    "xint":   "Chi phí lãi vay (Interest Expense)",
    "prcc_f": "Giá cổ phiếu cuối năm (Fiscal Year Close Price)",
    # 14 ratios
    "dch_wc":      "Thay đổi vốn lưu động (ΔWorking Capital)",
    "ch_rsst":     "Chỉ số RSST accruals",
    "dch_rec":     "Thay đổi khoản phải thu (ΔReceivables)",
    "dch_inv":     "Thay đổi hàng tồn kho (ΔInventory)",
    "soft_assets": "Tỷ lệ tài sản mềm (Soft Assets Ratio)",
    "ch_cs":       "Thay đổi doanh thu tiền mặt (ΔCash Sales)",
    "ch_cm":       "Thay đổi biên lợi nhuận (ΔContrib. Margin)",
    "ch_roa":      "Thay đổi ROA (ΔROA)",
    "issue":       "Phát hành CK mới (New Equity/Debt Issue)",
    "bm":          "Tỷ lệ giá trị sổ sách / thị trường (B/M)",
    "dpi":         "Tỷ lệ khấu hao (Depreciation Index)",
    "reoa":        "Lợi nhuận giữ lại / tổng TS (RE/OA)",
    "EBIT":        "Lợi nhuận trước lãi & thuế (EBIT)",
    "ch_fcf":      "Thay đổi dòng tiền tự do (ΔFree Cash Flow)",
}

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
_model      = None
_model_name = "unknown"
_scaler     = None
_medians    = None
_explainer  = None
_shap_available = False


def _load_assets():
    global _model, _model_name, _scaler, _medians, _explainer, _shap_available

    # ── Load model ────────────────────────────────────────────────
    for path in MODEL_FILES:
        if path.exists():
            print(f"[INFO] Loading model: {path.name}")
            with open(path, "rb") as f:
                obj = pickle.load(f)
            # Support both dict-wrapped (legacy) and raw model
            if isinstance(obj, dict) and "model" in obj:
                _model = obj["model"]
            else:
                _model = obj
            _model_name = path.stem
            print(f"[INFO] Model loaded: {type(_model).__name__} ({_model_name})")
            break

    if _model is None:
        print("[WARN] No model found. Predict endpoint will be unavailable.")
        return

    # ── Load scaler ───────────────────────────────────────────────
    if SCALER_PATH.exists():
        with open(SCALER_PATH, "rb") as f:
            saved = pickle.load(f)
        if isinstance(saved, dict):
            _scaler  = saved.get("scaler")
            _medians = saved.get("medians")
        else:
            _scaler = saved
        print("[INFO] Scaler loaded from outputs/scaler.pkl")
    else:
        print("[WARN] scaler.pkl not found — inputs will NOT be scaled (accuracy may be lower).")

    # ── Load SHAP explainer ───────────────────────────────────────
    try:
        import shap
        if EXPLAINER_PATH.exists():
            with open(EXPLAINER_PATH, "rb") as f:
                _explainer = pickle.load(f)
            _shap_available = True
            print("[INFO] SHAP explainer loaded from outputs/shap_explainer.pkl")
        else:
            print("[INFO] shap_explainer.pkl not found — will compute on-the-fly.")
            _explainer = shap.TreeExplainer(_model)
            _shap_available = True
    except ImportError:
        print("[INFO] shap not installed — SHAP explanations disabled. Run: pip install shap")
    except Exception as e:
        print(f"[WARN] Could not init SHAP explainer: {e}")


_load_assets()


# ---------------------------------------------------------------------------
# Preprocessing helper
# ---------------------------------------------------------------------------
def _preprocess_input(raw28: dict) -> np.ndarray:
    """
    Given a dict of 28 raw features, fill 14 ratio features with medians
    (from scaler.pkl), then apply RobustScaler.
    Returns shape (1, 42) numpy array.
    """
    row = {}
    for f in FEATURES_28:
        row[f] = raw28.get(f, 0.0)

    # Fill 14 ratios with median (they have null in dataset → trained with median fill)
    for f in FEATURES_14:
        if _medians is not None and f in _medians.index:
            row[f] = float(_medians[f])
        else:
            row[f] = 0.0

    X = np.array([[row[f] for f in ALL_FEATURES]], dtype=np.float64)

    if _scaler is not None:
        X = _scaler.transform(X)

    return X.astype(np.float32)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="Fraud Detection API v2", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class FinancialInput(BaseModel):
    company_name: str = "Công ty Ẩn danh"
    fiscal_year: int = 2023
    # 28 raw accounting variables (user fills these)
    act: float = 0.0
    ap: float = 0.0
    at: float = 0.0
    ceq: float = 0.0
    che: float = 0.0
    cogs: float = 0.0
    csho: float = 0.0
    dlc: float = 0.0
    dltis: float = 0.0
    dltt: float = 0.0
    dp: float = 0.0
    ib: float = 0.0
    invt: float = 0.0
    ivao: float = 0.0
    ivst: float = 0.0
    lct: float = 0.0
    lt: float = 0.0
    ni: float = 0.0
    ppegt: float = 0.0
    pstk: float = 0.0
    re: float = 0.0
    rect: float = 0.0
    sale: float = 0.0
    sstk: float = 0.0
    txp: float = 0.0
    txt: float = 0.0
    xint: float = 0.0
    prcc_f: float = 0.0


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model_name": _model_name,
        "scaler_loaded": _scaler is not None,
        "shap_available": _shap_available,
    }


@app.post("/api/predict")
async def predict(data: FinancialInput):
    if _model is None:
        return JSONResponse(status_code=503, content={"error": "Model not ready"})

    raw28 = {f: getattr(data, f) for f in FEATURES_28}
    X = _preprocess_input(raw28)

    # Predict
    proba  = _model.predict_proba(X)[0]
    classes = list(_model.classes_)
    fraud_idx  = classes.index(1) if 1 in classes else -1
    fraud_prob = float(proba[fraud_idx]) if fraud_idx >= 0 else float(proba[-1])
    prediction = int(_model.predict(X)[0])

    # Risk level
    if fraud_prob >= 0.65:
        risk_level, risk_color, risk_cls = "RẤT CAO", "#ef4444", "critical"
    elif fraud_prob >= 0.50:
        risk_level, risk_color, risk_cls = "CAO", "#f97316", "high"
    elif fraud_prob >= 0.35:
        risk_level, risk_color, risk_cls = "TRUNG BÌNH", "#eab308", "medium"
    else:
        risk_level, risk_color, risk_cls = "THẤP", "#22c55e", "low"

    # SHAP values (per-sample, per-feature) for the chart
    shap_rows = []
    if _shap_available and _explainer is not None:
        try:
            import pandas as _pd
            X_df = _pd.DataFrame(X, columns=ALL_FEATURES)
            sv = _explainer.shap_values(X_df)
            if isinstance(sv, list):
                sv = sv[1]  # class=1 (fraud) for RF
            sv_flat = sv[0].tolist()  # shape (42,) → list
            for i, feat in enumerate(ALL_FEATURES):
                shap_rows.append({
                    "name":  feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "shap":  round(float(sv_flat[i]), 6),
                    "value": round(float(X[0][i]), 6),
                })
            # Sort by |SHAP| descending
            shap_rows.sort(key=lambda r: abs(r["shap"]), reverse=True)
        except Exception as e:
            print(f"[WARN] SHAP computation failed: {e}")

    # Fallback: global feature importance from model (for top_features backward compat)
    if hasattr(_model, "feature_importances_"):
        fi = _model.feature_importances_
    else:
        fi = [0.0] * len(ALL_FEATURES)

    feat_rows = []
    for i, fname in enumerate(ALL_FEATURES):
        feat_rows.append({
            "name":       fname,
            "label":      FEATURE_LABELS.get(fname, fname),
            "importance": float(fi[i]) if i < len(fi) else 0.0,
            "value":      float(X[0][i]),
        })
    feat_rows.sort(key=lambda r: r["importance"], reverse=True)

    return {
        "company_name":         data.company_name,
        "fiscal_year":          data.fiscal_year,
        "fraud_probability":    fraud_prob,
        "fraud_probability_pct": round(fraud_prob * 100, 2),
        "prediction":           prediction,
        "risk_level":           risk_level,
        "risk_color":           risk_color,
        "risk_cls":             risk_cls,
        "model_name":           _model_name,
        "top_features":         feat_rows[:10],
        "shap_values":          shap_rows[:15],   # top 15 by |SHAP|, empty if SHAP unavailable
    }


@app.post("/api/explain")
async def explain(data: FinancialInput):
    """
    Trả về SHAP values chi tiết cho 1 mẫu đầu vào.
    Frontend có thể gọi endpoint này riêng để hiển thị SHAP chart.
    """
    if _model is None:
        return JSONResponse(status_code=503, content={"error": "Model not ready"})
    if not _shap_available or _explainer is None:
        return JSONResponse(status_code=503, content={
            "error": "SHAP not available. Run step4_shap.py first, then restart app."
        })

    raw28 = {f: getattr(data, f) for f in FEATURES_28}
    X     = _preprocess_input(raw28)

    try:
        import pandas as _pd2
        X_df = _pd2.DataFrame(X, columns=ALL_FEATURES)
        sv   = _explainer.shap_values(X_df)
        if isinstance(sv, list):
            sv = sv[1]
        sv_flat = sv[0].tolist()

        base_val = _explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)):
            base_val = float(base_val[-1])
        else:
            base_val = float(base_val)

        features = []
        for i, feat in enumerate(ALL_FEATURES):
            features.append({
                "name":  feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "shap":  round(float(sv_flat[i]), 6),
                "value": round(float(X[0][i]), 6),
            })
        features.sort(key=lambda r: abs(r["shap"]), reverse=True)

        return {
            "base_value": round(base_val, 6),
            "features":   features,
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# ---------------------------------------------------------------------------
# Serve frontend
# ---------------------------------------------------------------------------
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="frontend")
