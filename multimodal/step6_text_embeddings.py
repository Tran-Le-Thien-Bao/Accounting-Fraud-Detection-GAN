# =============================================================================
# STEP 6 (MULTIMODAL) — SINH EMBEDDING VĂN BẢN MD&A BẰNG FINBERT
# Đề tài: Financial Transaction Fraud Detection | IE105 — nhánh Multimodal
#
# Input : multimodal/outputs/fetch_index_v2.csv + multimodal/text_cache_v2/*.txt
#         (do step5_fetch_10k_text.py tạo ra)
# Output: multimodal/outputs/v2/text_embeddings.npy   — ma trận (N, 768)
#         multimodal/outputs/v2/text_embed_index.csv  — gvkey, fyear, misstate,
#                                                        text_available (0/1)
# =============================================================================
from __future__ import annotations   # để 'np.ndarray | None' chạy được trên Python 3.9

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):       # terminal Windows cp1252 không in được tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# 0. CONFIG
# ---------------------------------------------------------------------------
INDEX_PATH = Path(__file__).parent / "outputs" / "fetch_index_v2.csv"
OUT_DIR    = Path(__file__).parent / "outputs" / "v2"
CACHE_DIR  = Path(__file__).parent / "text_cache_v2"

MODEL_NAME     = "yiyanghkust/finbert-tone"   # đổi sang "ProsusAI/finbert" nếu muốn
MAX_TOKENS     = 512                          # giới hạn cứng của BERT
CHUNK_STRIDE   = 400                          # bước trượt giữa các chunk
MAX_CHUNKS     = 8                            # tối đa 8 chunk/văn bản
MAX_TEXT_CHARS = 40000                        # cắt thô trước khi tokenize để tránh tốn CPU cho file quá lớn
BATCH_SIZE     = 16                           # mini-batch chunk để tăng tốc FinBERT
EMBED_DIM      = 768                          # chiều embedding của FinBERT-base
CHECKPOINT_EVERY = 500                        # lưu checkpoint mỗi 500 dòng

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# 1. LOAD MODEL
# ---------------------------------------------------------------------------
def load_tokenizer():
    """Bộ tách từ của FinBERT. transformers 5 không tự nhận ra loại của mô hình này, khi đó gọi thẳng BertTokenizer."""
    from transformers import AutoTokenizer, BertTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        if len(tokenizer) >= 1000:
            return tokenizer
    except ValueError:
        pass
    return BertTokenizer.from_pretrained(MODEL_NAME)


def load_finbert():
    from transformers import AutoModel, BertModel

    print(f"  Đang load {MODEL_NAME} lên {DEVICE} ...")
    tokenizer = load_tokenizer()
    try:
        model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
    except ValueError:
        model = BertModel.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()
    return tokenizer, model


# ---------------------------------------------------------------------------
# 2. EMBED MỘT VĂN BẢN (BATCHED CHUNKS + ATTENTION-MASKED MEAN POOLING)
# ---------------------------------------------------------------------------
@torch.no_grad()
def embed_text(
    text: str,
    tokenizer,
    model,
    batch_size: int = BATCH_SIZE,
) -> tuple[np.ndarray, bool]:
    """
    Chia văn bản thành tối đa MAX_CHUNKS đoạn, encode theo mini-batch và
    mean-pool có che padding qua attention_mask.
    Trả về (vector 768 chiều, True nếu văn bản hợp lệ / False nếu rỗng).
    """
    if not text or not text.strip():
        return np.zeros(EMBED_DIM, dtype=np.float32), False

    ids = tokenizer.encode(text[:MAX_TEXT_CHARS], add_special_tokens=False)
    if len(ids) == 0:
        return np.zeros(EMBED_DIM, dtype=np.float32), False

    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 101
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 102
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    step = max(CHUNK_STRIDE, 128)
    max_body = MAX_TOKENS - 2
    chunks = []
    for start in range(0, len(ids), step):
        chunk_ids = ids[start:start + max_body]
        if not chunk_ids:
            continue
        chunks.append([cls_id] + chunk_ids + [sep_id])
        if len(chunks) >= MAX_CHUNKS:
            break

    if not chunks:
        return np.zeros(EMBED_DIM, dtype=np.float32), False

    chunk_embeds = []
    for b_start in range(0, len(chunks), batch_size):
        batch = chunks[b_start:b_start + batch_size]
        max_len = max(len(c) for c in batch)

        padded = [c + [pad_id] * (max_len - len(c)) for c in batch]
        masks = [[1] * len(c) + [0] * (max_len - len(c)) for c in batch]

        input_ids = torch.tensor(padded, dtype=torch.long, device=DEVICE)
        attn_mask = torch.tensor(masks, dtype=torch.long, device=DEVICE)

        out = model(input_ids=input_ids, attention_mask=attn_mask)
        mask_f = attn_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-9)
        chunk_embeds.append(pooled.cpu().numpy())

    all_chunks = np.vstack(chunk_embeds)
    mean_vec = all_chunks.mean(axis=0).astype(np.float32)
    return mean_vec, True


# ---------------------------------------------------------------------------
# 3. CHECKPOINT HELPERS
# ---------------------------------------------------------------------------
def _save_outputs(
    embeddings: np.ndarray,
    fetch_index: pd.DataFrame,
    text_available: np.ndarray,
    progress_mask: np.ndarray | None = None,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "text_embeddings.npy", embeddings)

    cols = ["gvkey", "fyear", "misstate"]
    out_index = fetch_index[cols].copy()
    out_index["text_available"] = text_available
    if "extract_mode" in fetch_index.columns:
        out_index["extract_mode"] = fetch_index["extract_mode"].fillna("")
    out_index.to_csv(OUT_DIR / "text_embed_index.csv", index=False)

    prog_path = OUT_DIR / ".step6_progress.npy"
    if progress_mask is not None:
        np.save(prog_path, progress_mask)
    elif prog_path.exists():
        prog_path.unlink()


# ---------------------------------------------------------------------------
# 4. MAIN
# ---------------------------------------------------------------------------
def main():
    print("=" * 65)
    print("STEP 6 (MULTIMODAL): FINBERT TEXT EMBEDDINGS")
    print("=" * 65)

    if not INDEX_PATH.exists():
        print(f"[ERROR] Không thấy {INDEX_PATH}. Chạy step5_fetch_10k_text.py trước!")
        return

    fetch_index = pd.read_csv(INDEX_PATH)
    fetch_index = (
        fetch_index.drop_duplicates(subset=["gvkey", "fyear"], keep="first")
        .reset_index(drop=True)
    )
    print(f"  Tổng số dòng (unique) : {len(fetch_index):,}")
    print(f"  Có text (status=ok)   : {(fetch_index['status'] == 'ok').sum():,}")
    print()

    n_rows = len(fetch_index)
    embeddings = np.zeros((n_rows, EMBED_DIM), dtype=np.float32)
    text_available = np.zeros(n_rows, dtype=int)
    processed = np.zeros(n_rows, dtype=bool)

    emb_path = OUT_DIR / "text_embeddings.npy"
    idx_out_path = OUT_DIR / "text_embed_index.csv"
    prog_path = OUT_DIR / ".step6_progress.npy"

    if prog_path.exists() and emb_path.exists() and idx_out_path.exists():
        prev_prog = np.load(prog_path)
        prev_emb = np.load(emb_path)
        prev_idx = pd.read_csv(idx_out_path)
        if (
            len(prev_prog) == n_rows
            and prev_emb.shape == (n_rows, EMBED_DIM)
            and len(prev_idx) == n_rows
            and (prev_idx["gvkey"].values == fetch_index["gvkey"].values).all()
            and (prev_idx["fyear"].values == fetch_index["fyear"].values).all()
        ):
            embeddings = prev_emb
            text_available = prev_idx["text_available"].values.astype(int)
            processed = prev_prog.astype(bool)
            print(f"  [Resume] Khôi phục {processed.sum():,} / {n_rows:,} dòng từ checkpoint.")

    if processed.all() and n_rows > 0:
        print("  Tất cả các dòng đã được xử lý từ checkpoint.")
        _save_outputs(embeddings, fetch_index, text_available, progress_mask=None)
        return

    tokenizer, model = load_finbert()

    print("\n  Đang sinh embedding ...")
    newly_done = 0
    for i, row in enumerate(fetch_index.itertuples(index=False)):
        if processed[i]:
            continue

        if row.status == "ok" and isinstance(row.text_file, str) and row.text_file:
            fpath = CACHE_DIR / row.text_file
            if fpath.exists():
                text = fpath.read_text(encoding="utf-8", errors="ignore")
                vec, ok = embed_text(text, tokenizer, model)
                if ok:
                    embeddings[i] = vec
                    text_available[i] = 1

        processed[i] = True
        newly_done += 1

        if newly_done % CHECKPOINT_EVERY == 0:
            _save_outputs(embeddings, fetch_index, text_available, progress_mask=processed)

        if (i + 1) % 50 == 0 or (i + 1) == n_rows:
            print(
                f"    [{i + 1}/{n_rows}] "
                f"text_available={text_available[:i + 1].sum()}",
                flush=True,
            )

    _save_outputs(embeddings, fetch_index, text_available, progress_mask=None)

    coverage = text_available.mean() * 100 if n_rows > 0 else 0.0
    print()
    print("=" * 65)
    print(f"  Tỷ lệ có text embedding thật: {coverage:.1f}%")
    print("  (Phần còn lại là zero-vector + cờ text_available=0; step7b–7e bỏ các dòng này)")
    print("=" * 65)
    print("  Saved: multimodal/outputs/v2/text_embeddings.npy")
    print("  Saved: multimodal/outputs/v2/text_embed_index.csv")
    print()
    print("Tiếp theo: chạy  python step7b_matched_fusion.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
