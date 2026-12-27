# =============================================================================
# STEP 6b (MULTIMODAL) — FINBERT ĐỌC ĐƯỢC BAO NHIÊU PHẦN CỦA MỖI MD&A?
# Đề tài: Financial Transaction Fraud Detection | IE105 — nhánh Multimodal
#
# step6 chỉ đưa vào FinBERT tối đa 8 đoạn 510 token, bước trượt 400, tức 3.310 token
# đầu của văn bản. Script đếm tổng số token của từng MD&A và số token thực sự được đọc,
# để báo cáo nêu đúng mức độ của hạn chế này. Chỉ dùng bộ tách từ, không cần GPU.
#
# Chạy: python multimodal\step6b_text_coverage.py      (khoảng 1 phút)
# Input : outputs/fetch_index_v2.csv, text_cache_v2/*.txt
# Output: multimodal/outputs/v2/finbert_coverage.csv   (gvkey, fyear, n_tokens, n_tokens_read)
# =============================================================================
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

from step6_text_embeddings import (
    CACHE_DIR, CHUNK_STRIDE, INDEX_PATH, MAX_CHUNKS, MAX_TEXT_CHARS, MAX_TOKENS, MODEL_NAME, OUT_DIR,
)

MAX_READ = CHUNK_STRIDE * (MAX_CHUNKS - 1) + (MAX_TOKENS - 2)   # 400*7 + 510 = 3.310 token


def main():
    hf_logging.set_verbosity_error()          # bỏ cảnh báo "dài hơn 512": ở đây chỉ đếm
    idx = pd.read_csv(INDEX_PATH)
    ok = idx[idx.status == "ok"].reset_index(drop=True)
    texts = [(CACHE_DIR / f).read_text(encoding="utf-8") for f in ok.text_file]
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    assert tok.is_fast

    n_all, n_cut = np.zeros(len(ok), int), np.zeros(len(ok), int)
    for start in range(0, len(ok), 128):
        part = texts[start:start + 128]
        n_all[start:start + 128] = [len(x) for x in tok(part, add_special_tokens=False)["input_ids"]]
        cut = [t[:MAX_TEXT_CHARS] for t in part]      # step6 cắt thô theo ký tự trước khi tách từ
        n_cut[start:start + 128] = [len(x) for x in tok(cut, add_special_tokens=False)["input_ids"]]

    out = ok[["gvkey", "fyear"]].assign(n_tokens=n_all, n_tokens_read=np.minimum(n_cut, MAX_READ))
    out.to_csv(OUT_DIR / "finbert_coverage.csv", index=False)
    share = out.n_tokens_read / out.n_tokens
    print(f"{len(out)} văn bản | số token trung vị {out.n_tokens.median():.0f} | "
          f"FinBERT đọc trung vị {share.median():.1%} | đọc trọn {(share >= 1).mean():.1%}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
