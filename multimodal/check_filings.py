# =============================================================================
# KIỂM TRA 10-K ĐÃ TẢI (MULTIMODAL) — ĐÚNG CÔNG TY, ĐÚNG NĂM TÀI CHÍNH?
# Đề tài: Financial Transaction Fraud Detection | IE105 — nhánh Multimodal
#
# Với mỗi 10-K đã trích được MD&A, đếm tỷ lệ số liệu kế toán của bộ dữ liệu xuất hiện
# trong toàn văn hồ sơ, tính riêng cho năm t−1, t và t+1 của cùng công ty:
#   - 10-K của năm t phải chứa số năm t và số năm t−1 (cột so sánh);
#   - không thể chứa số năm t+1. Nếu khớp t+1 hơn t thì đã lấy nhầm báo cáo.
# Khớp t−1 cao mà khớp t thấp thường là bộ dữ liệu ghi số liệu đã điều chỉnh lại sau này
# (restated), khác với số công ty công bố ban đầu. Ví dụ Sunbeam 1997: doanh thu trong
# bộ dữ liệu 1.073 triệu USD, trong 10-K gốc 1.168 triệu USD.
#
# Chạy: python multimodal\check_filings.py        (khoảng 1 phút, 6 tiến trình)
# Input : raw_cache/, outputs/fetch_index_v2.csv
# Output: multimodal/outputs/v2/filing_check.csv
#         (gvkey, fyear, misstate, match_prev, match_this, match_next)
# =============================================================================
from __future__ import annotations

import gzip
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import step5_fetch_10k_text as s5

MIN_FIGURES = 4          # ít hơn 4 số liệu khác 0 thì tỷ lệ khớp không có ý nghĩa
RESTATED_GAP = 0.3       # khớp năm t thấp hơn năm t−1 từng này trở lên -> nghi số liệu đã điều chỉnh


def match_years(job: tuple[str, list[list[float]]]) -> list[float]:
    accession, by_year = job
    with gzip.open(s5.raw_path(accession), "rt", encoding="utf-8") as f:
        raw = f.read()
    # Chỉ giữ các con số (mỗi số một lần) để khỏi phải tách lại cả hồ sơ cho từng năm
    numbers = " ".join(set(re.findall(r"\d[\d,]*(?:\.\d+)?", re.sub(r"<[^>]*>", " ", raw))))
    return [s5.figure_match(numbers, v) if len(v) >= MIN_FIGURES else np.nan for v in by_year]


def main():
    idx = pd.read_csv(s5.INDEX_PATH)
    ok = idx[idx.status == "ok"].reset_index(drop=True)
    figures = s5.load_figures(set(ok.gvkey))
    jobs = [(a, [figures.get((g, y + d), []) for d in (-1, 0, 1)])
            for a, g, y in zip(ok.accession, ok.gvkey, ok.fyear)]
    with ProcessPoolExecutor(6) as pool:
        res = list(pool.map(match_years, jobs, chunksize=16))
    out = pd.concat([ok[["gvkey", "fyear", "misstate"]],
                     pd.DataFrame(res, columns=["match_prev", "match_this", "match_next"]).round(3)], axis=1)
    out.to_csv(s5.OUT_DIR / "v2" / "filing_check.csv", index=False)

    med = out[["match_prev", "match_this", "match_next"]].median()
    print(f"{len(out)} hồ sơ | số liệu của bộ dữ liệu có trong 10-K (trung vị): "
          f"năm t−1 {med.match_prev:.0%}, năm t {med.match_this:.0%}, năm t+1 {med.match_next:.0%}")
    wrong = (out.match_next > out.match_this) & (out.match_next >= s5.MIN_FIGURE_MATCH)
    print(f"Khớp năm t+1 hơn năm t (nghi lấy nhầm năm): {int(wrong.sum())}")
    restated = (out.match_prev - out.match_this) >= RESTATED_GAP
    for name, y in (("gian lận", 1), ("không gian lận", 0)):
        print(f"Nghi số liệu đã điều chỉnh, nhóm {name}: {restated[out.misstate == y].mean():.1%} "
              f"({int(restated[out.misstate == y].sum())}/{int((out.misstate == y).sum())})")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
