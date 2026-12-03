# =============================================================================
# STEP 5 (MULTIMODAL) — TẢI VĂN BẢN MD&A TỪ 10-K TRÊN SEC EDGAR
# Đề tài: Financial Transaction Fraud Detection | IE105 — nhánh Multimodal
#
# Vai trò trong pipeline chung của nhóm:
#   [Step 1-4] (bạn cùng nhóm)  dataset gốc -> CTGAN -> so sánh mô hình tabular
#   [Step 5-7] (nhánh multimodal, file này bắt đầu)
#       Step 5: tải text MD&A (Item 7) từ 10-K khớp với từng dòng dữ liệu
#       Step 6: encode text -> embedding (FinBERT)
#       Step 7: fusion embedding + tabular features -> so sánh với baseline
#
# INPUT CẦN CÓ (đặt cùng cấp với step1-4 của bạn, KHÔNG có sẵn trong repo vì
# bị .gitignore — phải tự tải):
#   - data_FraudDetection_JAR2020.csv
#       -> https://github.com/JarFraud/FraudDetection
#   - identifiers.csv
#       -> cùng repo trên, chứa CIK/CUSIP khớp với gvkey
#
# OUTPUT:
#   multimodal/text_cache/{gvkey}_{fyear}.txt   — text MD&A thô đã tải
#   multimodal/outputs/fetch_index.csv          — log + extract_mode, hỗ trợ resume
# =============================================================================

import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 0. CONFIG — SỬA CÁC GIÁ TRỊ NÀY TRƯỚC KHI CHẠY
# ---------------------------------------------------------------------------
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "Ten Ho <email@example.com>")

PROJECT_ROOT = Path(__file__).parent.parent          # thư mục gốc repo (ngang step1-4)
DATA_PATH    = PROJECT_ROOT / "data_FraudDetection_JAR2020.csv"
IDENT_PATH   = PROJECT_ROOT / "identifiers.csv"

OUT_DIR   = Path(__file__).parent / "outputs"
CACHE_DIR = Path(__file__).parent / "text_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Khớp đúng khoảng năm train/test mà step1_data_processing.py đã dùng
TRAIN_START, TRAIN_END = 1991, 2001
TEST_START, TEST_END   = 2003, 2008

REQUEST_DELAY_SEC = 0.35     # ~3 request/giây, an toàn dưới mức SEC cho phép (10/s)
CHECKPOINT_EVERY  = 50       # lưu fetch_index.csv định kỳ sau mỗi 50 dòng mới
LIMIT_ROWS        = 600      # lấy mẫu đại diện không thiên lệch theo công ty; đặt None để chạy toàn bộ

HEADERS = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}

# Chỉ chấp nhận bản 10-K gốc (loại 10-K/A sửa đổi để tránh look-ahead leakage)
ALLOWED_10K_FORMS = {"10-K", "10-K405", "10-KSB", "10KSB", "10-KT"}
DETERMINISTIC_MISSES = {"skip_no_cik", "no_10k_for_fyear", "cik_not_found_on_edgar"}

_MDA_PRIMARY_RE = re.compile(
    r"item\s*7\.?\s*[-—–:]?\s*management.{0,80}?discussion(.*?)(?=item\s*7a\.?|item\s*8\.?)",
    re.IGNORECASE | re.DOTALL,
)
_MDA_10KSB_RE = re.compile(
    r"item\s*6\.?\s*[-—–:]?\s*management.{0,80}?discussion(.*?)(?=item\s*7\.?|item\s*8\.?)",
    re.IGNORECASE | re.DOTALL,
)


# ---------------------------------------------------------------------------
# 1. LOAD DATASET GỐC + BẢNG IDENTIFIERS (gvkey -> CIK)
# ---------------------------------------------------------------------------
def load_target_rows() -> pd.DataFrame:
    """Đọc dataset gốc, lọc đúng năm train+test, khử trùng lặp theo (gvkey, fyear)."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Không thấy {DATA_PATH.name}. Tải từ "
            "https://github.com/JarFraud/FraudDetection và đặt cùng cấp step1-4."
        )
    df = pd.read_csv(DATA_PATH)
    mask = (
        ((df["fyear"] >= TRAIN_START) & (df["fyear"] <= TRAIN_END))
        | ((df["fyear"] >= TEST_START) & (df["fyear"] <= TEST_END))
    )
    df = df[mask].copy()
    df["fyear"] = df["fyear"].astype(int)
    df["gvkey"] = df["gvkey"].astype(int)
    return (
        df[["gvkey", "fyear", "misstate"]]
        .drop_duplicates(subset=["gvkey", "fyear"])
        .reset_index(drop=True)
    )


def load_gvkey_to_cik() -> dict:
    """
    Đọc identifiers.csv và tự dò tên cột ('gvkey' và cột chứa 'cik').
    Trả về dict {gvkey: cik (int, chưa pad 0)}.
    """
    if not IDENT_PATH.exists():
        raise FileNotFoundError(
            f"Không thấy {IDENT_PATH.name}. File này nằm cùng repo với "
            "data_FraudDetection_JAR2020.csv trên GitHub JarFraud/FraudDetection."
        )
    ident = pd.read_csv(IDENT_PATH)
    cols_lower = {c.lower(): c for c in ident.columns}

    gvkey_col = cols_lower.get("gvkey")
    cik_col = next((cols_lower[c] for c in cols_lower if "cik" in c), None)

    if gvkey_col is None or cik_col is None:
        raise ValueError(
            f"Không tìm thấy cột gvkey/CIK trong identifiers.csv. "
            f"Các cột hiện có: {list(ident.columns)}. "
            "Hãy mở file để kiểm tra tên cột thật và sửa lại script."
        )

    ident = ident[[gvkey_col, cik_col]].dropna()
    ident[gvkey_col] = ident[gvkey_col].astype(int)
    ident[cik_col] = ident[cik_col].astype(int)
    return dict(zip(ident[gvkey_col], ident[cik_col]))


# ---------------------------------------------------------------------------
# 2. SEC HTTP SESSION + TRA CỨU FILING 10-K (CÓ PHÂN TRANG ARCHIVE)
# ---------------------------------------------------------------------------
def validate_user_agent(ua: str) -> None:
    """Kiểm tra User-Agent hợp lệ theo yêu cầu SEC EDGAR trước khi gọi mạng."""
    if not ua or "email@example.com" in ua or "Ten Ho" in ua or "@" not in ua:
        raise ValueError(
            "SEC_USER_AGENT chưa được cấu hình hợp lệ (hiện tại: "
            f"{ua!r}). Hãy sửa thành tên thật và email thật trong "
            "step5_fetch_10k_text.py theo chính sách SEC EDGAR trước khi chạy."
        )


def sec_get(
    session: requests.Session | None,
    url: str,
    timeout: int = 20,
    max_retries: int = 3,
) -> requests.Response | None:
    """Gọi GET tới SEC EDGAR với retry/backoff cho HTTP 429 và 5xx."""
    requester = session if session is not None else requests
    backoffs = [1, 2, 4]
    last_resp = None

    for attempt in range(max_retries):
        try:
            resp = requester.get(url, headers=HEADERS, timeout=timeout)
            time.sleep(REQUEST_DELAY_SEC)
            last_resp = resp
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
                continue
            return resp
        except requests.RequestException:
            if attempt < max_retries - 1:
                time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
                continue
            return None
    return last_resp


def report_date_to_fyear(rdate: str) -> int | None:
    """
    Chuyển reportDate ('YYYY-MM-DD') sang năm tài chính Compustat (fyear):
    nếu tháng kết thúc <= 5 thì fyear = year - 1, ngược lại fyear = year.
    """
    if not isinstance(rdate, str):
        return None
    m = re.match(r"^\s*(\d{4})-(\d{2})", rdate)
    if not m:
        return None
    year, month = int(m.group(1)), int(m.group(2))
    if not (1 <= month <= 12):
        return None
    return year - 1 if month <= 5 else year


def get_submissions(cik: int, session: requests.Session | None = None) -> dict | None:
    url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
    r = sec_get(session, url, timeout=15)
    if r is None or r.status_code != 200:
        return None
    return r.json()


def _search_filings_block(block: dict, fyear: int) -> tuple[str, str] | None:
    """
    Tìm bản 10-K gốc trong một block filings khớp đúng fyear.
    Nếu có nhiều bản khớp, chọn bản có filingDate sớm nhất (ưu tiên form '10-K').
    """
    if not isinstance(block, dict):
        return None
    forms = block.get("form", [])
    dates = block.get("reportDate", [])
    fdates = block.get("filingDate", [])
    accns = block.get("accessionNumber", [])
    docs = block.get("primaryDocument", [])

    n = min(len(forms), len(dates), len(accns))
    candidates = []
    for idx in range(n):
        form_u = str(forms[idx] or "").strip().upper()
        if form_u not in ALLOWED_10K_FORMS:
            continue
        rdate = dates[idx] if idx < len(dates) else ""
        if report_date_to_fyear(rdate) != fyear:
            continue
        accn = str(accns[idx] or "").strip()
        if not accn:
            continue
        raw_doc = str(docs[idx] or "").strip() if idx < len(docs) else ""
        doc = raw_doc if raw_doc else f"{accn}.txt"
        fdate = str(fdates[idx] or "") if idx < len(fdates) else ""
        sort_key = (fdate if fdate else "9999-99-99", 0 if form_u == "10-K" else 1)
        candidates.append((sort_key, accn, doc))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    _, best_accn, best_doc = candidates[0]
    return best_accn, best_doc


def find_10k_accession(
    cik: int,
    submissions: dict,
    fyear: int,
    session: requests.Session | None = None,
    archive_cache: dict | None = None,
) -> tuple[str, str] | None:
    """
    Tra cứu accession 10-K cho đúng fyear: tìm trong filings.recent trước,
    sau đó duyệt các file archive phân trang trong filings.files nếu cần.
    """
    filings = submissions.get("filings", {})
    hit = _search_filings_block(filings.get("recent", {}), fyear)
    if hit is not None:
        return hit

    if archive_cache is None:
        archive_cache = {}

    for meta in filings.get("files", []):
        if not isinstance(meta, dict):
            continue
        name = meta.get("name")
        if not name:
            continue
        from_str = str(meta.get("filingFrom", ""))
        to_str = str(meta.get("filingTo", ""))
        if len(from_str) >= 4 and len(to_str) >= 4 and from_str[:4].isdigit() and to_str[:4].isdigit():
            from_yr = int(from_str[:4])
            to_yr = int(to_str[:4])
            if to_yr < fyear or from_yr > fyear + 2:
                continue

        if name not in archive_cache:
            arch_url = f"https://data.sec.gov/submissions/{name}"
            r = sec_get(session, arch_url, timeout=15)
            archive_cache[name] = r.json() if (r is not None and r.status_code == 200) else None

        arch_data = archive_cache.get(name)
        if arch_data:
            hit = _search_filings_block(arch_data, fyear)
            if hit is not None:
                return hit

    return None


def fetch_filing_text(
    cik: int,
    accession_no: str,
    primary_doc: str,
    session: requests.Session | None = None,
) -> str | None:
    accn_nodash = accession_no.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn_nodash}/{primary_doc}"
    r = sec_get(session, url, timeout=20)
    if r is None or r.status_code != 200:
        return None
    return r.text


# ---------------------------------------------------------------------------
# 3. TRÍCH ĐOẠN MD&A (ITEM 7) TỪ VĂN BẢN 10-K THÔ (TRÁNH MỤC LỤC)
# ---------------------------------------------------------------------------
def extract_mda(raw_html_or_text: str) -> tuple[str, str]:
    """
    Bóc HTML và trích đoạn MD&A dài nhất (>= 1,000 ký tự) giữa Item 7 và
    Item 7A/Item 8 (hoặc Item 6 -> Item 7/8 cho 10-KSB) để tránh khớp nhầm
    dòng ngắn trong Mục lục. Trả về (text, extract_mode).
    """
    try:
        from bs4 import BeautifulSoup
        text = BeautifulSoup(raw_html_or_text, "lxml").get_text(" ", strip=True)
    except ImportError:
        text = re.sub(r"<[^>]+>", " ", raw_html_or_text)

    text = re.sub(r"\s+", " ", text).strip()

    best_match = ""
    for pattern in (_MDA_PRIMARY_RE, _MDA_10KSB_RE):
        candidates = [
            m.group(1).strip()
            for m in pattern.finditer(text)
            if len(m.group(1).strip()) >= 1000
        ]
        if candidates:
            best_match = max(candidates, key=len)
            break

    if best_match:
        return best_match, "mda_matched"

    return text[:20000], "fallback"


# ---------------------------------------------------------------------------
# 4. RESUME & MAIN LOOP
# ---------------------------------------------------------------------------
def _load_existing_index(index_path: Path) -> dict[tuple[int, int], dict]:
    """Đọc fetch_index.csv cũ để resume các dòng đã xử lý chắc chắn."""
    done_map: dict[tuple[int, int], dict] = {}
    if not index_path.exists():
        return done_map

    prev = pd.read_csv(index_path)
    for row in prev.to_dict("records"):
        key = (int(row["gvkey"]), int(row["fyear"]))
        status = str(row.get("status", ""))
        tfile = str(row.get("text_file", "") or "")
        if "extract_mode" not in row or pd.isna(row.get("extract_mode")):
            row["extract_mode"] = ""

        if status == "ok" and tfile:
            fpath = CACHE_DIR / tfile
            if fpath.exists() and fpath.stat().st_size > 0:
                done_map[key] = row
        elif status in DETERMINISTIC_MISSES:
            done_map[key] = row
    return done_map


def _save_index(records_map: dict[tuple[int, int], dict], ordered_keys: list[tuple[int, int]], index_path: Path) -> None:
    ordered_recs = [records_map[k] for k in ordered_keys if k in records_map]
    extra_recs = [v for k, v in records_map.items() if k not in set(ordered_keys)]
    df_out = pd.DataFrame(ordered_recs + extra_recs)
    df_out.to_csv(index_path, index=False)


def main():
    print("=" * 65)
    print("STEP 5 (MULTIMODAL): TẢI TEXT MD&A TỪ SEC EDGAR")
    print("=" * 65)

    validate_user_agent(SEC_USER_AGENT)

    rows = load_target_rows()
    gvkey_to_cik = load_gvkey_to_cik()

    if LIMIT_ROWS:
        # Chọn mẫu ngẫu nhiên theo công ty (gvkey) hậu 1996, hoàn toàn độc lập với misstate
        eligible = rows[(rows["fyear"] >= 1996) & (rows["gvkey"].isin(gvkey_to_cik))].copy()
        rng = np.random.default_rng(42)
        shuffled_gvkeys = rng.permutation(eligible["gvkey"].unique())
        counts = eligible["gvkey"].value_counts().to_dict()
        chosen_gvkeys = []
        acc = 0
        for gk in shuffled_gvkeys:
            chosen_gvkeys.append(gk)
            acc += counts.get(gk, 0)
            if acc >= LIMIT_ROWS:
                break
        rows = (
            eligible[eligible["gvkey"].isin(chosen_gvkeys)]
            .sort_values(["gvkey", "fyear"])
            .head(LIMIT_ROWS)
            .reset_index(drop=True)
        )

    print(f"  Số dòng cần xử lý : {len(rows):,}")
    print(f"  Số gvkey có CIK   : {rows['gvkey'].isin(gvkey_to_cik).sum():,} / {len(rows):,}")
    print()

    index_path = OUT_DIR / "fetch_index.csv"
    done_map = _load_existing_index(index_path)
    if done_map:
        print(f"  [Resume] Tìm thấy {len(done_map):,} dòng đã xử lý từ fetch_index.csv")

    records_map: dict[tuple[int, int], dict] = dict(done_map)
    ordered_keys = [(int(r.gvkey), int(r.fyear)) for r in rows.itertuples(index=False)]

    submissions_cache: dict[int, dict | None] = {}
    archive_cache: dict[str, dict | None] = {}
    newly_processed = 0

    with requests.Session() as session:
        session.headers.update(HEADERS)

        for i, row in enumerate(rows.itertuples(index=False), start=1):
            gvkey, fyear, misstate = int(row.gvkey), int(row.fyear), row.misstate
            key = (gvkey, fyear)

            if key in done_map:
                continue

            out_path = CACHE_DIR / f"{gvkey}_{fyear}.txt"
            cik = gvkey_to_cik.get(gvkey)

            # Nếu file cache đã có sẵn trên đĩa và khác rỗng -> dùng lại ngay
            if out_path.exists() and out_path.stat().st_size > 0:
                cached_text = out_path.read_text(encoding="utf-8", errors="ignore")
                records_map[key] = {
                    "gvkey": gvkey,
                    "fyear": fyear,
                    "misstate": misstate,
                    "cik": cik,
                    "status": "ok",
                    "extract_mode": "cached",
                    "n_chars": len(cached_text),
                    "text_file": out_path.name,
                }
                newly_processed += 1
                if newly_processed % CHECKPOINT_EVERY == 0:
                    _save_index(records_map, ordered_keys, index_path)
                continue

            status = "skip_no_cik"
            extract_mode = ""
            n_chars = 0

            if cik is not None:
                try:
                    if cik not in submissions_cache:
                        submissions_cache[cik] = get_submissions(cik, session=session)
                    submissions = submissions_cache[cik]

                    if submissions is None:
                        status = "cik_not_found_on_edgar"
                    else:
                        hit = find_10k_accession(
                            cik,
                            submissions,
                            fyear,
                            session=session,
                            archive_cache=archive_cache,
                        )
                        if hit is None:
                            status = "no_10k_for_fyear"
                        else:
                            accn, doc = hit
                            raw = fetch_filing_text(cik, accn, doc, session=session)
                            if raw is None:
                                status = "download_failed"
                            else:
                                mda, extract_mode = extract_mda(raw)
                                if mda.strip():
                                    out_path.write_text(mda, encoding="utf-8")
                                    n_chars = len(mda)
                                    status = "ok"
                                else:
                                    status = "empty_extracted_text"
                except Exception as e:  # noqa: BLE001 — log và tiếp tục batch
                    status = f"error:{type(e).__name__}"

            records_map[key] = {
                "gvkey": gvkey,
                "fyear": fyear,
                "misstate": misstate,
                "cik": cik,
                "status": status,
                "extract_mode": extract_mode,
                "n_chars": n_chars,
                "text_file": out_path.name if status == "ok" else "",
            }
            newly_processed += 1

            if newly_processed % CHECKPOINT_EVERY == 0:
                _save_index(records_map, ordered_keys, index_path)

            if i % 25 == 0 or i == len(rows):
                n_ok = sum(
                    1 for k in ordered_keys[:i]
                    if k in records_map and records_map[k]["status"] == "ok"
                )
                print(f"  [{i}/{len(rows)}] ok={n_ok} ({n_ok / i * 100:.1f}%)")

    _save_index(records_map, ordered_keys, index_path)
    log_df = pd.DataFrame([records_map[k] for k in ordered_keys if k in records_map])

    print()
    print("=" * 65)
    print("  TỔNG KẾT TỶ LỆ TẢI THÀNH CÔNG")
    print("=" * 65)
    print(log_df["status"].value_counts().to_string())

    ok_df = log_df[log_df["status"] == "ok"]
    if len(ok_df) > 0:
        print("\n  Chế độ trích xuất (trong nhóm status=ok):")
        print(ok_df["extract_mode"].value_counts().to_string())

    print()
    print("  Tỷ lệ 'ok' theo năm (để đưa vào phần Data Limitations của báo cáo):")
    coverage_by_year = log_df.groupby("fyear")["status"].apply(
        lambda s: (s == "ok").mean() * 100
    ).round(1)
    print(coverage_by_year.to_string())

    print()
    print("  Saved: multimodal/outputs/fetch_index.csv")
    print("  Text cache: multimodal/text_cache/*.txt")
    print()
    print("Tiếp theo: chạy  python step6_text_embeddings.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
