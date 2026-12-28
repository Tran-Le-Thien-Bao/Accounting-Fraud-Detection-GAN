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
# INPUT:
#   - multimodal/outputs/matched_sample.csv       mẫu ghép cặp (build_matched_sample.py)
#       Không có file này -> chạy trên toàn bộ data_FraudDetection_JAR2020.csv
#   - multimodal/outputs/gvkey_cik_crosswalk.csv  bảng gvkey -> CIK theo thời kỳ (gói R farr)
#       Không có file này -> dùng identifiers.csv có thêm cột CIK
#
# OUTPUT:
#   multimodal/raw_cache/{accession}.txt.gz       10-K gốc (kèm EX-13), để trích lại
#                                                 MD&A mà không phải tải lại từ SEC
#   multimodal/text_cache_v2/{gvkey}_{fyear}.txt  đoạn MD&A
#   multimodal/notes_cache_v2/{gvkey}_{fyear}.txt báo cáo tài chính, thuyết minh, báo cáo kiểm toán (step7e)
#   multimodal/outputs/fetch_index_v2.csv         log từng dòng, hỗ trợ resume
#   --holdout: mẫu holdout_sample.csv (2002 và 2009–2014), log ở fetch_index_holdout.csv, cho step7e --holdout
#
# status trong fetch_index_v2.csv:
#   ok                trích được MD&A
#   no_mda            có 10-K nhưng không tìm thấy MD&A (KHÔNG thay bằng phần khác)
#   repeated_mda      công ty nộp nhầm lại nguyên văn MD&A của năm trước
#   no_10k_for_fyear  EDGAR không có 10-K gốc cho năm tài chính này
#   skip_no_cik       không có CIK
#   cik_mismatch      có 10-K nhưng số liệu cho thấy đó là công ty khác
#   download_failed / error:*   lỗi tạm thời, lần chạy sau tự thử lại
#
# Chạy (PowerShell):
#   $env:SEC_USER_AGENT = "Ho Ten email@that.com"     # SEC bắt buộc tên + email thật
#   python multimodal\step5_fetch_10k_text.py --limit 50    # chạy thử
#   python multimodal\step5_fetch_10k_text.py               # toàn bộ mẫu
#   python multimodal\step5_fetch_10k_text.py --holdout     # mẫu holdout
# =============================================================================
from __future__ import annotations   # để 'str | None' chạy được trên Python 3.9

import argparse
import gzip
import hashlib
import html
import os
import re
import sys
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

# Terminal Windows mặc định cp1252, in tiếng Việt ra file log sẽ lỗi
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# 0. CONFIG
# ---------------------------------------------------------------------------
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "Ten Ho <email@example.com>")

PROJECT_ROOT = Path(__file__).resolve().parent.parent   # thư mục gốc repo (ngang step1-4)
DATA_PATH    = PROJECT_ROOT / "data_FraudDetection_JAR2020.csv"
IDENT_PATH   = PROJECT_ROOT / "identifiers.csv"

MM_DIR         = Path(__file__).resolve().parent
OUT_DIR        = MM_DIR / "outputs"
RAW_DIR        = MM_DIR / "raw_cache"
CACHE_DIR      = MM_DIR / "text_cache_v2"
NOTES_DIR      = MM_DIR / "notes_cache_v2"
SAMPLE_PATH    = OUT_DIR / "matched_sample.csv"
CROSSWALK_PATH = OUT_DIR / "gvkey_cik_crosswalk.csv"
INDEX_PATH     = OUT_DIR / "fetch_index_v2.csv"

USE_SAMPLE_FILE = True       # False = bỏ qua matched_sample.csv, chạy toàn bộ dataset

# Khớp đúng khoảng năm train/test mà step1_data_processing.py đã dùng
TRAIN_START, TRAIN_END = 1991, 2001
TEST_START, TEST_END   = 2003, 2008

MAX_REQ_PER_SEC  = 5         # tính chung mọi luồng; SEC cho phép tối đa 10
WORKERS          = 4
MAX_RETRIES      = 3
CHECKPOINT_EVERY = 50        # lưu index sau mỗi 50 công ty
MIN_MDA_CHARS    = 1000      # ngắn hơn là mục lục hoặc câu "xem báo cáo thường niên"
SHORT_MDA_CHARS  = 5000      # ngắn hơn thì thử thêm các vị trí khác trong hồ sơ

# 10-K gốc và biến thể cũ. Không khớp bản sửa đổi '/A' (tránh look-ahead leakage)
ANNUAL_FORM_RE = re.compile(r"10-?K(?:SB|T)?(?:40|405)?", re.IGNORECASE)
MISSES = {"skip_no_cik", "no_10k_for_fyear", "cik_mismatch"}   # kết quả chắc chắn, không thử lại

# Số liệu dùng để nhận ra 10-K của đúng công ty khi bảng gvkey -> CIK không chắc chắn
FIGURE_COLS = ["at", "act", "lct", "lt", "ceq", "sale", "ni", "ib", "che", "rect", "invt", "re", "ap", "dltt", "dp", "txt"]
MIN_FIGURE_MATCH = 0.3
MAX_LINK_GAP_DAYS = 365

INDEX_COLS = ["gvkey", "fyear", "misstate", "cik", "status", "extract_mode", "n_chars",
              "text_file", "accession", "form", "report_date", "filing_date"]


# ---------------------------------------------------------------------------
# 1. DANH SÁCH DÒNG CẦN TẢI + BẢNG gvkey -> CIK
# ---------------------------------------------------------------------------
def load_target_rows(limit: int | None = None) -> pd.DataFrame:
    """Các (gvkey, fyear, misstate) cần tải: mẫu ghép cặp nếu có, không thì cả dataset."""
    if USE_SAMPLE_FILE and SAMPLE_PATH.exists():
        df = pd.read_csv(SAMPLE_PATH)
    elif DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, usecols=["gvkey", "fyear", "misstate"])
        df = df[df["fyear"].between(TRAIN_START, TRAIN_END) | df["fyear"].between(TEST_START, TEST_END)]
    else:
        raise FileNotFoundError(
            f"Không thấy {SAMPLE_PATH.name} lẫn {DATA_PATH.name}. Tải dataset từ "
            "https://github.com/JarFraud/FraudDetection và đặt cùng cấp step1-4."
        )
    df = (df[["gvkey", "fyear", "misstate"]].fillna({"misstate": 0}).astype(int)
          .drop_duplicates(subset=["gvkey", "fyear"]))
    if limit:
        # Ngẫu nhiên nhưng giữ tỷ lệ nhãn × năm, để số liệu chạy thử suy ra được cả tập
        df = (df[df["fyear"] >= 1996].sample(frac=1, random_state=42)
              .sort_values(["misstate", "fyear"], kind="stable"))
        df = df.iloc[np.linspace(0, len(df) - 1, min(limit, len(df))).round().astype(int)]
    return df.reset_index(drop=True)


def load_gvkey_to_cik() -> dict[int, list[tuple[int, float, float]]]:
    """{gvkey: [(cik, ngày đầu, ngày cuối), ...]}, ngày tính bằng số ngày từ 1970-01-01."""
    if CROSSWALK_PATH.exists():
        cw = pd.read_csv(CROSSWALK_PATH)
    elif IDENT_PATH.exists():
        cw = pd.read_csv(IDENT_PATH).rename(columns=str.lower)
        if "cik" not in cw.columns:
            raise ValueError(f"{IDENT_PATH.name} không có cột CIK và cũng không thấy {CROSSWALK_PATH.name}.")
        cw = cw.assign(first_date=-np.inf, last_date=np.inf)
    else:
        raise FileNotFoundError(f"Không thấy {CROSSWALK_PATH.name} lẫn {IDENT_PATH.name}.")
    cw = cw[["gvkey", "cik", "first_date", "last_date"]].dropna().drop_duplicates()
    links: dict[int, list] = {}
    for gvkey, cik, first, last in cw.itertuples(index=False):
        links.setdefault(int(gvkey), []).append((int(cik), float(first), float(last)))
    return links


def link_gap(links: list[tuple[int, float, float]], cik: int, filing_date: str) -> float:
    """Số ngày từ ngày nộp 10-K tới thời kỳ CIK gắn với công ty (0 = nằm trong thời kỳ đó)."""
    filed = (date.fromisoformat(filing_date) - date(1970, 1, 1)).days
    return min(max(first - filed, filed - last, 0) for c, first, last in links if c == cik)


def load_figures(gvkeys) -> dict[tuple[int, int], list[float]]:
    """{(gvkey, fyear): số liệu trong dataset, triệu USD}, dùng để nhận ra 10-K của đúng công ty."""
    if not DATA_PATH.exists():
        return {}
    df = pd.read_csv(DATA_PATH, usecols=["gvkey", "fyear"] + FIGURE_COLS)
    df = df[df["gvkey"].isin(gvkeys)]
    return {(g, y): [abs(v) for v in vals if abs(v) >= 1]
            for g, y, vals in zip(df["gvkey"], df["fyear"], df[FIGURE_COLS].values.tolist())}


def figure_match(raw: str, values: list[float]) -> float:
    """Tỷ lệ số liệu của dataset xuất hiện trong 10-K (10-K ghi theo nghìn, triệu hoặc đô la)."""
    nums = np.array([float(x.replace(",", "")) for x in
                     re.findall(r"\d[\d,]*(?:\.\d+)?", re.sub(r"<[^>]*>", " ", raw)) if len(x) < 20])
    thousands = set(nums.round()) | set((nums[nums >= 1e6] / 1e3).round())
    millions = set(nums.round(3))
    hits = [round(v * 1000) in thousands or round(v, 3) in millions or (v >= 100 and round(v, 1) in millions)
            for v in values]
    return sum(hits) / len(hits) if hits else 0.0


# ---------------------------------------------------------------------------
# 2. GỌI SEC EDGAR + TÌM 10-K ĐÚNG NĂM TÀI CHÍNH
# ---------------------------------------------------------------------------
class SecBlocked(RuntimeError):
    """SEC từ chối phục vụ (User-Agent sai hoặc vượt tốc độ): phải dừng hẳn."""


_local = threading.local()          # mỗi luồng một requests.Session
_pace_lock = threading.Lock()
_next_slot = 0.0


def validate_user_agent(ua: str) -> None:
    """Kiểm tra User-Agent hợp lệ theo yêu cầu SEC EDGAR trước khi gọi mạng."""
    if not ua or "email@example.com" in ua or "Ten Ho" in ua or "@" not in ua:
        raise SystemExit(
            "Chưa khai báo SEC_USER_AGENT. SEC bắt buộc tên và email thật, ví dụ (PowerShell):\n"
            '  $env:SEC_USER_AGENT = "Ho Ten email@that.com"'
        )


def sec_get(url: str, timeout: int = 60) -> requests.Response | None:
    """GET tới SEC, giới hạn tốc độ chung cho mọi luồng.

    Chỉ trả None khi SEC trả lời 404. Lỗi mạng / 5xx thì thử lại rồi ném ngoại lệ, để
    dòng đó được ghi là lỗi tạm thời chứ không bị hiểu nhầm là "không có 10-K".
    """
    global _next_slot
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers.update(
            {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        with _pace_lock:
            now = time.monotonic()
            wait = max(_next_slot - now, 0.0)
            _next_slot = now + wait + 1 / MAX_REQ_PER_SEC
        time.sleep(wait)
        try:
            resp = _local.session.get(url, timeout=timeout)
        except requests.RequestException as e:
            error = e
        else:
            if resp.status_code == 200:
                return resp
            if resp.status_code == 404:
                return None
            if resp.status_code == 429 or (
                resp.status_code == 403 and re.search(r"automated tool|rate threshold", resp.text, re.I)
            ):
                raise SecBlocked(f"SEC từ chối (HTTP {resp.status_code}). Kiểm tra SEC_USER_AGENT, "
                                 "đợi khoảng 10 phút rồi chạy lại, phần đã tải vẫn được giữ.")
            error = requests.HTTPError(f"HTTP {resp.status_code}")
        time.sleep(2 ** attempt)
    raise error


def report_date_to_fyear(rdate: str) -> int | None:
    """Ngày kết thúc năm tài chính ('YYYY-MM-DD') -> fyear theo Compustat.

    Compustat: kết thúc tháng 1–5 thì thuộc fyear của năm trước. Lùi 7 ngày vì công ty dùng
    năm 52–53 tuần có thể kết thúc đầu tháng 6 mà Compustat vẫn tính là tháng 5
    (Herman Miller kết thúc 01/06/2002 -> fyear 2001 trong dataset).
    """
    try:
        d = date.fromisoformat(str(rdate)[:10]) - timedelta(days=7)
    except ValueError:
        return None
    return d.year - 1 if d.month <= 5 else d.year


def _search_filings_block(block: dict, fyear: int) -> list[dict]:
    """Mọi 10-K gốc của đúng fyear trong một khối filings của EDGAR.

    Ngày kết thúc năm tài chính trong hồ sơ có khi bị ghi nhầm:
      - ghi luôn ngày nộp (Audubon West, 22/06/2004): không ai nộp xong trong 20 ngày, nên tính
        fyear theo ngày nộp lùi 90 ngày;
      - nhầm sang năm trước (Carter's nộp 16/03/2005, ghi 01/01/2004): thử cộng thêm một năm.
        Báo cáo nộp trễ hơn một năm trông cũng y như vậy, nên bản này mang guess=True và
        pick_company chỉ nhận khi số liệu của fyear khớp.
    """
    hits = []
    for form, rdate, fdate, accn in zip(
            block["form"], block["reportDate"], block["filingDate"], block["accessionNumber"]):
        if not rdate or not ANNUAL_FORM_RE.fullmatch(form.strip()):
            continue
        ended, filed = date.fromisoformat(rdate), date.fromisoformat(fdate)
        days, next_year = (filed - ended).days, str(ended + timedelta(days=365))
        hit = {"accession": accn, "form": form, "report_date": rdate, "filing_date": fdate, "guess": False}
        if report_date_to_fyear(rdate if days >= 20 else str(filed - timedelta(days=90))) == fyear:
            hits.append(hit)
        elif days > 370 and report_date_to_fyear(next_year) == fyear:
            hits.append({**hit, "report_date": next_year, "guess": True})
    return hits


def find_10k_accession(cik: int, fyear: int, listings: dict) -> dict | None:
    """10-K gốc nộp sớm nhất cho fyear. listings nhớ tạm danh mục hồ sơ của từng CIK."""
    if cik not in listings:
        resp = sec_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
        listings[cik] = resp.json()["filings"] if resp is not None else None
    filings = listings[cik]
    if filings is None:
        return None
    hits = _search_filings_block(filings["recent"], fyear)
    for page in filings["files"]:      # hồ sơ cũ nằm ở các trang lưu trữ
        if page["filingTo"][:4] < str(fyear) or page["filingFrom"][:4] > str(fyear + 2):
            continue
        if page["name"] not in listings:
            resp = sec_get(f"https://data.sec.gov/submissions/{page['name']}")
            listings[page["name"]] = resp.json() if resp is not None else None
        if listings[page["name"]]:
            hits += _search_filings_block(listings[page["name"]], fyear)
    # Bản phải đoán năm và 10-KT (báo cáo năm chuyển tiếp) chỉ dùng khi không có bản khác
    return min(hits, key=lambda h: (h["guess"], "KT" in h["form"].upper(), h["filing_date"]), default=None)


def raw_path(accession: str) -> Path:
    return RAW_DIR / f"{accession}.txt.gz"


def fetch_filing_text(cik: int, accession: str) -> bool:
    """Tải trọn hồ sơ {accession}.txt, lưu phần 10-K và báo cáo thường niên (EX-13) vào raw_cache.

    Không dùng primaryDocument: EDGAR để trống trường này ở hồ sơ trước ~2001, URL ghép ra
    khi đó trỏ vào trang liệt kê thư mục chứ không phải 10-K.
    """
    path = raw_path(accession)
    if path.exists():
        return True
    resp = sec_get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}.txt")
    if resp is None:
        return False
    try:
        raw = resp.content.decode("utf-8")
    except UnicodeDecodeError:
        raw = resp.content.decode("cp1252", errors="replace")
    head, *parts = raw.split("<DOCUMENT>")
    docs = [d for d in parts if re.match(r"\s*<TYPE>\s*(?:10-?K|EX-13)", d, re.I)]
    if not any(re.match(r"\s*<TYPE>\s*EX", d, re.I) for d in docs):
        # Có công ty nộp báo cáo thường niên dưới mã phụ lục khác (EX-99, EX-1)
        docs += [d for d in parts if d not in docs
                 and re.search(r"discussion\s+(?:and|&(?:amp;)?)\s+analysis", d, re.I)]
    if not docs:
        raise ValueError(f"{accession}: không có tài liệu 10-K")
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.write("<DOCUMENT>".join([head, *docs]))
    tmp.replace(path)
    return True


def pick_company(hits: list[dict], values: list[list[float]]) -> dict | None:
    """Chọn 10-K của đúng công ty, đúng năm; None nếu không bản nào khớp số liệu.

    Một gvkey có thể gắn với nhiều CIK (sáp nhập, tách công ty) và bảng CIK có vài liên kết sai
    thời kỳ. Chỉ một CIK có hiệu lực lúc nộp thì tin ngay; còn lại phải đối chiếu số liệu.
    Ưu tiên số liệu của chính năm fyear. Nếu năm đó không bên nào khớp (dataset đôi khi dùng số
    đã điều chỉnh lại) thì xét thêm năm fyear-1. values: [số liệu fyear, số liệu fyear-1].
    """
    sure = [h for h in hits if h["gap"] <= MAX_LINK_GAP_DAYS and not h["guess"]]
    if len(sure) == 1:
        return sure[0]
    for h in sure or hits:
        this = last = 0.0
        if fetch_filing_text(h["cik"], h["accession"]):
            with gzip.open(raw_path(h["accession"]), "rt", encoding="utf-8") as f:
                raw = f.read()
            this, last = (figure_match(raw, v) for v in values)
        h["match"] = this if h["guess"] else max(this, last)
        h["rank"] = (this if this >= MIN_FIGURE_MATCH else 0.0, last, "KT" not in h["form"].upper(), -h["gap"])
    best = max(sure or hits, key=lambda h: h["rank"])
    return best if sure or best["match"] >= MIN_FIGURE_MATCH else None


def fetch_company(gvkey: int, links: list, wanted: list[tuple[int, int]], figures: dict) -> list[dict]:
    """Tìm và tải 10-K cho mọi (fyear, misstate) cần của một công ty."""
    listings: dict = {}
    ciks = list(dict.fromkeys(cik for cik, _, _ in links))
    records = []
    for fyear, misstate in wanted:
        rec = {"gvkey": gvkey, "fyear": fyear, "misstate": misstate, "cik": ciks[0] if ciks else "",
               "status": "no_10k_for_fyear" if ciks else "skip_no_cik"}
        try:
            hits = [{**hit, "cik": cik, "gap": link_gap(links, cik, hit["filing_date"])}
                    for cik in ciks for hit in [find_10k_accession(cik, fyear, listings)] if hit]
            if hits:
                best = pick_company(hits, [figures.get((gvkey, y), []) for y in (fyear, fyear - 1)])
                if not all(h["guess"] for h in hits):
                    rec["status"] = "cik_mismatch"
                if best:
                    ok = fetch_filing_text(best["cik"], best["accession"])
                    rec.update({k: best[k] for k in ("cik", "accession", "form", "report_date", "filing_date")},
                               status="downloaded" if ok else "download_failed")
        except SecBlocked:
            raise
        except Exception as e:  # noqa: BLE001 — ghi lỗi của dòng này rồi làm tiếp
            rec["status"] = f"error:{str(e)[:80] or type(e).__name__}"
        records.append(rec)
    return records


# ---------------------------------------------------------------------------
# 3. TRÍCH ĐOẠN MD&A TỪ 10-K GỐC
# ---------------------------------------------------------------------------
_INLINE_HTML = re.compile(r"<(?:html|body|div|p|br|font)\b", re.I)
_BLOCK_TAG = re.compile(
    r"</?(?:p|div|br|hr|h[1-6]|li|ul|ol|dl|dt|dd|table|tr|td|th|center|blockquote|pre|page|text|title)\b[^<>]*>",
    re.I)
_ANY_TAG = re.compile(r"</?[a-z!?][^<>]*>", re.I)

# Chỉ nhận tiêu đề ở ĐẦU DÒNG và viết hoa chữ đầu: câu dẫn chiếu kiểu 'see "Item 7. Management's…"'
# thường nằm giữa dòng; câu bị ngắt đúng chỗ đó thì _headings() loại nốt.
_LINE = r"(?:^|\n)[^\w\n\"“”'‘’(]{0,12}"        # cho phép ký hiệu trang trí: '/ /', '•', '--'
_ITEM_HEAD = re.compile(
    _LINE + r"(?i:(?:part\s+i{1,3}v?\W+)?i?tems?)[\s.]*\(?(?:\d{1,2}[ABab]?|[IVX]{1,4})\b"
    r"[)\s.:;,\-–—]*(?=[A-Z(]|(?i:and)\s+(?:Item\s*)?7\.?A)")
_MDA_TITLE = re.compile(
    r"(?:and\s+(?:item\s*)?7\.?a[\s.:;,\-–—]*)?(?:[A-Z][^\n]{0,40}\s[\-–—]\s)?"      # 'Item 6 - ABC INC. - Management's…'
    r"management\W{0,3}s?\W{1,3}(?:financial\s+)?(?:discussion|analysis)", re.I)
# Có công ty đặt tên khác cho MD&A
_REVIEW_TITLE = re.compile(
    r"(?:management\W{0,3}s?\s+)?(?:financial|operating|operational)\s+(?:review|discussion|commentary)"
    r"|management\W{0,3}s?\s+review"
    r"|(?:review|discussion|analysis)\s+(?:and\s+analysis\s+)?of\s+(?:the\s+)?(?:consolidated\s+)?"
    r"(?:financial|operations|operating|results)"
    r"|(?:consolidated\s+)?results\s+of\s+operations"
    r"|(?:management\W{0,3}s?\s+)?plan\s+of\s+operations?", re.I)      # Item 6 của 10-KSB
_MDA_HEAD = re.compile(_LINE + r"(?=[A-Z])(?i:(?:item\s*\d{1,2}[\s.:;,\-–—]*)?" + _MDA_TITLE.pattern + ")")
_REVIEW_HEAD = re.compile(_LINE + r"(?=[A-Z])(?i:" + _REVIEW_TITLE.pattern + ")")
# Báo cáo thường niên (EX-13) không đánh số mục: MD&A kết thúc khi sang phần báo cáo tài chính
_FS_HEAD = re.compile(
    _LINE + r"(?=[A-Z])(?i:(?:part\s+i{1,3}v?\W+)?items?\s*\d"
    r"|reports?\s+of\s+(?:independent|management|\w+\s*&)"
    r"|independent\s+(?:public\s+)?(?:auditor|accountant)"
    r"|management\W{0,3}s?\s+(?:report|responsibility|statement\s+of)"
    r"|(?:index\s+to\s+)?(?:(?:consolidated|combined)\s+(?:and\s+)?)*(?:financial\s+statements|balance\s+sheets?)"
    r"|(?:(?:consolidated|combined)\s+(?:and\s+)?)*statements?\s+of\s+(?:consolidated\s+)?"
    r"(?:income|operations|earnings|cash|financial\s+(?:position|condition))"
    r"|notes\s+to\s+(?:the\s+)?(?:consolidated\s+)?financial"
    r"|selected\s+(?:consolidated\s+)?(?:financial|quarterly)"
    r")")
# Báo cáo kiểm toán / thuyết minh nằm ngay sau MD&A mà không có dòng 'Item 8' ngăn cách
_AUDIT_HEAD = re.compile(
    _LINE + r"(?=[A-Z])(?i:reports?\s+of\s+independent\s+(?:certified\s+|registered\s+)?(?:public\s+)?(?:accountant|auditor|accounting)"
    r"|independent\s+(?:public\s+)?(?:auditors?|accountants?)\W{1,3}s?\s*reports?"
    r"|notes\s+to\s+(?:the\s+)?(?:consolidated\s+)?financial\s+statements\W*(?=\n))")
# Item 7 chỉ ghi "xem báo cáo thường niên, trang 18–21": nội dung thật nằm ở EX-13
_BY_REFERENCE = re.compile(
    r"(?:annual\s+report|share\s*holders|stock\s*holders|pages?\s+\d|exhibit\s*\(?13)[^.]{0,250}"
    r"incorporated\s+(?:herein\s+|in\s+this\s+\w+\s+)?by\s+(?:this\s+)?reference", re.I)
# Tên các mục chứa báo cáo tài chính, thuyết minh, báo cáo kiểm toán (Item 8, Item 14/15)
_NOTES_TITLE = re.compile(
    r"(?:index\s+to\s+)?(?:(?:the|audited|combined|consolidated)\s+){0,3}financial\s+statements"
    r"|supplementa|exhibits?", re.I)


def html_to_lines(doc: str) -> str:
    """Bóc thẻ, mỗi khối (đoạn, ô bảng, …) thành một dòng, giữ dòng trống giữa các đoạn. Không cần bs4.

    Thẻ trong dòng bị bỏ mà không chèn dấu cách, để '<font>M</font>ANAGEMENT' vẫn liền một từ.
    """
    if len(_INLINE_HTML.findall(doc)) > 5:       # HTML: xuống dòng trong mã nguồn không có nghĩa
        doc = re.sub(r"<!--.*?-->|<(script|style)\b.*?</\1\s*>", " ", doc, flags=re.S | re.I)
        doc = re.sub(r"\s+", " ", doc)
    doc = html.unescape(_ANY_TAG.sub("", _BLOCK_TAG.sub("\n", doc))).replace("\xa0", " ")
    doc = re.sub(r" ?\n ?", "\n", re.sub(r"[^\S\n]+", " ", doc))
    return re.sub(r"\n{3,}", "\n\n", doc).strip()


# Dòng kết thúc bằng những từ này thì câu còn tiếp ở dòng sau
_OPEN_LINE = re.compile(
    r"(?:[,&(“]|\b(?:the|to|of|in|our|and|or|with|on|for|an?|from|by|see|at|its|their|this|under|consolidated"
    r"|related|accompanying|audited|unaudited|following))$", re.I)


def _headings(rx: re.Pattern, text: str) -> list[re.Match]:
    """Các chỗ rx khớp là tiêu đề thật, bỏ câu văn bị ngắt dòng.

    Không có dòng trống ở trên, và dòng liền trước chưa hết câu ('… in conjunction with the') thì
    đây chỉ là phần còn lại của câu đó ('Consolidated Financial Statements and Notes thereto').
    """
    out = []
    for m in rx.finditer(text):
        prev = text[text.rfind("\n", 0, m.start()) + 1:m.start()]     # rỗng nếu có dòng trống
        if not (_OPEN_LINE.search(prev) or (60 <= len(prev) <= 140 and prev[-1].islower())):
            out.append(m)
    return out


def _longest_section(text: str, marks: list[tuple[int, bool]]) -> str:
    """Đoạn dài nhất từ một tiêu đề MD&A tới tiêu đề mục khác. marks: (vị trí, là MD&A?).

    Tiêu đề MD&A lặp lại khi đoạn đang mở là dòng đầu trang ('… (Continued)'), bỏ qua.
    Dòng trong mục lục cho đoạn rất ngắn nên không bao giờ thắng mục thật.
    """
    best, start = "", None
    for pos, is_mda in sorted(marks) + [(len(text), False)]:
        if is_mda:
            start = pos if start is None else start
        elif start is not None:
            best, start = max(best, text[start:pos].strip(), key=len), None
    return best


def split_documents(raw: str) -> list[tuple[str, str]]:
    """[(loại tài liệu viết hoa, văn bản đã bóc thẻ), ...] của một hồ sơ."""
    return [(re.match(r"\s*<TYPE>\s*(\S+)", d).group(1).upper(), html_to_lines(d))
            for d in raw.split("<DOCUMENT>")[1:]]


def extract_mda(raw: str) -> tuple[str, str]:
    """Trả về (đoạn MD&A, cách trích); ("", "") nếu không tìm thấy.

    item7  mục 'Item 7. Management's Discussion…' (Item 6 với 10-KSB) trong 10-K
    ex13   10-K dẫn chiếu sang báo cáo thường niên đính kèm (EX-13)
    title  trong 10-K nhưng tiêu đề MD&A không kèm số mục
    exhibit  báo cáo thường niên nộp dưới mã phụ lục khác. Xét sau 'title', vì EX-99 cũng có thể
             là bản cáo bạch chứa MD&A của kỳ khác (Ziff-Davis 1999)
    review mang tên khác ('Financial Review', 'Results of Operations', 'Plan of Operation')
    """
    docs = split_documents(raw)
    main = [t for kind, t in docs if not kind.startswith("EX")]
    ex13 = [t for kind, t in docs if kind.startswith("EX-13")]
    other = [t for kind, t in docs if kind.startswith("EX") and not kind.startswith("EX-13")]

    def by_item(text: str) -> str:
        return _longest_section(text, [
            (m.start(), bool(_MDA_TITLE.match(text, m.end()) or _REVIEW_TITLE.match(text, m.end())))
            for m in _headings(_ITEM_HEAD, text)] + [(m.start(), False) for m in _headings(_AUDIT_HEAD, text)])

    def by_title(text: str, head: re.Pattern = _MDA_HEAD) -> str:
        starts = [m.start() for m in _headings(head, text)]
        # 'Selected Financial Data' ngay dưới tiêu đề MD&A là bảng mở đầu của chính MD&A
        ends = [m.start() for m in _headings(_FS_HEAD, text)
                if not ("selected" in m.group().lower() and any(0 < m.start() - p < 300 for p in starts))]
        return _longest_section(text, [(p, True) for p in starts] + [(p, False) for p in ends])

    def by_review(text: str) -> str:
        return by_title(text, _REVIEW_HEAD)

    short = []
    for mode, find, texts in (("item7", by_item, main), ("ex13", by_title, ex13), ("title", by_title, main),
                              ("exhibit", by_title, other), ("review", by_review, ex13 + other),
                              ("review", by_review, main)):
        if short and texts is main and mode == "review":
            break                      # 'Results of Operations' trong 10-K có thể thuộc phần thuyết minh
        mda = max(map(find, texts), key=len, default="")
        if len(mda) >= SHORT_MDA_CHARS:
            return mda, mode
        # Đoạn ngắn: có thể là MD&A của công ty nhỏ, có thể chỉ là câu dẫn sang phần khác,
        # nên chỉ dùng khi các cách còn lại không cho đoạn đầy đủ
        if len(mda) >= MIN_MDA_CHARS and not _BY_REFERENCE.search(mda[:1500]):
            short.append((mda, mode))
    return short[0] if short else ("", "")


def extract_notes(raw: str) -> str:
    """Báo cáo tài chính, thuyết minh và báo cáo kiểm toán: các mục mang tên 'Financial Statements…',
    'Exhibits…' trong 10-K và toàn bộ EX-13. Chỉ dùng để đếm từ (step7e) nên không cần cắt thật khít."""
    parts = []
    for kind, text in split_documents(raw):
        if kind.startswith("EX-13"):
            parts.append(text)
        elif not kind.startswith("EX"):
            heads = _headings(_ITEM_HEAD, text)
            ends = [m.start() for m in heads[1:]] + [len(text)]
            parts += [text[m.start():end] for m, end in zip(heads, ends) if _NOTES_TITLE.match(text, m.end())]
    return "\n".join(parts)


def extract_row(rec: dict) -> dict:
    """Trích MD&A và thuyết minh cho một dòng đã tải, ghi ra cache và trả về rec đã cập nhật."""
    with gzip.open(raw_path(rec["accession"]), "rt", encoding="utf-8") as f:
        raw = f.read()
    mda, mode = extract_mda(raw)
    out = CACHE_DIR / f"{rec['gvkey']}_{rec['fyear']}.txt"
    notes = NOTES_DIR / out.name
    if mda:
        out.write_text(mda, encoding="utf-8")
        notes.write_text(extract_notes(raw), encoding="utf-8")
    else:
        out.unlink(missing_ok=True)
        notes.unlink(missing_ok=True)
    return {**rec, "status": "ok" if mda else "no_mda", "extract_mode": mode, "n_chars": len(mda),
            "text_file": out.name if mda else "", "md5": hashlib.md5(mda.encode("utf-8")).hexdigest()}


# ---------------------------------------------------------------------------
# 4. RESUME & MAIN
# ---------------------------------------------------------------------------
def load_index() -> dict[tuple[int, int], dict]:
    if not INDEX_PATH.exists():
        return {}
    df = pd.read_csv(INDEX_PATH, dtype=str, keep_default_na=False)
    df = df.astype({"gvkey": int, "fyear": int, "misstate": int})
    return {(r["gvkey"], r["fyear"]): r for r in df.to_dict("records")}


def save_index(index: dict[tuple[int, int], dict]) -> None:
    df = pd.DataFrame(list(index.values())).reindex(columns=INDEX_COLS).sort_values(["fyear", "gvkey"])
    tmp = INDEX_PATH.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(INDEX_PATH)


def has_raw(rec: dict | None) -> bool:
    return bool(rec and rec.get("accession") and raw_path(rec["accession"]).exists())


def download(todo: pd.DataFrame, links: dict, index: dict) -> None:
    """Tải song song theo công ty, lưu index định kỳ để dừng giữa chừng vẫn chạy tiếp được."""
    figures = load_figures(set(todo["gvkey"]))
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [
            pool.submit(fetch_company, int(g), links.get(int(g), []),
                        x[["fyear", "misstate"]].values.tolist(), figures)
            for g, x in todo.groupby("gvkey")
        ]
        try:
            for i, fut in enumerate(as_completed(futures), start=1):
                for rec in fut.result():
                    index[rec["gvkey"], rec["fyear"]] = rec
                if i % CHECKPOINT_EVERY == 0 or i == len(futures):
                    save_index(index)
                    print(f"  [{i}/{len(futures)} công ty] đã tải {sum(map(has_raw, index.values())):,} báo cáo",
                          flush=True)
        except BaseException:          # bị SEC chặn hoặc Ctrl+C: giữ phần đã tải
            pool.shutdown(wait=False, cancel_futures=True)
            save_index(index)
            raise


def main() -> None:
    global SAMPLE_PATH, INDEX_PATH
    ap = argparse.ArgumentParser(description="Tải MD&A từ 10-K trên SEC EDGAR")
    ap.add_argument("--limit", type=int, help="chạy thử N dòng, giữ tỷ lệ nhãn × năm của cả tập")
    ap.add_argument("--holdout", action="store_true", help="mẫu holdout 2002 và 2009–2014 thay cho mẫu chính")
    args = ap.parse_args()
    if args.holdout:
        SAMPLE_PATH, INDEX_PATH = OUT_DIR / "holdout_sample.csv", OUT_DIR / "fetch_index_holdout.csv"
    for d in (OUT_DIR, RAW_DIR, CACHE_DIR, NOTES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("STEP 5 (MULTIMODAL): TẢI TEXT MD&A TỪ SEC EDGAR")
    print("=" * 65)
    rows = load_target_rows(args.limit)
    links = load_gvkey_to_cik()
    index = load_index()
    keys = list(zip(rows["gvkey"], rows["fyear"]))
    done = [has_raw(index.get(k)) or index.get(k, {}).get("status") in MISSES for k in keys]
    todo = rows[~np.array(done, dtype=bool)]
    print(f"  Số dòng cần xử lý : {len(rows):,}  (đã có sẵn {len(rows) - len(todo):,})")

    if len(todo):
        validate_user_agent(SEC_USER_AGENT)
        download(todo, links, index)

    # Luôn trích lại từ raw_cache (không dùng mạng), để sửa cách trích thì chỉ cần chạy lại
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        for rec in pool.map(extract_row, [r for r in index.values() if has_raw(r)], chunksize=16):
            index[rec["gvkey"], rec["fyear"]] = rec
    first_year: dict[str, int] = {}
    for rec in sorted((r for r in index.values() if r["status"] == "ok"), key=lambda r: r["fyear"]):
        if first_year.setdefault(rec["md5"], rec["fyear"]) != rec["fyear"]:
            rec["status"] = "repeated_mda"
    save_index(index)

    log = pd.DataFrame([index[k] for k in keys])
    log["ok"] = log["status"].eq("ok")
    print("\n  Kết quả:")
    print(log["status"].value_counts().to_string())
    print("\n  Cách trích MD&A:")
    print(log.loc[log["ok"], "extract_mode"].value_counts().to_string())
    print("\n  Tỷ lệ có MD&A (%) theo năm và nhãn (đưa vào Data Limitations):")
    print((log.pivot_table(index="fyear", columns="misstate", values="ok", margins=True) * 100).round(1).to_string())
    print(f"\n  Lưu: {INDEX_PATH.relative_to(PROJECT_ROOT)} và {CACHE_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
