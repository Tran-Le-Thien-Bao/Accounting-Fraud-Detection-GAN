# =============================================================================
# CHECK CIK COVERAGE — go/no-go cho hướng Multimodal (#5)
#
# Mục đích: đo xem bảng crosswalk gvkey->CIK (gói R `farr`, 78.339 dòng) phủ
# được bao nhiêu % trong số gvkey của dataset Bao et al., TÁCH RIÊNG fraud vs
# non-fraud. Đây là con số quyết định hướng #5 có đáng làm không.
#
# QUAN TRỌNG: chạy file này trên MÁY CỦA BẠN (có mạng ra CRAN), không chạy
# trong môi trường bị chặn mạng. Sandbox của Claude chỉ ra được PyPI nên không
# tự tải crosswalk được — vì vậy mới có script này để bạn tự chạy.
#
# Cách lấy bảng gvkey_ciks (chọn 1 trong 2):
#   (A) Không có R (chỉ Python) — script tự tải tarball CRAN & đọc .rda bằng
#       gói THUẦN-PYTHON `rdata` (KHÔNG cần trình biên dịch C, khác pyreadr):
#        pip install rdata requests pandas
#        python check_cik_coverage.py --auto
#
#   (B) Nếu có R (chắc ăn nhất, khỏi lo version):
#        install.packages("farr")
#        write.csv(farr::gvkey_ciks, "gvkey_ciks.csv", row.names=FALSE)
#      -> rồi chạy:  python check_cik_coverage.py --crosswalk gvkey_ciks.csv
#
# LƯU Ý: KHÔNG dùng pyreadr — trên Windows nó phải build từ C và thường lỗi
# biên dịch. Gói `rdata` đọc thẳng .rda bằng Python thuần nên cài là chạy.
# =============================================================================
from __future__ import annotations   # cho phép cú pháp 'str | None' trên Python 3.9

import argparse
import io
import sys
import tarfile
from pathlib import Path

import pandas as pd

DATA_PATH = "data_FraudDetection_JAR2020.csv"   # đặt script cùng cấp file này
FARR_FALLBACK_VERSIONS = ["0.4.6", "0.4.5", "0.4.4", "0.4.3", "0.4.0"]  # thử lần lượt nếu không dò được version


def load_crosswalk_from_csv(path: str) -> pd.DataFrame:
    cw = pd.read_csv(path)
    cw.columns = [c.lower() for c in cw.columns]
    return cw


def _latest_farr_version(requests) -> str | None:
    """Dò version farr mới nhất qua API crandb (JSON nhẹ)."""
    try:
        r = requests.get("https://crandb.r-pkg.org/farr", timeout=20)
        if r.status_code == 200:
            return r.json().get("Version")
    except Exception:
        pass
    return None


def _download_farr_tarball(requests) -> bytes:
    """Thử tải tarball farr: version mới nhất trước, rồi các version dự phòng
    (cả thư mục chính lẫn Archive)."""
    versions = []
    v = _latest_farr_version(requests)
    if v:
        versions.append(v)
    versions += [x for x in FARR_FALLBACK_VERSIONS if x != v]

    bases = [
        "https://cran.r-project.org/src/contrib/farr_{v}.tar.gz",
        "https://cran.r-project.org/src/contrib/Archive/farr/farr_{v}.tar.gz",
    ]
    for ver in versions:
        for base in bases:
            url = base.format(v=ver)
            try:
                print(f"  Thử tải {url} ...")
                r = requests.get(url, timeout=90)
                if r.status_code == 200 and r.content[:2] == b"\x1f\x8b":  # gzip magic
                    print(f"  OK — farr {ver}")
                    return r.content
            except Exception as e:
                print(f"    lỗi: {e}")
    raise SystemExit(
        "Không tải được tarball farr từ CRAN. Kiểm tra mạng, hoặc dùng cách (B) "
        "trong phần chú thích đầu file (export gvkey_ciks.csv từ R)."
    )


def load_crosswalk_auto() -> pd.DataFrame:
    """Tải tarball farr từ CRAN, trích data/gvkey_ciks.rda, đọc bằng `rdata` (thuần Python)."""
    import requests
    import rdata

    content = _download_farr_tarball(requests)
    tar = tarfile.open(fileobj=io.BytesIO(content), mode="r:gz")

    member = next((m for m in tar.getmembers()
                   if "gvkey_ciks" in m.name.lower()
                   and m.name.lower().endswith((".rda", ".rds"))), None)
    if member is None:
        names = [m.name for m in tar.getmembers() if "/data/" in m.name]
        raise SystemExit(f"Không thấy gvkey_ciks trong tarball. data/ hiện có: {names}")

    tmp = Path("_gvkey_ciks_extracted")
    tar.extract(member, path=tmp)
    fpath = tmp / member.name
    print(f"  Đọc {member.name} bằng rdata (thuần Python) ...")

    parsed = rdata.read_rda(str(fpath)) if member.name.endswith(".rda") \
        else rdata.read_rds(str(fpath))
    # read_rda -> dict {ten_object: DataFrame}; read_rds -> DataFrame trực tiếp
    obj = parsed.get("gvkey_ciks", next(iter(parsed.values()))) if isinstance(parsed, dict) else parsed
    cw = pd.DataFrame(obj)
    cw.columns = [str(c).lower() for c in cw.columns]
    return cw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crosswalk", help="đường dẫn gvkey_ciks.csv (đã export từ R)")
    ap.add_argument("--auto", action="store_true", help="tự tải tarball farr từ CRAN")
    ap.add_argument("--data", default=DATA_PATH, help="đường dẫn dataset gốc")
    args = ap.parse_args()

    if not args.crosswalk and not args.auto:
        sys.exit("Cần --crosswalk gvkey_ciks.csv HOẶC --auto. Xem hướng dẫn ở đầu file.")

    print("=" * 62)
    print("ĐO COVERAGE gvkey -> CIK cho hướng Multimodal")
    print("=" * 62)

    cw = load_crosswalk_from_csv(args.crosswalk) if args.crosswalk else load_crosswalk_auto()
    if "gvkey" not in cw.columns or "cik" not in cw.columns:
        sys.exit(f"Crosswalk thiếu cột gvkey/cik. Cột hiện có: {list(cw.columns)}")
    cw["gvkey"] = pd.to_numeric(cw["gvkey"], errors="coerce")
    cw = cw.dropna(subset=["gvkey", "cik"])
    cw["gvkey"] = cw["gvkey"].astype(int)
    cik_gvkeys = set(cw["gvkey"].unique())
    print(f"  Crosswalk farr: {len(cw):,} dòng, {len(cik_gvkeys):,} gvkey duy nhất\n")

    df = pd.read_csv(args.data, usecols=["fyear", "gvkey", "misstate"])
    df["gvkey"] = df["gvkey"].astype(int)

    def report(label, sub):
        gk = set(sub["gvkey"].unique())
        n_cov = len(gk & cik_gvkeys)
        row_cov = sub["gvkey"].isin(cik_gvkeys).mean() * 100
        print(f"  {label}")
        print(f"    gvkey duy nhất : {len(gk):,} | có CIK: {n_cov:,} "
              f"({n_cov/max(len(gk),1)*100:.1f}%)")
        print(f"    theo dòng (firm-year): {row_cov:.1f}% có CIK")

    print("-" * 62)
    report("TOÀN BỘ", df)
    print()
    report("FRAUD (misstate=1)", df[df.misstate == 1])
    print()
    report("NON-FRAUD (misstate=0)", df[df.misstate == 0])
    print("-" * 62)

    # Coverage theo năm (chỉ trong khoảng train+test của đề tài)
    yr = df[((df.fyear >= 1991) & (df.fyear <= 2001)) |
            ((df.fyear >= 2003) & (df.fyear <= 2008))].copy()
    yr["has_cik"] = yr["gvkey"].isin(cik_gvkeys)
    by_year = yr.groupby("fyear")["has_cik"].mean().mul(100).round(1)
    print("\n  Coverage CIK theo năm (train 1991-2001, test 2003-2008):")
    print(by_year.to_string())

    print("\n" + "=" * 62)
    print("  ĐỌC KẾT QUẢ:")
    print("  - Đây MỚI CHỈ là bước gvkey->CIK. Sau đó EDGAR còn rụng thêm")
    print("    (10-K điện tử chỉ đầy đủ từ ~1996) -> coverage text THỰC còn thấp hơn.")
    print("  - Nếu non-fraud coverage ~ fraud coverage -> tốt (không lệch theo nhãn).")
    print("  - Nếu fraud coverage >> non-fraud -> NGUY HIỂM: 'có text' ~ nhãn fraud,")
    print("    mô hình sẽ ăn gian. Phải cân bằng lại trước khi train.")
    print("=" * 62)


if __name__ == "__main__":
    main()
