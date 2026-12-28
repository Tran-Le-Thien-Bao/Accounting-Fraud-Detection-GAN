"""Step 5 không dùng mạng: trích MD&A, trích thuyết minh, tính năm tài chính và chọn đúng công ty."""

import sys
import textwrap
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multimodal"))
import step5_fetch_10k_text as step5  # noqa: E402

SENTENCE = (
    "Net sales increased 12% to $45.3 million in 1999 from $40.1 million in 1998 because of higher "
    "volume. Cash provided by operations was sufficient to fund expansion. "
)
MDA = [("BEGINMDA " + SENTENCE * 4).strip(), (SENTENCE * 5).strip(), (SENTENCE * 5 + "ENDMDA.").strip()]
BUSINESS = "BUSINESSTEXT " + SENTENCE * 12
STATEMENTS = "STATEMENTTEXT " + SENTENCE * 12
TITLE = "Management's Discussion and Analysis of Financial Condition and Results of Operations"
ITEM7, ITEM8 = "Item 7. " + TITLE, "Item 8. Financial Statements"


def document(kind: str, body: str) -> str:
    return f"<DOCUMENT>\n<TYPE>{kind}\n<SEQUENCE>1\n<FILENAME>a.txt\n<TEXT>\n{body}\n</TEXT>\n</DOCUMENT>\n"


def plain(*blocks: str) -> str:
    return "\n\n".join(textwrap.fill(b, 78) for b in blocks)


def as_html(*blocks: str) -> str:
    return "<html><body>" + "\n".join(f"<p>{b}</p>" for b in blocks) + "</body></html>"


def mda_filings():
    """(tên trường hợp, cách trích đúng, hồ sơ). Mọi hồ sơ đều có đủ MD&A, kèm phần kinh doanh hoặc báo cáo tài chính."""
    toc = "Item 1. Business ........ 3\nItem 7. Management's Discussion and Analysis ....... 15\nItem 8. Financial Statements .... 20"
    yield "có mục lục", "item7", document("10-K", toc + "\n\n" + plain(
        "Item 1. Business", BUSINESS, ITEM7.upper(), *MDA, "ITEM 8. FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA", STATEMENTS))
    yield "nhắc tới mục khác giữa đoạn", "item7", document("10-K", "\n\n".join([
        plain(ITEM7, MDA[0]),
        "Refer to the notes described in\nItem 8. Financial Statements and Supplementary Data. See also Item 7A.",
        plain(*MDA[1:], "Item 7A. Quantitative and Qualitative Disclosures About Market Risk", STATEMENTS)]))
    yield "tiêu đề HTML tách ô, chữ hoa nhỏ", "item7", document("10-K", as_html(BUSINESS) + (
        "<table><tr><td><p>Item&nbsp;7&nbsp;.</p></td><td><p><font>M</font><font>ANAGEMENT</font>&#146;S "
        "<font>D</font><font>ISCUSSION</font></p></td></tr></table>") + as_html(*MDA, ITEM8, STATEMENTS))
    for heading in ("Item 8. Audited Consolidated Financial Statements", "Item 7A. Disclosures About Market Risk",
                    "Item 8. The Financial Statements"):
        yield "mục kế tiếp: " + heading, "item7", document("10-K", plain(ITEM7, *MDA, heading, STATEMENTS))
    yield "tiêu đề lặp lại ở trang sau", "item7", document(
        "10-K", plain(ITEM7, MDA[0], ITEM7 + " (continued)", *MDA[1:], ITEM8, STATEMENTS))
    for number, following in ((6, 7), (2, 3)):
        yield f"10-KSB, MD&A ở mục {number}", "item7", document("10-KSB", plain(
            "Item 1. Description of Business", BUSINESS, f"Item {number}. Management's Discussion and Analysis or Plan of Operation",
            *MDA, f"Item {following}. Financial Statements", STATEMENTS))
    stub = plain(ITEM7, "The information is incorporated herein by reference to the Annual Report.", ITEM8, STATEMENTS)
    exhibit = [*MDA, "CONSOLIDATED BALANCE SHEETS", STATEMENTS]
    yield "báo cáo thường niên ở phụ lục 13", "ex13", document("10-K405", stub) + document("EX-21", BUSINESS) + document(
        "EX-13.1", plain("Letter to shareholders", TITLE.upper(), *exhibit))
    for title in ("Financial Review", "Management's Review", "Results of Operations"):
        yield "tên khác: " + title, "review", document("10-K405", plain("Item 1. Business", BUSINESS)) + document(
            "EX-13", plain("Letter to shareholders", title, *exhibit))


class ExtractTest(unittest.TestCase):
    def test_mda_is_complete_and_free_of_other_sections(self):
        for name, mode, filing in mda_filings():
            with self.subTest(name):
                text, found_mode = step5.extract_mda(filing)
                self.assertEqual(found_mode, mode)
                found = [m for m in ("BEGINMDA", "ENDMDA", "BUSINESSTEXT", "STATEMENTTEXT") if m in text]
                self.assertEqual(found, ["BEGINMDA", "ENDMDA"])

    def test_filing_without_mda_or_with_broken_markup_returns_nothing(self):
        broken = "<html>" + "<!-- open <b " * 3000 + ("word " * 15 + "\n") * 3000     # từng làm bộ trích chạy mãi
        for body in (plain("Item 1. Business", BUSINESS), broken):
            self.assertEqual(step5.extract_mda(document("10-K", body)), ("", ""))

    def test_notes_take_statements_exhibits_and_ex13_but_not_business_or_mda(self):
        main = plain("Item 1. Business", BUSINESS, ITEM7, *MDA) + "\n\nItem 8.\nFinancial Statements\n\n" + plain(
            "ITEM8NOTES Revenue recognition policy.",         # tên mục nằm ở dòng dưới số mục
            "Item 9. Changes in and Disagreements With Accountants", "ITEM9TEXT None.",
            "Item 14. Exhibits, Financial Statement Schedules, and Reports on Form 8-K", "ITEM14TEXT Audit opinion.")
        notes = step5.extract_notes(document("10-K", main) + document("EX-13", plain("EX13TEXT Related party footnote.")))
        markers = ("ITEM8NOTES", "ITEM14TEXT", "EX13TEXT", "BUSINESSTEXT", "BEGINMDA", "ENDMDA", "ITEM9TEXT")
        self.assertEqual([m for m in markers if m in notes], ["ITEM8NOTES", "ITEM14TEXT", "EX13TEXT"])


class FindFilingTest(unittest.TestCase):
    def search(self, fyear, **block):
        return [h["accession"] for h in step5._search_filings_block(block, fyear)]

    def test_fiscal_year_follows_compustat(self):
        cases = {"1999-12-31": 1999, "2000-05-31": 1999, "2000-06-30": 2000, "2002-06-01": 2001, "": None, "2000-13-01": None}
        self.assertEqual({day: step5.report_date_to_fyear(day) for day in cases}, cases)

    def test_only_original_annual_reports_of_the_right_year_are_found(self):
        self.assertEqual(self.search(1999, form=["10-K/A", "10-K405", "10-Q"], reportDate=["1999-12-31"] * 3,
                                     filingDate=["2000-02-01", "2000-03-30", "2000-05-01"], accessionNumber=["a", "b", "c"]), ["b"])
        # Hồ sơ ghi luôn ngày nộp làm ngày kết thúc năm; và hồ sơ ghi nhầm sang năm trước
        wrong = dict(form=["10-K", "10-K"], reportDate=["2004-06-22", "2004-01-01"],
                     filingDate=["2004-06-22", "2005-03-16"], accessionNumber=["same_day", "year_off"])
        self.assertEqual(self.search(2003, **wrong), ["same_day", "year_off"])
        self.assertEqual([(h["accession"], h["guess"]) for h in step5._search_filings_block(wrong, 2004)], [("year_off", True)])

    def test_figures_match_in_thousands_millions_and_dollars(self):
        raw = "<td>1,234.5</td> <td>67,890</td> <td>5,432,100</td>"
        self.assertEqual(step5.figure_match(raw, [1234.5, 67.89, 5.4321]), 1.0)
        self.assertEqual(step5.figure_match(raw, [1234.5, 999.9]), 0.5)

    def test_ambiguous_company_is_settled_by_its_figures(self):
        def pick(gap1, gap2):
            hits = [{"cik": c, "accession": str(c), "form": "10-K", "gap": g, "guess": False} for c, g in ((1, gap1), (2, gap2))]
            return (step5.pick_company(hits, [[5.0], [4.0]]) or {}).get("cik")

        # Đúng một CIK còn hiệu lực lúc nộp thì tin ngay, không cần mở hồ sơ
        with mock.patch.object(step5, "fetch_filing_text", side_effect=AssertionError):
            self.assertEqual(pick(0, 900), 1)
        match = {"1": 0.1, "2": 0.9}
        with mock.patch.object(step5, "fetch_filing_text", return_value=True), \
                mock.patch.object(step5, "raw_path", side_effect=lambda a: a), \
                mock.patch.object(step5.gzip, "open", side_effect=lambda a, *_, **__: mock.mock_open(read_data=a)()), \
                mock.patch.object(step5, "figure_match", side_effect=lambda raw, _: match[raw]):
            self.assertEqual(pick(0, 0), 2)
            match["2"] = 0.2                     # không bên nào còn hiệu lực và không bên nào khớp số liệu
            self.assertIsNone(pick(900, 900))


if __name__ == "__main__":
    unittest.main()
